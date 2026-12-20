//! KidBox PS1 模拟器（Rust）。
//!
//! 模拟核心移植自 PSoXide（`vendor/psoxide`，GPL-2.0-or-later）：纯 Rust 的
//! CPU（MIPS R3000A）/ GTE / GPU 软件光栅 / SPU / CD-ROM / DMA / 手柄 / 记忆卡，
//! 自带 HLE 内核（免 BIOS）。本文件是 KidBox 轻量前端：
//! - eframe + egui/glow（RK3528 用 OpenGL ES 2.0 / ShaderVersion::Es100）显示 4:3 画面
//! - 键盘 / gilrs 手柄输入（数字手柄）
//! - PipeWire（pw-play）流式音频
//! - 记忆卡自动保存到 `<HOME>/kidbox_data/ps1/memcard1.mcd`
//! - 自动寻找镜像：`--disc` > `KIDBOX_PS1_DISC` > 用户目录 `kidbox_data/ps1/` > 应用自带演示
//!
//! 命令行：
//!   ps1 [--disc <镜像>] [--font <字体.ttf>]
//!   ps1 --headless <帧数> [--disc <镜像>] [--shot <截图.ppm>]   # 无窗口自检/截图

mod audio;
mod emu;
mod input;

use audio::AudioOut;
use eframe::egui;
use eframe::egui_glow::CallbackFn;
use eframe::glow::{self, HasContext as _};
use emu::Emulator;
use input::InputHub;
use std::collections::VecDeque;
use std::ffi::OsStr;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// PS1 NTSC 帧周期（约 59.94Hz）。
const PS1_FRAME: Duration = Duration::from_nanos(16_666_667);
/// 启动后显示操作提示的时长（秒）。
const HINT_SECS: f32 = 5.0;

#[derive(Default)]
struct Cli {
    disc: Option<PathBuf>,
    font: Option<PathBuf>,
    headless_frames: Option<u32>,
    shot: Option<PathBuf>,
}

fn parse_cli() -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--disc" | "-d" => {
                let v = args.next().ok_or("--disc 需要一个路径")?;
                cli.disc = Some(PathBuf::from(v));
            }
            "--font" => {
                let v = args.next().ok_or("--font 需要一个路径")?;
                cli.font = Some(PathBuf::from(v));
            }
            "--headless" => {
                let v = args.next().ok_or("--headless 需要帧数")?;
                let n: u32 = v.parse().map_err(|_| format!("--headless 帧数无效：{v}"))?;
                cli.headless_frames = Some(n);
            }
            "--shot" => {
                let v = args.next().ok_or("--shot 需要一个输出路径")?;
                cli.shot = Some(PathBuf::from(v));
            }
            "--help" | "-h" => {
                println!(
                    "KidBox PS1 模拟器（PSoXide 核心 / 免 BIOS）\n\
                     用法: ps1 [--disc <镜像.cue|.bin|.ccd|.exe>] [--font <字体.ttf>]\n\
                     \x20     ps1 --headless <帧数> [--disc <镜像>] [--shot <截图.ppm>]"
                );
                std::process::exit(0);
            }
            other if !other.starts_with('-') && cli.disc.is_none() => {
                cli.disc = Some(PathBuf::from(other));
            }
            other => return Err(format!("未知参数：{other}")),
        }
    }
    Ok(cli)
}

/// 用户镜像目录：`KIDBOX_PS1_DIR` 覆盖，否则 `<HOME>/kidbox_data/ps1`。
fn ps1_user_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("KIDBOX_PS1_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join("kidbox_data").join("ps1");
        }
    }
    PathBuf::from("/home/indream/kidbox_data/ps1")
}

fn ext_lower(path: &Path) -> String {
    path.extension()
        .and_then(OsStr::to_str)
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default()
}

/// 支持直接启动的镜像格式优先级：cue > ccd > bin > iso > exe > cpe。
fn supported_rank(path: &Path) -> Option<u8> {
    match ext_lower(path).as_str() {
        "cue" => Some(0),
        "ccd" => Some(1),
        "bin" => Some(2),
        "iso" => Some(3),
        "exe" => Some(4),
        "cpe" => Some(5),
        _ => None,
    }
}

fn is_unsupported_image(path: &Path) -> bool {
    matches!(
        ext_lower(path).as_str(),
        "chd" | "pbp" | "img" | "7z" | "zip" | "rar" | "ecm"
    )
}

fn scan_dir(dir: &Path) -> (Option<PathBuf>, Vec<PathBuf>) {
    let mut found: Vec<(u8, String, PathBuf)> = Vec::new();
    let mut unsupported = Vec::new();
    let Ok(read) = std::fs::read_dir(dir) else {
        return (None, unsupported);
    };
    for entry in read.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        if let Some(rank) = supported_rank(&path) {
            found.push((rank, name.to_ascii_lowercase(), path));
        } else if is_unsupported_image(&path) {
            unsupported.push(path);
        }
    }
    found.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    unsupported.sort();
    (found.into_iter().next().map(|x| x.2), unsupported)
}

/// 定位要运行的镜像：显式参数 > 环境变量 > 用户目录 > 应用自带 `games/`。
fn locate_game(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("指定的镜像不存在：{}", p.display()));
    }
    if let Ok(p) = std::env::var("KIDBOX_PS1_DISC") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let user_dir = ps1_user_dir();
    let mut dirs = vec![user_dir.clone()];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // 应用包布局：apps/<id>/bin/ps1 + apps/<id>/games/*.exe
            dirs.push(dir.join("games"));
            if let Some(parent) = dir.parent() {
                dirs.push(parent.join("games"));
            }
        }
    }
    let mut unsupported = Vec::new();
    for dir in &dirs {
        let (found, bad) = scan_dir(dir);
        if let Some(p) = found {
            return Ok(p);
        }
        unsupported.extend(bad);
    }
    if let Some(p) = unsupported.first() {
        return Err(format!(
            "发现 {}，但当前仅支持 .cue / .bin / .ccd / .iso / .exe 镜像。\n请转换成 .bin + .cue（例如用 DuckStation 转换）后放到：\n{}",
            p.display(),
            user_dir.display()
        ));
    }
    Err(format!(
        "没有找到 PS1 游戏镜像。\n请把实况足球等 PS1 镜像（.cue + .bin / .ccd + .img / .iso / .exe）放到：\n{}\n（可用 scp 或 U 盘拷入）",
        user_dir.display()
    ))
}

// ============================================================================
// 字体（中文界面/提示）
// ============================================================================

fn install_fonts(ctx: &egui::Context, cli_font: Option<&Path>) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = cli_font {
        candidates.push(p.to_path_buf());
    }
    if let Ok(p) = std::env::var("KIDBOX_PS1_FONT") {
        if !p.is_empty() {
            candidates.push(PathBuf::from(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("font.ttf"));
            candidates.push(dir.join("../../font.ttf"));
            candidates.push(dir.join("../font.ttf"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            candidates.push(PathBuf::from(&home).join("kidbox_data").join("font.ttf"));
        }
    }
    candidates.push(PathBuf::from("/home/indream/kidbox_data/font.ttf"));

    for path in candidates {
        let ext_ok = path
            .extension()
            .and_then(OsStr::to_str)
            .map(|e| e.eq_ignore_ascii_case("ttf") || e.eq_ignore_ascii_case("otf"))
            .unwrap_or(false);
        if !ext_ok || !path.is_file() {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if bytes.is_empty() {
            continue;
        }
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "kidbox_ps1".to_string(),
            Arc::new(egui::FontData::from_owned(bytes)),
        );
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts
                .families
                .entry(family)
                .or_default()
                .insert(0, "kidbox_ps1".to_string());
        }
        ctx.set_fonts(fonts);
        eprintln!("[ps1] 已加载中文字体：{}", path.display());
        return Some(path);
    }
    eprintln!("[ps1] 未找到中文字体（可将 font.ttf 放到 <data_dir>/font.ttf）");
    None
}

// ============================================================================
// 无窗口自检 / 截图
// ============================================================================

fn write_ppm(path: &Path, rgba: &[u8], w: u32, h: u32) -> Result<(), String> {
    let mut file = std::fs::File::create(path).map_err(|e| format!("创建截图失败：{e}"))?;
    write!(file, "P6\n{w} {h}\n255\n").map_err(|e| e.to_string())?;
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
    }
    file.write_all(&rgb).map_err(|e| e.to_string())
}

/// Parse `KIDBOX_PS1_DEBUG_KEYS` (`start-end:mask,...`, frame-indexed button
/// injection for tests). The mask is the PS1 digital pad bitfield.
fn parse_debug_keys() -> Vec<(u32, u32, u16)> {
    std::env::var("KIDBOX_PS1_DEBUG_KEYS")
        .ok()
        .map(|spec| {
            spec.split(',')
                .filter_map(|part| {
                    let (range, mask) = part.trim().split_once(':')?;
                    let (a, b) = range.split_once('-')?;
                    let mask = mask.trim();
                    let mask = if let Some(hex) = mask.strip_prefix("0x") {
                        u16::from_str_radix(hex, 16).ok()?
                    } else {
                        mask.parse::<u16>().ok()?
                    };
                    Some((a.trim().parse::<u32>().ok()?, b.trim().parse::<u32>().ok()?, mask))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Parse `KIDBOX_PS1_DEBUG_SHOTS` (`frame:path.ppm,...`).
fn parse_debug_shots() -> Vec<(u32, String)> {
    std::env::var("KIDBOX_PS1_DEBUG_SHOTS")
        .ok()
        .map(|spec| {
            spec.split(',')
                .filter_map(|part| {
                    let (f, path) = part.trim().split_once(':')?;
                    Some((f.trim().parse::<u32>().ok()?, path.trim().to_string()))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn debug_buttons(keys: &[(u32, u32, u16)], frame: u32) -> u16 {
    keys.iter()
        .find(|(a, b, _)| frame >= *a && frame <= *b)
        .map(|(_, _, m)| *m)
        .unwrap_or(0)
}

fn run_headless(cli: &Cli, frames: u32) -> Result<(), String> {
    let path = locate_game(cli.disc.as_deref())?;
    let memcard = ps1_user_dir().join("memcard1.mcd");
    let mut emu = Emulator::boot(&path, memcard)?;
    eprintln!("[ps1] headless 启动：{}（{}）", emu.title, path.display());
    emu.set_buttons(0);
    let debug_keys = parse_debug_keys();
    let debug_shots = parse_debug_shots();
    let use_async_gpu = std::env::var("KIDBOX_PS1_SYNC_GPU").is_err();
    if use_async_gpu {
        emu.enable_async_gpu(false, Box::new(|_buf, _w, _h| {}));
    }
    let start = Instant::now();
    let mut audio_n = 0usize;
    for f in 0..frames {
        if !debug_keys.is_empty() {
            emu.set_buttons(debug_buttons(&debug_keys, f));
        }
        emu.step_frame()?;
        if use_async_gpu {
            emu.async_present(Vec::new());
        }
        for (sf, path) in &debug_shots {
            if f + 1 == *sf {
                emu.sync_gpu();
                let (rgba, w, h) = emu.frame_image();
                let _ = write_ppm(Path::new(path), &rgba, w, h);
            }
        }
        audio_n += emu.drain_audio().len();
        emu.poll_memcard();
        if f + 1 == frames {
            emu.sync_gpu();
            let (_, w, h) = emu.frame_image();
            eprintln!("[ps1] 最后一帧显示尺寸：{w}x{h}");
        }
    }
    let dt = start.elapsed().as_secs_f64();
    eprintln!(
        "[ps1] headless 完成 {frames} 帧，用时 {dt:.3}s（{:.1} fps），音频样本 {audio_n}",
        frames as f64 / dt
    );
    if let Some(shot) = &cli.shot {
        emu.sync_gpu();
        let (rgba, w, h) = emu.frame_image();
        write_ppm(shot, &rgba, w, h)?;
        eprintln!("[ps1] 截图已写入：{}", shot.display());
    }
    emu.flush_memcard();
    if let Ok(state_path) = std::env::var("KIDBOX_PS1_SAVE_STATE") {
        if !state_path.is_empty() {
            emu.save_state(Path::new(&state_path))?;
            eprintln!("[ps1] 测试存档状态已写入：{state_path}");
        }
    }
    Ok(())
}

// ============================================================================
// GUI
// ============================================================================

/// 模拟线程发布的最新一帧画面（RGBA8）。
struct FrameBuf {
    rgba: Vec<u8>,
    w: u32,
    h: u32,
    rgb565: bool,
}

#[derive(Clone, Copy, Default)]
struct WorkerStats {
    fps: f32,
    step_ms: f64,
    frames: u64,
}

#[derive(Clone, Default)]
struct WorkerState {
    title: String,
    error: Option<String>,
    stats: WorkerStats,
}

/// 界面线程与模拟线程共享状态。
struct WorkerShared {
    stop: AtomicBool,
    buttons: AtomicU16,
    gamepads: AtomicUsize,
    ui_fps_x10: AtomicUsize,
    frames: Mutex<VecDeque<FrameBuf>>,
    spare: Mutex<Vec<Vec<u8>>>,
    state: Mutex<WorkerState>,
}

impl WorkerShared {
    fn take_spare(&self) -> Vec<u8> {
        self.spare
            .lock()
            .ok()
            .and_then(|mut pool| pool.pop())
            .unwrap_or_default()
    }

    fn recycle_buf(&self, buf: Vec<u8>) {
        if buf.capacity() == 0 {
            return;
        }
        if let Ok(mut pool) = self.spare.lock() {
            if pool.len() < 3 {
                pool.push(buf);
            }
        }
    }

    /// 推入一帧到 2 槽呈现队列（平滑吸收 CPU/GPU 耗时抖动，避免错过 VSync 跳帧）。
    fn push_frame(&self, frame: FrameBuf) {
        let mut dropped = None;
        if let Ok(mut q) = self.frames.lock() {
            if q.len() >= 2 {
                dropped = q.pop_front();
            }
            q.push_back(frame);
        }
        if let Some(old) = dropped {
            self.recycle_buf(old.rgba);
        }
    }
}

/// 模拟器工作线程：独占 `Emulator`，持续步进并把画面交给界面线程。
/// 把耗时约 20ms/帧的模拟核心从 UI/OpenGL 呈现线程里拆出来，两边可同时用不同 CPU 核心。
struct EmuWorker {
    shared: Arc<WorkerShared>,
    join: Option<JoinHandle<()>>,
}

impl EmuWorker {
    fn new(
        boot_path: PathBuf,
        memcard_path: PathBuf,
        audio: Arc<AudioOut>,
        egui_ctx: egui::Context,
        use_rgb565: bool,
    ) -> Self {
        let shared = Arc::new(WorkerShared {
            stop: AtomicBool::new(false),
            buttons: AtomicU16::new(0),
            gamepads: AtomicUsize::new(0),
            ui_fps_x10: AtomicUsize::new(0),
            frames: Mutex::new(VecDeque::with_capacity(2)),
            spare: Mutex::new(Vec::with_capacity(3)),
            state: Mutex::new(WorkerState::default()),
        });
        let shared_thread = Arc::clone(&shared);
        let spawn = thread::Builder::new()
            .name("ps1-emu".to_string())
            .spawn(move || {
                worker_main(
                    boot_path,
                    memcard_path,
                    audio,
                    shared_thread,
                    egui_ctx,
                    use_rgb565,
                )
            });
        let join = match spawn {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("[ps1] 启动模拟线程失败：{e}");
                if let Ok(mut st) = shared.state.lock() {
                    st.error = Some(format!("启动模拟线程失败：{e}"));
                }
                None
            }
        };
        Self { shared, join }
    }

    fn set_buttons(&self, buttons: u16) {
        self.shared.buttons.store(buttons, Ordering::Relaxed);
    }
}

impl Drop for EmuWorker {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// 解析锁帧目标：`KIDBOX_PS1_FPS` 可填 `20..=120` 锁死该帧率，或 `0`/`native`/`auto` 走原生 100% 速度。
/// 默认原生 100% 速度（NTSC 约 59.3 Hz），保证动作节奏与声音音高完全正常；
/// 音频通过动态重采样率控制（DRC）锁定蓝牙时钟，视频绝不因水位波动快进追帧。
fn parse_target_fps() -> Option<f64> {
    if let Ok(raw) = std::env::var("KIDBOX_PS1_FPS") {
        let s = raw.trim().to_ascii_lowercase();
        if s.is_empty() || matches!(s.as_str(), "0" | "native" | "auto" | "off") {
            return None;
        }
        if let Ok(v) = s.parse::<f64>() {
            if (20.0..=120.0).contains(&v) {
                return Some(v);
            }
        }
    }
    None
}

fn worker_main(
    boot_path: PathBuf,
    memcard_path: PathBuf,
    audio: Arc<AudioOut>,
    shared: Arc<WorkerShared>,
    egui_ctx: egui::Context,
    use_rgb565: bool,
) {
    let mut emu = match Emulator::boot(&boot_path, memcard_path.clone()) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[ps1] 启动失败：{e}");
            if let Ok(mut st) = shared.state.lock() {
                st.error = Some(e);
            }
            return;
        }
    };
    let debug_shots = parse_debug_shots();
    let use_async_gpu =
        std::env::var("KIDBOX_PS1_SYNC_GPU").is_err() && debug_shots.is_empty();
    if use_async_gpu {
        let shared_gpu = Arc::clone(&shared);
        let ctx_gpu = egui_ctx.clone();
        emu.enable_async_gpu(
            use_rgb565,
            Box::new(move |rgba, w, h| {
                shared_gpu.push_frame(FrameBuf {
                    rgba,
                    w,
                    h,
                    rgb565: use_rgb565,
                });
                ctx_gpu.request_repaint();
            }),
        );
    }
    let target_fps = parse_target_fps();
    eprintln!(
        "[ps1] 启动成功：{}（{}）| 记忆卡：{} | 锁帧：{}",
        emu.title,
        boot_path.display(),
        memcard_path.display(),
        target_fps
            .map(|f| format!("{f:.1} fps"))
            .unwrap_or_else(|| "原生 ~59.3 fps".to_string())
    );
    if let Ok(mut st) = shared.state.lock() {
        st.title = emu.title.clone();
    }
    let stats_env = std::env::var("KIDBOX_PS1_STATS").is_ok();
    let debug_keys = parse_debug_keys();
    let mut stats = WorkerStats::default();
    let mut step_ms = 0.0f64;
    let mut fps_frames = 0u32;
    let mut fps_started = Instant::now();
    let mut last_log = Instant::now();
    let mut next_frame = Instant::now();
    let mut ema_buf_ms = 105.0f64;
    let mut ema_spu_samples = 744.0f64;
    let mut audio_out_acc = 0.0f64;
    let mut failure: Option<String> = None;

    while !shared.stop.load(Ordering::Relaxed) {
        let now = Instant::now();
        if now < next_frame {
            // 精确节流：剩余 >2ms 时分段短睡保证退出响应，最后 2ms 精确唤醒避免 4ms 抖动
            let rem = next_frame - now;
            if rem > Duration::from_millis(2) {
                thread::sleep((rem - Duration::from_millis(1)).min(Duration::from_millis(4)));
            } else {
                thread::sleep(rem);
            }
            continue;
        }

        if debug_keys.is_empty() {
            emu.set_buttons(shared.buttons.load(Ordering::Relaxed));
        } else {
            emu.set_buttons(debug_buttons(&debug_keys, stats.frames as u32));
        }
        let t0 = Instant::now();
        if let Err(e) = emu.step_frame() {
            failure = Some(e);
            break;
        }
        let samples = emu.drain_audio();
        let sample_count = samples.len();
        if sample_count > 0 {
            ema_spu_samples = ema_spu_samples * 0.98 + sample_count as f64 * 0.02;
        }
        // 用低通滤波平滑蓝牙 42.7ms 锯齿，仅微调音频重采样率（DRC）锁定蓝牙时钟，
        // 绝不晃动视频帧率，彻底消除忽快忽慢。
        let cur_buf_ms = audio.buffered_ms();
        if let Some(buf_ms) = cur_buf_ms {
            ema_buf_ms = ema_buf_ms * 0.95 + buf_ms * 0.05;
        }
        let drc = if cur_buf_ms.is_some() {
            (1.0 + (105.0 - ema_buf_ms) * 0.001).clamp(0.97, 1.04)
        } else {
            1.0
        };
        if !samples.is_empty() {
            let exact_out = match target_fps {
                Some(fps) => (44_100.0 / fps) * drc,
                None => (sample_count as f64) * drc,
            };
            audio_out_acc += exact_out;
            let out_frames = audio_out_acc.round().max(1.0) as usize;
            audio_out_acc -= out_frames as f64;
            audio.push_resampled(&samples, out_frames);
        }
        emu.poll_memcard();
        let mut rgba = shared.take_spare();
        if use_async_gpu {
            emu.async_present(rgba);
        } else {
            let (w, h) = emu.frame_image_into(&mut rgba);
            if !debug_shots.is_empty() {
                for (f, path) in &debug_shots {
                    if stats.frames + 1 == *f as u64 {
                        let _ = write_ppm(Path::new(path), &rgba, w, h);
                    }
                }
            }
            shared.push_frame(FrameBuf {
                rgba,
                w,
                h,
                rgb565: false,
            });
            egui_ctx.request_repaint();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        step_ms = if stats.frames == 0 {
            ms
        } else {
            step_ms * 0.9 + ms * 0.1
        };
        stats.frames += 1;
        fps_frames += 1;

        let elapsed = fps_started.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            stats.fps = fps_frames as f32 / elapsed;
            stats.step_ms = step_ms;
            fps_frames = 0;
            fps_started = Instant::now();
            if let Ok(mut st) = shared.state.lock() {
                st.stats = stats;
            }
        }
        if stats_env && last_log.elapsed() >= Duration::from_secs(5) {
            last_log = Instant::now();
            let ui_fps = shared.ui_fps_x10.load(Ordering::Relaxed) as f32 / 10.0;
            eprintln!(
                "[ps1] stats: fps={:.1} ui_fps={:.1} step_ms={:.1} frames={} audio_alive={} audio_buf_ms={:.1} gamepads={}",
                stats.fps,
                ui_fps,
                step_ms,
                stats.frames,
                audio.alive(),
                audio.buffered_ms().unwrap_or(-1.0),
                shared.gamepads.load(Ordering::Relaxed)
            );
        }

        // 固定恒定帧周期（默认原生平滑 SPU 周期 ~16.87ms，自定义模式精确 1/fps）；
        // 绝不因音频水位或历史掉帧而快进追帧，也不被 UI 阻塞拖慢模拟与音频。
        let frame_dur = match target_fps {
            Some(fps) => Duration::from_secs_f64(1.0 / fps),
            None if ema_spu_samples > 0.0 => Duration::from_secs_f64(ema_spu_samples / 44_100.0),
            None => PS1_FRAME,
        };
        next_frame += frame_dur;
        let after = Instant::now();
        if next_frame < after {
            next_frame = after;
        }
    }

    if let Some(e) = failure {
        eprintln!("[ps1] 运行出错：{e}");
        if let Ok(mut st) = shared.state.lock() {
            st.error = Some(e);
        }
    }
    emu.flush_memcard();
}

/// 直接通过 OpenGL ES 2.0 / OpenGL 呈现 PS1 帧缓冲：
/// 1) 省去 egui_glow 每帧 491 KiB ColorImage 拷贝、GL_BLEND 混合与高开销抖动片元着色器；
/// 2) 双纹理乒乓上传避免 Mali-450 Lima 驱动的 in-flight 纹理管线停顿。
struct GlBlitter {
    program: glow::NativeProgram,
    vbo: glow::NativeBuffer,
    vao: Option<glow::NativeVertexArray>,
    pos_loc: u32,
    uv_loc: u32,
    textures: [glow::NativeTexture; 2],
    tex_keys: [(u32, u32, bool); 2],
    cur: usize,
    has_frame: bool,
    pending: Option<(FrameBuf, Arc<WorkerShared>)>,
}

impl GlBlitter {
    fn new(gl: &glow::Context, use_nearest: bool) -> Result<Self, String> {
        unsafe {
            let is_es = gl.version().is_embedded;
            let (vs_src, fs_src) = if is_es {
                (
                    "#version 100\n\
                     attribute vec2 a_pos;\n\
                     attribute vec2 a_uv;\n\
                     varying vec2 v_uv;\n\
                     void main() { v_uv = a_uv; gl_Position = vec4(a_pos, 0.0, 1.0); }\n",
                    "#version 100\n\
                     precision mediump float;\n\
                     varying vec2 v_uv;\n\
                     uniform sampler2D u_tex;\n\
                     void main() { gl_FragColor = texture2D(u_tex, v_uv); }\n",
                )
            } else {
                (
                    "#version 150\n\
                     in vec2 a_pos;\n\
                     in vec2 a_uv;\n\
                     out vec2 v_uv;\n\
                     void main() { v_uv = a_uv; gl_Position = vec4(a_pos, 0.0, 1.0); }\n",
                    "#version 150\n\
                     in vec2 v_uv;\n\
                     uniform sampler2D u_tex;\n\
                     out vec4 f_color;\n\
                     void main() { f_color = texture(u_tex, v_uv); }\n",
                )
            };

            let compile = |ty, src: &str| -> Result<glow::NativeShader, String> {
                let s = gl.create_shader(ty)?;
                gl.shader_source(s, src);
                gl.compile_shader(s);
                if !gl.get_shader_compile_status(s) {
                    let log = gl.get_shader_info_log(s);
                    gl.delete_shader(s);
                    return Err(format!("shader compile failed: {log}"));
                }
                Ok(s)
            };
            let vs = compile(glow::VERTEX_SHADER, vs_src)?;
            let fs = compile(glow::FRAGMENT_SHADER, fs_src)?;
            let program = gl.create_program()?;
            gl.attach_shader(program, vs);
            gl.attach_shader(program, fs);
            gl.link_program(program);
            gl.delete_shader(vs);
            gl.delete_shader(fs);
            if !gl.get_program_link_status(program) {
                let log = gl.get_program_info_log(program);
                gl.delete_program(program);
                return Err(format!("program link failed: {log}"));
            }
            let pos_loc = gl
                .get_attrib_location(program, "a_pos")
                .ok_or("missing a_pos")?;
            let uv_loc = gl
                .get_attrib_location(program, "a_uv")
                .ok_or("missing a_uv")?;
            gl.use_program(Some(program));
            if let Some(u_tex) = gl.get_uniform_location(program, "u_tex") {
                gl.uniform_1_i32(Some(&u_tex), 0);
            }
            gl.use_program(None);

            // TRIANGLE_STRIP 全屏四边形: (x, y, u, v)
            let verts: [f32; 16] = [
                -1.0, 1.0, 0.0, 0.0, // 左上
                -1.0, -1.0, 0.0, 1.0, // 左下
                1.0, 1.0, 1.0, 0.0, // 右上
                1.0, -1.0, 1.0, 1.0, // 右下
            ];
            let vbytes: &[u8] =
                std::slice::from_raw_parts(verts.as_ptr() as *const u8, std::mem::size_of_val(&verts));
            let vbo = gl.create_buffer()?;
            let vao = if !is_es {
                gl.create_vertex_array().ok()
            } else {
                None
            };
            if let Some(vao) = vao {
                gl.bind_vertex_array(Some(vao));
            }
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, vbytes, glow::STATIC_DRAW);
            if vao.is_some() {
                gl.enable_vertex_attrib_array(pos_loc);
                gl.vertex_attrib_pointer_f32(pos_loc, 2, glow::FLOAT, false, 16, 0);
                gl.enable_vertex_attrib_array(uv_loc);
                gl.vertex_attrib_pointer_f32(uv_loc, 2, glow::FLOAT, false, 16, 8);
                gl.bind_vertex_array(None);
            }
            gl.bind_buffer(glow::ARRAY_BUFFER, None);

            let filter = if use_nearest {
                glow::NEAREST as i32
            } else {
                glow::LINEAR as i32
            };
            let mk_tex = || -> Result<glow::NativeTexture, String> {
                let t = gl.create_texture()?;
                gl.bind_texture(glow::TEXTURE_2D, Some(t));
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
                Ok(t)
            };
            let t0 = mk_tex()?;
            let t1 = mk_tex()?;
            gl.bind_texture(glow::TEXTURE_2D, None);

            Ok(Self {
                program,
                vbo,
                vao,
                pos_loc,
                uv_loc,
                textures: [t0, t1],
                tex_keys: [(0, 0, false), (0, 0, false)],
                cur: 0,
                has_frame: false,
                pending: None,
            })
        }
    }

    fn queue_frame(&mut self, frame: FrameBuf, shared: Arc<WorkerShared>) {
        if let Some((old, old_shared)) = self.pending.replace((frame, shared)) {
            old_shared.recycle_buf(old.rgba);
        }
    }

    fn reset(&mut self) {
        if let Some((old, old_shared)) = self.pending.take() {
            old_shared.recycle_buf(old.rgba);
        }
        self.has_frame = false;
    }

    fn paint(&mut self, gl: &glow::Context) {
        unsafe {
            if let Some((frame, shared)) = self.pending.take() {
                let next = 1 - self.cur;
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_2D, Some(self.textures[next]));
                let (align, int_fmt, fmt, ty) = if frame.rgb565 {
                    (2, glow::RGB as i32, glow::RGB, glow::UNSIGNED_SHORT_5_6_5)
                } else {
                    (4, glow::RGBA as i32, glow::RGBA, glow::UNSIGNED_BYTE)
                };
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, align);
                let key = (frame.w, frame.h, frame.rgb565);
                if self.tex_keys[next] != key {
                    gl.tex_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        int_fmt,
                        frame.w as i32,
                        frame.h as i32,
                        0,
                        fmt,
                        ty,
                        glow::PixelUnpackData::Slice(Some(&frame.rgba)),
                    );
                    self.tex_keys[next] = key;
                } else {
                    gl.tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        0,
                        0,
                        frame.w as i32,
                        frame.h as i32,
                        fmt,
                        ty,
                        glow::PixelUnpackData::Slice(Some(&frame.rgba)),
                    );
                }
                shared.recycle_buf(frame.rgba);
                self.cur = next;
                self.has_frame = true;
            }
            if !self.has_frame {
                return;
            }
            gl.disable(glow::BLEND);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.use_program(Some(self.program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.textures[self.cur]));
            if let Some(vao) = self.vao {
                gl.bind_vertex_array(Some(vao));
                gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                gl.bind_vertex_array(None);
            } else {
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
                gl.enable_vertex_attrib_array(self.pos_loc);
                gl.vertex_attrib_pointer_f32(self.pos_loc, 2, glow::FLOAT, false, 16, 0);
                gl.enable_vertex_attrib_array(self.uv_loc);
                gl.vertex_attrib_pointer_f32(self.uv_loc, 2, glow::FLOAT, false, 16, 8);
                gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                gl.disable_vertex_attrib_array(self.pos_loc);
                gl.disable_vertex_attrib_array(self.uv_loc);
                gl.bind_buffer(glow::ARRAY_BUFFER, None);
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.use_program(None);
            gl.enable(glow::BLEND);
        }
    }

    fn destroy(&mut self, gl: &glow::Context) {
        self.reset();
        unsafe {
            gl.delete_program(self.program);
            gl.delete_buffer(self.vbo);
            if let Some(vao) = self.vao.take() {
                gl.delete_vertex_array(vao);
            }
            gl.delete_texture(self.textures[0]);
            gl.delete_texture(self.textures[1]);
        }
    }
}

struct Ps1App {
    egui_ctx: egui::Context,
    on_tv: bool,
    worker: Option<EmuWorker>,
    error: Option<String>,
    cli_disc: Option<PathBuf>,
    memcard_path: PathBuf,
    input: InputHub,
    audio: Arc<AudioOut>,
    blitter: Option<Arc<Mutex<GlBlitter>>>,
    tex: Option<egui::TextureHandle>,
    display_size: (u32, u32),
    title: String,
    stats_on: bool,
    frames: u64,
    fps: f32,
    ui_fps: f32,
    ui_frames: u32,
    ui_fps_started: Instant,
    step_ms: f64,
    started: Instant,
    gamepads: usize,
}

impl Ps1App {
    fn new(cc: &eframe::CreationContext<'_>, cli: Cli, on_tv: bool) -> Self {
        let stats_env = std::env::var("KIDBOX_PS1_STATS").is_ok();
        let use_nearest = std::env::var_os("KIDBOX_PS1_NEAREST").is_some();
        let blitter = cc.gl.as_ref().and_then(|gl| {
            match GlBlitter::new(gl, use_nearest) {
                Ok(b) => {
                    eprintln!(
                        "[ps1] 已启用直通 GLES2 乒乓直绘（无混合/无拷贝，过滤={}）",
                        if use_nearest { "NEAREST" } else { "LINEAR" }
                    );
                    Some(Arc::new(Mutex::new(b)))
                }
                Err(e) => {
                    eprintln!("[ps1] 直通 GLES2 初始化失败（{e}），退回 egui 纹理路径");
                    None
                }
            }
        });
        let mut app = Self {
            egui_ctx: cc.egui_ctx.clone(),
            on_tv,
            worker: None,
            error: None,
            cli_disc: cli.disc.clone(),
            memcard_path: ps1_user_dir().join("memcard1.mcd"),
            input: InputHub::new(),
            audio: Arc::new(AudioOut::new()),
            blitter,
            tex: None,
            display_size: (320, 240),
            title: String::new(),
            stats_on: stats_env,
            frames: 0,
            fps: 0.0,
            ui_fps: 0.0,
            ui_frames: 0,
            ui_fps_started: Instant::now(),
            step_ms: 0.0,
            started: Instant::now(),
            gamepads: 0,
        };
        app.try_boot(cli.disc.clone());
        app
    }

    fn stop_worker(&mut self) {
        // 先停模拟线程（Drop 会 join，工作线程退出时把记忆卡落盘）
        self.worker = None;
    }

    fn try_boot(&mut self, disc: Option<PathBuf>) {
        self.stop_worker();
        let path = match locate_game(disc.as_deref()) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[ps1] {e}");
                self.worker = None;
                self.error = Some(e);
                return;
            }
        };
        self.error = None;
        self.tex = None;
        if let Some(blitter) = &self.blitter {
            if let Ok(mut b) = blitter.lock() {
                b.reset();
            }
        }
        self.title.clear();
        self.frames = 0;
        self.fps = 0.0;
        self.step_ms = 0.0;
        self.started = Instant::now();
        self.worker = Some(EmuWorker::new(
            path,
            self.memcard_path.clone(),
            Arc::clone(&self.audio),
            self.egui_ctx.clone(),
            self.blitter.is_some(),
        ));
    }
}

impl eframe::App for Ps1App {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        // 用 GL 硬件清屏代替 1280x720 全屏黑色 rect_filled，省去 Mali-450 每帧 92 万像素过绘
        [0.0, 0.0, 0.0, 1.0]
    }

    fn on_exit(&mut self, gl: Option<&glow::Context>) {
        self.stop_worker();
        if let (Some(gl), Some(blitter)) = (gl, self.blitter.take()) {
            if let Ok(mut b) = blitter.lock() {
                b.destroy(gl);
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.on_tv {
            // 电视棒隐藏鼠标光标，避免 Weston 在 VOP2 无硬件光标平面时强制退回 GL 合成
            ui.ctx().set_cursor_icon(egui::CursorIcon::None);
        }
        self.ui_frames += 1;
        let ui_elapsed = self.ui_fps_started.elapsed().as_secs_f32();
        if ui_elapsed >= 1.0 {
            self.ui_fps = self.ui_frames as f32 / ui_elapsed;
            self.ui_frames = 0;
            self.ui_fps_started = Instant::now();
            if let Some(worker) = &self.worker {
                worker
                    .shared
                    .ui_fps_x10
                    .store((self.ui_fps * 10.0).round() as usize, Ordering::Relaxed);
            }
        }
        let ctx = ui.ctx().clone();
        let polled = self.input.poll(&ctx);
        self.gamepads = polled.gamepads;
        if let Some(worker) = &self.worker {
            worker.set_buttons(polled.buttons);
            worker
                .shared
                .gamepads
                .store(polled.gamepads, Ordering::Relaxed);
        }
        if polled.exit {
            self.stop_worker();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if polled.toggle_stats {
            self.stats_on = !self.stats_on;
        }
        if polled.restart {
            self.try_boot(self.cli_disc.clone());
        }

        let mut worker_error: Option<String> = None;
        if let Some(worker) = &self.worker {
            let st = worker
                .shared
                .state
                .lock()
                .map(|s| s.clone())
                .unwrap_or_default();
            if let Some(err) = st.error {
                worker_error = Some(err);
            } else {
                if !st.title.is_empty() {
                    self.title = st.title;
                }
                self.fps = st.stats.fps;
                self.step_ms = st.stats.step_ms;
                self.frames = st.stats.frames;
                let next_frame = worker
                    .shared
                    .frames
                    .lock()
                    .ok()
                    .and_then(|mut q| q.pop_front());
                if let Some(f) = next_frame {
                    self.display_size = (f.w, f.h);
                    if let Some(blitter) = &self.blitter {
                        if let Ok(mut b) = blitter.lock() {
                            b.queue_frame(f, Arc::clone(&worker.shared));
                        }
                    } else {
                        let image = egui::ColorImage::from_rgba_unmultiplied(
                            [f.w as usize, f.h as usize],
                            &f.rgba,
                        );
                        worker.shared.recycle_buf(f.rgba);
                        static USE_NEAREST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        let tex_opts = if *USE_NEAREST
                            .get_or_init(|| std::env::var_os("KIDBOX_PS1_NEAREST").is_some())
                        {
                            egui::TextureOptions::NEAREST
                        } else {
                            egui::TextureOptions::LINEAR
                        };
                        match &mut self.tex {
                            Some(tex) => tex.set(image, tex_opts),
                            None => {
                                self.tex = Some(ctx.load_texture("ps1-frame", image, tex_opts));
                            }
                        }
                    }
                }
            }
        }
        if let Some(err) = worker_error {
            self.error = Some(err);
            self.worker = None;
        }

        if self.worker.is_some() {
            // 持续按 Wayland/Weston 硬件 VSync（60Hz）节拍呈现，每次 VSync 从 2 槽队列
            // 稳定弹出 1 帧，消除 59.3Hz vs 60Hz 拍频跳帧与草坪平移抖动。
            ctx.request_repaint();
        } else {
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        let emu_alive = self.worker.is_some() && self.error.is_none();
        let show_hint = emu_alive && self.started.elapsed().as_secs_f32() < HINT_SECS;

        let full = ui.max_rect();
        if let Some(blitter) = &self.blitter {
            let target = fit_4_3(full);
            let blitter_cb = Arc::clone(blitter);
            let cb = CallbackFn::new(move |_info, painter| {
                if let Ok(mut b) = blitter_cb.lock() {
                    b.paint(painter.gl());
                }
            });
            ui.painter()
                .add(egui::PaintCallback { rect: target, callback: Arc::new(cb) });
        } else if let Some(id) = self.tex.as_ref().map(|t| t.id()) {
            let target = fit_4_3(full);
            ui.painter().image(
                id,
                target,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }

        if let Some(err) = &self.error {
            draw_error(ui, full, err);
        }

        if self.stats_on && emu_alive {
            let title = if self.title.is_empty() {
                "PS1"
            } else {
                self.title.as_str()
            };
            let text = format!(
                "{title}   {:.1} fps (UI {:.1})   step {:.1} ms   {}x{}   手柄 {}   Esc/右键 退出  F3 隐藏",
                self.fps,
                self.ui_fps,
                self.step_ms,
                self.display_size.0,
                self.display_size.1,
                self.gamepads
            );
            draw_osd(ui, full, &text);
        }

        if show_hint {
            draw_bottom_hint(
                ui,
                full,
                "方向键 移动 · Z=×  X=○  A=□  S=△ · Enter=Start  Backspace=Select · Esc/鼠标右键 退出",
            );
        }
    }
}

/// 4:3 居中信箱区域（1280x720 → 960x720，320x240 正好整数 3 倍）。
fn fit_4_3(full: egui::Rect) -> egui::Rect {
    let target_w = full.height() * 4.0 / 3.0;
    if full.width() >= target_w {
        egui::Rect::from_center_size(
            full.center(),
            egui::vec2(target_w.round().max(2.0), full.height()),
        )
    } else {
        let h = full.width() * 3.0 / 4.0;
        egui::Rect::from_center_size(
            full.center(),
            egui::vec2(full.width(), h.round().max(2.0)),
        )
    }
}

fn draw_error(ui: &egui::Ui, full: egui::Rect, message: &str) {
    let p = ui.painter();
    p.rect_filled(full, egui::CornerRadius::ZERO, egui::Color32::from_black_alpha(200));
    let wrap = (full.width() * 0.8).clamp(420.0, 1040.0) - 64.0;
    let galley = p.layout(
        message.to_string(),
        egui::FontId::proportional(23.0),
        egui::Color32::from_rgb(255, 240, 224),
        wrap,
    );
    let card_w = (galley.size().x + 96.0).max(520.0).min(full.width() - 40.0);
    let card_h = (galley.size().y + 128.0).min(full.height() - 40.0);
    let card = egui::Rect::from_center_size(full.center(), egui::vec2(card_w, card_h));
    p.rect_filled(
        card,
        egui::CornerRadius::same(20),
        egui::Color32::from_rgba_unmultiplied(40, 30, 24, 238),
    );
    p.rect_stroke(
        card,
        egui::CornerRadius::same(20),
        egui::Stroke::new(3.0, egui::Color32::from_rgb(0xFF, 0x8A, 0x3D)),
        egui::StrokeKind::Inside,
    );
    p.galley(
        egui::pos2(card.center().x - galley.size().x * 0.5, card.top() + 34.0),
        galley,
        egui::Color32::WHITE,
    );
    p.text(
        egui::pos2(card.center().x, card.bottom() - 32.0),
        egui::Align2::CENTER_CENTER,
        "Esc / 鼠标右键 退出 · F5 重新尝试 · F3 状态",
        egui::FontId::proportional(18.0),
        egui::Color32::from_rgb(0xC8, 0xB8, 0xA8),
    );
}

fn draw_osd(ui: &egui::Ui, full: egui::Rect, text: &str) {
    let p = ui.painter();
    let galley = p.layout(
        text.to_string(),
        egui::FontId::proportional(15.5),
        egui::Color32::from_rgb(230, 240, 255),
        full.width() - 60.0,
    );
    let pad = 9.0;
    let rect = egui::Rect::from_min_size(
        full.min + egui::vec2(12.0, 12.0),
        galley.size() + egui::vec2(pad * 2.0, pad * 2.0),
    );
    p.rect_filled(
        rect,
        egui::CornerRadius::same(9),
        egui::Color32::from_rgba_unmultiplied(8, 14, 24, 170),
    );
    p.galley(rect.min + egui::vec2(pad, pad), galley, egui::Color32::WHITE);
}

fn draw_bottom_hint(ui: &egui::Ui, full: egui::Rect, text: &str) {
    let p = ui.painter();
    let galley = p.layout(
        text.to_string(),
        egui::FontId::proportional(17.0),
        egui::Color32::from_rgb(255, 246, 230),
        full.width() * 0.92,
    );
    let size = galley.size();
    let rect = egui::Rect::from_center_size(
        egui::pos2(full.center().x, full.bottom() - 14.0 - (size.y + 20.0) * 0.5),
        size + egui::vec2(36.0, 20.0),
    );
    p.rect_filled(
        rect,
        egui::CornerRadius::same(14),
        egui::Color32::from_rgba_unmultiplied(30, 20, 14, 195),
    );
    p.galley(
        egui::pos2(rect.center().x - size.x * 0.5, rect.center().y - size.y * 0.5),
        galley,
        egui::Color32::WHITE,
    );
}

fn run_gui(cli: Cli) -> eframe::Result<()> {
    let on_tv = cfg!(target_arch = "aarch64")
        || std::env::var("WAYLAND_DISPLAY")
            .map(|v| v.contains("wayland-kb"))
            .unwrap_or(false)
        || std::env::var("KIDBOX_GLES2").is_ok();

    eprintln!(
        "[ps1] KidBox PS1 模拟器（PSoXide 核心，免 BIOS / HLE）| 显示：{} | 窗口：{}",
        if on_tv { "OpenGL ES 2.0（Es100）" } else { "桌面 GL" },
        if on_tv { "全屏（RK3528）" } else { "1280x720 窗口（桌面调试）" }
    );

    let viewport = if on_tv {
        egui::ViewportBuilder::default()
            .with_title("PS1 · KidBox")
            .with_decorations(false)
            .with_transparent(false)
            .with_fullscreen(true)
    } else {
        egui::ViewportBuilder::default()
            .with_title("PS1 · KidBox")
            .with_transparent(false)
            .with_inner_size([1280.0, 720.0])
    };

    let glow_options = eframe::egui_glow::GlowConfiguration {
        shader_version: if on_tv {
            Some(eframe::egui_glow::ShaderVersion::Es100)
        } else {
            None
        },
        ..Default::default()
    };

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        glow_options,
        dithering: false,
        ..Default::default()
    };

    let font_cli = cli.font.clone();
    eframe::run_native(
        "PS1 · KidBox",
        options,
        Box::new(move |cc| {
            install_fonts(&cc.egui_ctx, font_cli.as_deref());
            Ok(Box::new(Ps1App::new(cc, cli, on_tv)))
        }),
    )
}

fn main() {
    let cli = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[ps1] 参数错误：{e}");
            std::process::exit(2);
        }
    };
    if let Some(frames) = cli.headless_frames {
        if let Err(e) = run_headless(&cli, frames.max(1)) {
            eprintln!("[ps1] 无头运行失败：{e}");
            std::process::exit(1);
        }
        return;
    }
    if let Err(e) = run_gui(cli) {
        eprintln!("[ps1] 图形界面启动失败：{e}");
        std::process::exit(1);
    }
}
