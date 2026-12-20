//! 模拟器封装：启动镜像（.cue/.bin/.ccd/.exe/.cpe）、逐帧执行、导出画面与音频、
//! 记忆卡自动落盘。
//!
//! 模拟核心来自 PSoXide（Rust，免 BIOS HLE）：`emulator-core` 提供 CPU/GTE/GPU/SPU/
//! CD-ROM/DMA/Timers/手柄；画面用核心自带的软件光栅 + `Gpu::display_rgba8()` 读出，
//! 不依赖 wgpu（RK3528 的 Mali-450 只有 OpenGL ES 2.0）。

use emulator_core::{fast_boot_disc, Bus, ButtonState, Cpu};
use psx_iso::{Disc, Exe, TrackSource, SECTOR_BYTES};
use psoxide_settings::library::{load_disc_from_bin, load_disc_from_ccd, load_disc_from_cue};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// 单帧最多允许执行的指令步数（防止极端死循环卡死界面）。
const MAX_STEPS_PER_FRAME: u64 = 12_000_000;
/// 记忆卡检查/落盘的最小间隔。
const MEMCARD_SAVE_INTERVAL: Duration = Duration::from_secs(2);
/// PS1 标准记忆卡大小（128 KiB）。
const MEMCARD_SIZE: usize = 128 * 1024;

/// 一帧执行后的结果统计/错误。
pub struct Emulator {
    pub cpu: Cpu,
    pub bus: Bus,
    /// 用于日志/覆盖层的标题（来自镜像元数据或文件名）
    pub title: String,
    /// 记忆卡文件路径（128 KiB `.mcd`，重启后保留游戏存档）
    pub memcard_path: PathBuf,
    last_memcard_check: Instant,
}

impl Emulator {
    /// 无 BIOS（HLE）启动指定镜像，并挂载 1 号手柄与 1 号记忆卡。
    pub fn boot(path: &Path, memcard_path: PathBuf) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!("找不到镜像文件：{}", path.display()));
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        // PS1 光盘最大约 800MB；超过 900MB 的 .iso/.bin 基本是 PS2 镜像（例如实况 10 PS2 版）
        if matches!(ext.as_str(), "iso" | "bin" | "img") {
            if let Ok(meta) = fs::metadata(path) {
                if meta.len() > 900 * 1024 * 1024 {
                    return Err(format!(
                        "{} 有 {:.1} GB，看起来是 PS2 光盘镜像。\nPS1 模拟器无法运行 PS2 游戏；实况足球请使用 PS1 版镜像（.bin + .cue，通常不超过 700MB）。",
                        path.display(),
                        meta.len() as f64 / (1024.0 * 1024.0 * 1024.0)
                    ));
                }
            }
        }

        let fast_mode = std::env::var("KIDBOX_PS1_STRICT_TIMING").is_err()
            && !matches!(
                std::env::var("KIDBOX_PS1_GPU_FAST")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "off" | "false")
            );
        let mut bus = Bus::new_without_bios();
        if fast_mode {
            bus.set_gpu_limit_free_draw(true);
            eprintln!("[ps1] 性能模式已启用（GPU 快速同步 + JIT 快速块执行；KIDBOX_PS1_STRICT_TIMING=1 可切回严格时序）");
        }
        if let Some((bios_path, bios_rom)) = locate_bios_font(path, &memcard_path) {
            if bus.load_hle_font_banks(&bios_rom) {
                eprintln!(
                    "[ps1] 已加载 BIOS 字库：{}（{} KiB）",
                    bios_path.display(),
                    bios_rom.len() / 1024
                );
            }
        }
        let mut cpu = Cpu::new();
        if fast_mode {
            cpu.set_fast_mode(true);
        }
        // 部分实况足球作品（如 WE2002 / 2002 韩版 03/04 名单）的打包脚本表里
        // 32 位指针位于 2 字节对齐地址，内核代码直接 `lw` 读取。真机 R3000A 会
        // 抛 AdEL，但游戏本身按非对齐访问可用来写数据；默认开启兼容（小端组合
        // 读取/拆分写入），需要严格对齐时设置 KIDBOX_PS1_STRICT_ALIGN=1。
        cpu.set_allow_unaligned(std::env::var("KIDBOX_PS1_STRICT_ALIGN").is_err());

        match ext.as_str() {
            "exe" => {
                let bytes = fs::read(path).map_err(|e| format!("读取 PSX-EXE 失败：{e}"))?;
                let exe = Exe::parse(&bytes).map_err(|e| format!("解析 PSX-EXE 失败：{e:?}"))?;
                bus.load_exe_payload(exe.load_addr, &exe.payload);
                bus.clear_exe_bss(exe.bss_addr, exe.bss_size);
                cpu.seed_from_exe(exe.initial_pc, exe.initial_gp, exe.initial_sp());
                bus.enable_hle_bios();
            }
            "cpe" => {
                let bytes = fs::read(path).map_err(|e| format!("读取 CPE 失败：{e}"))?;
                let cpe = emulator_core::cpe::Cpe::parse(&bytes)
                    .map_err(|e| format!("解析 CPE 失败：{e:?}"))?;
                for (addr, data) in &cpe.segments {
                    bus.load_exe_payload(*addr, data);
                }
                let entry = cpe.entry_point().unwrap_or_default();
                cpu.seed_from_exe(entry, 0, Some(0x801f_fff0));
                bus.enable_hle_bios();
            }
            "bin" | "cue" | "ccd" | "iso" => {
                let disc = match ext.as_str() {
                    "bin" => load_disc_from_bin(path),
                    "cue" => load_disc_from_cue(path),
                    "iso" => load_iso_or_raw(path),
                    _ => load_disc_from_ccd(path),
                }
                .map_err(|e| format!("加载光盘镜像失败：{e}"))?;
                fast_boot_disc(&mut bus, &mut cpu, &disc)
                    .map_err(|e| format!("启动光盘失败：{e:?}"))?;
                bus.cdrom.insert_disc(Some(disc));
            }
            other => {
                return Err(format!(
                    "不支持的镜像格式 .{other}（支持 .cue / .bin / .ccd / .iso / .exe）"
                ));
            }
        }

        bus.attach_digital_pad_port1();
        // 记忆卡：已有合法 128KiB 文件就载入；否则让核心新建一张已格式化的空卡
        let card = fs::read(&memcard_path)
            .ok()
            .filter(|b| b.len() == MEMCARD_SIZE)
            .unwrap_or_default();
        bus.attach_memcard_port1(card);

        #[cfg(target_arch = "aarch64")]
        {
            let want_jit = !matches!(
                std::env::var("PSOXIDE_JIT")
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("0" | "off" | "false")
            );
            if want_jit && psoxide_jit::install_tier(&mut cpu).is_some() {
                eprintln!("[ps1] 已启用 AArch64 原生 JIT 层");
            } else {
                eprintln!("[ps1] 使用批量解释器核心（PSOXIDE_JIT=0）");
            }
        }

        // Optional test state restore (x86-captured determinism state).
        if let Ok(state_path) = std::env::var("KIDBOX_PS1_LOAD_STATE") {
            if !state_path.is_empty() {
                let bytes = fs::read(&state_path)
                    .map_err(|e| format!("读取存档状态失败 {state_path}：{e}"))?;
                let state: emulator_core::EmulatorState = postcard::from_bytes(&bytes)
                    .map_err(|e| format!("解析存档状态失败：{e}"))?;
                let mut boot_bus = bus;
                let mut state = state;
                state.bus.restore_excluded_from(&mut boot_bus);
                bus = state.bus;
                cpu = state.cpu;
                if fast_mode {
                    bus.set_gpu_limit_free_draw(true);
                    cpu.set_fast_mode(true);
                }
                cpu.set_allow_unaligned(std::env::var("KIDBOX_PS1_STRICT_ALIGN").is_err());
                #[cfg(target_arch = "aarch64")]
                {
                    let want_jit = !matches!(
                        std::env::var("PSOXIDE_JIT")
                            .ok()
                            .as_deref()
                            .map(str::trim),
                        Some("0" | "off" | "false")
                    );
                    if want_jit {
                        let _ = psoxide_jit::install_tier(&mut cpu);
                    }
                }
                eprintln!("[ps1] 已载入测试存档状态：{state_path}");
            }
        }
        let title = psoxide_settings::library::entry_for_path(path)
            .map(|e| e.title)
            .ok()
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("PS1")
                    .to_string()
            });

        Ok(Self {
            cpu,
            bus,
            title,
            memcard_path,
            last_memcard_check: Instant::now(),
        })
    }

    /// 把当前按键位图写入手柄 1 号端口（每帧执行前调用）。
    pub fn set_buttons(&mut self, bits: u16) {
        self.bus.set_port1_buttons(ButtonState::from_bits(bits));
    }

    /// 保存测试用模拟状态（CPU + 总线，跨架构一致的 postcard 编码）。
    pub fn save_state(&mut self, path: &Path) -> Result<(), String> {
        self.bus.gpu.sync_async_worker();
        let bytes = postcard::to_allocvec(&emulator_core::EmulatorStateRef {
            cpu: &self.cpu,
            bus: &self.bus,
        })
        .map_err(|e| format!("序列化存档状态失败：{e}"))?;
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, bytes).map_err(|e| format!("写入存档状态失败：{e}"))
    }

    /// 启用独立后台软件 GPU 光栅线程（将 GP0 光栅化与显示 RGBA 转换卸载到空闲 CPU 核）。
    pub fn enable_async_gpu(
        &mut self,
        rgb565: bool,
        on_present: Box<dyn FnMut(Vec<u8>, u32, u32) + Send>,
    ) {
        if let Ok(bytes) = postcard::to_allocvec(&self.bus.gpu) {
            if let Ok(worker_gpu) = postcard::from_bytes::<emulator_core::Gpu>(&bytes) {
                self.bus
                    .gpu
                    .enable_async_worker(worker_gpu, rgb565, on_present);
                eprintln!(
                    "[ps1] 已启用异步 GPU 光栅线程（ps1-gpu，CPU/GPU 双核并行，格式={}）",
                    if rgb565 { "RGB565" } else { "RGBA8" }
                );
            }
        }
    }

    /// 请求异步 GPU 线程输出当前帧（复用 `spare_buf`）；若未启用异步 GPU 返回 `false`。
    pub fn async_present(&mut self, spare_buf: Vec<u8>) -> bool {
        self.bus.gpu.async_present(spare_buf)
    }

    /// 同步等待异步 GPU 完成并回写 VRAM（截图或存档前调用）。
    pub fn sync_gpu(&mut self) {
        self.bus.gpu.sync_async_worker();
    }

    /// 模拟一个 PS1 帧（一个 vblank 周期的 CPU 周期预算），并推进 SPU 音频。
    pub fn step_frame(&mut self) -> Result<(), String> {
        let budget = self.bus.vblank_period().max(1);
        let target = self.bus.cycles().saturating_add(budget);
        let (_, result) = self
            .cpu
            .run(&mut self.bus, MAX_STEPS_PER_FRAME, target, |_| false);
        if let Err(error) = result {
            return Err(format!(
                "模拟器执行异常（PC=0x{:08x}）：{error:?}",
                self.cpu.pc()
            ));
        }
        self.bus.run_spu_to_current_cycle();
        Ok(())
    }

    /// 取出本帧新产生的 44.1kHz 立体声音频样本。
    pub fn drain_audio(&mut self) -> Vec<(i16, i16)> {
        self.bus.spu.drain_audio()
    }

    /// 读取当前显示画面（RGBA8，宽高）；显示关闭时返回 320x240 黑屏。
    pub fn frame_image(&self) -> (Vec<u8>, u32, u32) {
        let mut buf = Vec::new();
        let (w, h) = self.frame_image_into(&mut buf);
        (buf, w, h)
    }

    /// 复用缓冲区版本：避免每帧分配/释放 ~500 KiB RGBA 缓冲。
    pub fn frame_image_into(&self, buf: &mut Vec<u8>) -> (u32, u32) {
        if !self.bus.gpu.display_enabled() {
            let need = 320 * 240 * 4;
            buf.resize(need, 0);
            for px in buf.chunks_exact_mut(4) {
                px.copy_from_slice(&[0u8, 0, 0, 255]);
            }
            return (320, 240);
        }
        self.bus
            .gpu
            .display_rgba8_into(emulator_core::Deinterlace::Weave, buf)
    }

    /// 定期检查记忆卡是否有改动并落盘（游戏写入存档后 2 秒内保存）。
    pub fn poll_memcard(&mut self) {
        if self.last_memcard_check.elapsed() < MEMCARD_SAVE_INTERVAL {
            return;
        }
        self.last_memcard_check = Instant::now();
        self.flush_memcard();
    }

    /// 立即把记忆卡写入 `.mcd` 文件（仅当卡有改动）。
    pub fn flush_memcard(&mut self) {
        if let Some(bytes) = self.bus.memcard_port1_snapshot() {
            if let Some(parent) = self.memcard_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let tmp = self.memcard_path.with_extension("mcd.tmp");
            if fs::write(&tmp, &bytes).is_ok() {
                let _ = fs::rename(&tmp, &self.memcard_path);
            }
        }
    }
}

impl Drop for Emulator {
    fn drop(&mut self) {
        self.flush_memcard();
    }
}

/// 加载 `.iso`：若本身已是 2352 字节原始扇区（带 CD-XA 同步头）则直接按 BIN 读；
/// 否则视为 2048 字节/扇区的用户数据 ISO，按需合成 Mode 2 Form 1 原始扇区
/// （PS1 的 CD 控制器按 2352 字节原始扇区读盘）。
fn load_iso_or_raw(path: &Path) -> Result<Disc, String> {
    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut head = [0u8; 12];
    let got = file.read(&mut head).map_err(|e| e.to_string())?;
    let raw_sync = got == 12
        && head[0] == 0x00
        && head[1..11].iter().all(|&b| b == 0xFF)
        && head[11] == 0x00;
    if raw_sync && len % SECTOR_BYTES as u64 == 0 {
        return load_disc_from_bin(path);
    }
    if len == 0 || len % 2048 != 0 {
        return Err(format!(
            "无法识别的 .iso（{} 字节，既不是 2352 原始扇区也不是 2048 用户数据 ISO）",
            len
        ));
    }
    let sectors = (len / 2048) as u32;
    drop(file);
    let file = fs::File::open(path).map_err(|e| e.to_string())?;
    Ok(Disc::from_source(Box::new(IsoFileSource {
        file: Mutex::new(file),
        sectors,
    })))
}

/// 2048 字节用户数据 ISO → 2352 字节 Mode 2 Form 1 原始扇区（按需读取，不整盘进内存）。
struct IsoFileSource {
    file: Mutex<fs::File>,
    sectors: u32,
}

impl IsoFileSource {
    fn build_sector(&self, lba: u32) -> Option<[u8; SECTOR_BYTES]> {
        if lba >= self.sectors {
            return None;
        }
        let mut data = [0u8; 2048];
        {
            let mut file = self.file.lock().ok()?;
            file.seek(SeekFrom::Start(u64::from(lba) * 2048)).ok()?;
            file.read_exact(&mut data).ok()?;
        }
        let mut sector = [0u8; SECTOR_BYTES];
        sector[0] = 0x00;
        sector[1..11].fill(0xFF);
        sector[11] = 0x00;
        let msf = lba + 150;
        let bcd = |v: u32| -> u8 { (((v / 10) << 4) | (v % 10)) as u8 };
        sector[12] = bcd(msf / (75 * 60));
        sector[13] = bcd((msf / 75) % 60);
        sector[14] = bcd(msf % 75);
        sector[15] = 0x02;
        // 子头：文件号/通道/子模式(数据 Form1=0x08)/编码信息 两组相同
        sector[16..24].copy_from_slice(&[0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x08, 0x00]);
        sector[24..2072].copy_from_slice(&data);
        psx_iso::protect_mode2_form1(&mut sector);
        Some(sector)
    }
}

impl TrackSource for IsoFileSource {
    fn len(&self) -> u64 {
        u64::from(self.sectors) * SECTOR_BYTES as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < out.len() {
            let pos = offset + done as u64;
            let lba = (pos / SECTOR_BYTES as u64) as u32;
            let in_off = (pos % SECTOR_BYTES as u64) as usize;
            let Some(sector) = self.build_sector(lba) else {
                return false;
            };
            let take = (SECTOR_BYTES - in_off).min(out.len() - done);
            out[done..done + take].copy_from_slice(&sector[in_off..in_off + take]);
            done += take;
        }
        true
    }
}

/// 查找用户提供的 512 KiB PS1 BIOS 镜像（仅取其中的 JIS 字体库替换 HLE 字体占位方格）：
/// 环境变量 `KIDBOX_PS1_BIOS_BIN` → 游戏镜像同目录 `BIOS.BIN` → 用户数据目录 `BIOS.BIN`。
fn locate_bios_font(disc: &Path, memcard: &Path) -> Option<(PathBuf, Vec<u8>)> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("KIDBOX_PS1_BIOS_BIN") {
        if !p.trim().is_empty() {
            candidates.push(PathBuf::from(p));
        }
    }
    if let Some(dir) = disc.parent() {
        candidates.push(dir.join("BIOS.BIN"));
        candidates.push(dir.join("bios.bin"));
    }
    if let Some(dir) = memcard.parent() {
        candidates.push(dir.join("BIOS.BIN"));
        candidates.push(dir.join("bios.bin"));
    }
    for candidate in candidates {
        if let Ok(meta) = fs::metadata(&candidate) {
            if meta.len() == 512 * 1024 {
                if let Ok(bytes) = fs::read(&candidate) {
                    return Some((candidate, bytes));
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 生成一张带 SYSTEM.CNF + PSX.EXE 的测试盘：同时验证 .bin 与 2048 字节 .iso 合成路径。
    #[test]
    fn boots_generated_bin_and_user_iso() {
        let exe = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("games")
                .join("game-pong.exe"),
        )
        .expect("读自带演示 exe");
        let mut builder = psx_iso::IsoBuilder::new();
        builder.add_file("SYSTEM.CNF;1", psx_iso::default_system_cnf());
        builder.add_file("PSX.EXE;1", exe);
        let raw_bin = builder.build_bin();
        let user_iso: Vec<u8> = raw_bin
            .chunks_exact(SECTOR_BYTES)
            .flat_map(|s| s[24..2072].to_vec())
            .collect();

        let dir = std::env::temp_dir().join(format!("kidbox-ps1-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let bin_path = dir.join("test.bin");
        let iso_path = dir.join("test.iso");
        fs::write(&bin_path, &raw_bin).unwrap();
        fs::write(&iso_path, &user_iso).unwrap();

        for path in [&bin_path, &iso_path] {
            let card = dir.join("card.mcd");
            let mut emu = Emulator::boot(path, card).unwrap_or_else(|e| panic!("{:?}: {e}", path));
            for _ in 0..20 {
                emu.step_frame().unwrap();
            }
            let (rgba, w, h) = emu.frame_image();
            assert_eq!((w, h), (320, 240));
            assert!(rgba.iter().any(|&b| b != 0), "开机 20 帧后画面不应全黑");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
