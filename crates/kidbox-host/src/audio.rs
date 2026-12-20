//! 系统音量控制（PipeWire / wpctl）。
//!
//! - 通过 `wpctl get-volume @DEFAULT_AUDIO_SINK@` 读取默认输出设备的音量与静音；
//! - 通过 `wpctl set-volume` / `wpctl set-mute` 修改；
//! - kidbox-host 由 systemd 启动时 `XDG_RUNTIME_DIR=/run/kidbox`，而 PipeWire
//!   用户会话在 `/run/user/1000`，所以执行 wpctl 时显式指向找到的音频运行时目录；
//! - 所有命令都在后台 worker 线程执行（高频拖动 / 连按会合并成一批），结果经
//!   通道回传，并通过 `egui::Context::request_repaint()` 唤醒界面；
//! - 每次真实调音量成功（或取消静音成功）后，去抖播放一段 0.2 秒的中央 C 试听音
//!   （`pw-play --raw ... -` 从 stdin 读内嵌 PCM，走当前系统音量，无需临时文件）；
//! - 测试可用 `KIDBOX_WPCTL` 覆盖 wpctl 路径、`KIDBOX_PW_PLAY` 覆盖 pw-play 路径，
//!   `KIDBOX_AUDIO_RUNTIME_DIR` 覆盖运行时目录。

use eframe::egui;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

/// 测试/特殊环境可覆盖 wpctl 路径。
pub const WPCTL_ENV: &str = "KIDBOX_WPCTL";
/// 测试/特殊环境可覆盖试听音播放器（pw-play）路径。
pub const PW_PLAY_ENV: &str = "KIDBOX_PW_PLAY";
/// 测试/特殊环境可覆盖音频运行时目录（对应 XDG_RUNTIME_DIR）。
pub const AUDIO_RUNTIME_ENV: &str = "KIDBOX_AUDIO_RUNTIME_DIR";

/// 默认输出设备（PipeWire 特殊 ID）。
const SINK: &str = "@DEFAULT_AUDIO_SINK@";
/// 空闲桌面周期刷新间隔（和其他应用/系统改动保持同步）。
const REFRESH_INTERVAL: Duration = Duration::from_secs(2);
/// 单次 wpctl 调用超时。
const CMD_TIMEOUT: Duration = Duration::from_millis(1500);
/// 调音量成功后等待多久播放试听音（拖动/连按时不断重置，只响最后一下）。
const PREVIEW_DEBOUNCE: Duration = Duration::from_millis(110);

/// 音频输出当前状态。
#[derive(Clone, Debug, PartialEq)]
pub struct AudioState {
    /// 0.0..=1.0（100 级）
    pub volume: f32,
    /// 是否静音
    pub muted: bool,
    /// 是否存在可用的默认输出设备（蓝牙音箱 / HDMI / USB 声卡等）
    pub available: bool,
}

impl AudioState {
    pub fn unavailable() -> Self {
        Self {
            volume: 0.0,
            muted: false,
            available: false,
        }
    }

    /// 百分比（四舍五入到整数）。
    pub fn percent(&self) -> i32 {
        (self.volume.clamp(0.0, 1.0) * 100.0).round() as i32
    }
}

#[derive(Clone, Debug)]
enum AudioCmd {
    Refresh { seq: u64 },
    SetVolume { value: f32, seq: u64 },
    SetMute { muted: bool, seq: u64 },
}

struct AudioMsg {
    state: AudioState,
    seq: u64,
}

/// 音量控制句柄（UI 线程持有）。
///
/// 设置音量/静音会先乐观更新本地状态（界面立即响应），后台线程执行完成后
/// 回传权威状态；带序号过滤过期响应，避免高频操作时旧值回跳。
pub struct AudioControl {
    state: AudioState,
    tx: Sender<AudioCmd>,
    rx: Receiver<AudioMsg>,
    sent_seq: u64,
    last_refresh: Instant,
}

impl AudioControl {
    pub fn new(wake: Option<egui::Context>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<AudioCmd>();
        let (msg_tx, msg_rx) = mpsc::channel::<AudioMsg>();
        let _ = thread::Builder::new()
            .name("kidbox-audio".to_string())
            .spawn(move || worker_loop(cmd_rx, msg_tx, wake));
        Self {
            state: AudioState::unavailable(),
            tx: cmd_tx,
            rx: msg_rx,
            sent_seq: 0,
            last_refresh: Instant::now(),
        }
    }

    pub fn state(&self) -> &AudioState {
        &self.state
    }

    pub fn available(&self) -> bool {
        self.state.available
    }

    pub fn volume(&self) -> f32 {
        self.state.volume
    }

    pub fn muted(&self) -> bool {
        self.state.muted
    }

    /// 每帧调用：接收后台回报；返回状态是否发生变化（用于决定是否重绘）。
    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        while let Ok(msg) = self.rx.try_recv() {
            // 序号落后说明本地已有更新的操作在途，丢弃这个过期快照
            if msg.seq < self.sent_seq {
                continue;
            }
            if msg.state != self.state {
                self.state = msg.state;
                changed = true;
            }
        }
        changed
    }

    /// 空闲桌面周期调用：定时向后台要一次最新状态。
    pub fn tick(&mut self) {
        if self.last_refresh.elapsed() < REFRESH_INTERVAL {
            return;
        }
        self.last_refresh = Instant::now();
        self.sent_seq += 1;
        let _ = self
            .tx
            .send(AudioCmd::Refresh { seq: self.sent_seq });
    }

    /// 设置绝对音量（0.0..=1.0，量化到 1%）；调节时自动取消静音。
    pub fn set_volume(&mut self, value: f32) {
        if !self.state.available {
            return;
        }
        let v = ((value.clamp(0.0, 1.0)) * 100.0).round() / 100.0;
        if self.state.muted == false && (v - self.state.volume).abs() < 0.005 {
            return;
        }
        self.state.volume = v;
        self.state.muted = false;
        self.last_refresh = Instant::now();
        self.sent_seq += 1;
        let _ = self.tx.send(AudioCmd::SetVolume {
            value: v,
            seq: self.sent_seq,
        });
    }

    /// 相对调节（步进见 UI 的 `VOLUME_STEP`）。
    pub fn adjust(&mut self, delta: f32) {
        if !self.state.available {
            return;
        }
        self.set_volume(self.state.volume + delta);
    }

    /// 切换静音。
    pub fn toggle_mute(&mut self) {
        if !self.state.available {
            return;
        }
        self.set_muted(!self.state.muted);
    }

    pub fn set_muted(&mut self, muted: bool) {
        if !self.state.available || self.state.muted == muted {
            return;
        }
        self.state.muted = muted;
        self.last_refresh = Instant::now();
        self.sent_seq += 1;
        let _ = self.tx.send(AudioCmd::SetMute {
            muted,
            seq: self.sent_seq,
        });
    }
}

fn worker_loop(rx: Receiver<AudioCmd>, tx: Sender<AudioMsg>, wake: Option<egui::Context>) {
    let mut backend = Backend::detect();
    let mut last = backend.query();

    let send = |state: &AudioState, seq: u64| {
        let _ = tx.send(AudioMsg {
            state: state.clone(),
            seq,
        });
        if let Some(ctx) = &wake {
            ctx.request_repaint();
        }
    };
    // 首次查询结果（seq=0，初始 sent_seq 也是 0，会被接受）
    send(&last, 0);

    // 试听音去抖：成功后延迟 ~110ms 播放；期间再次调节会重置计时并打断上一声。
    let mut preview_due: Option<Instant> = None;
    let mut preview_child: Option<Child> = None;

    loop {
        // 回收已经播完的试听子进程，避免僵尸进程
        if let Some(child) = preview_child.as_mut() {
            if let Ok(Some(_)) = child.try_wait() {
                preview_child = None;
            }
        }

        // 有待播放的试听音时用 recv_timeout 等到点；否则阻塞等待新命令
        let first = match preview_due {
            Some(due) => {
                let wait = due.saturating_duration_since(Instant::now());
                match rx.recv_timeout(wait) {
                    Ok(cmd) => cmd,
                    Err(RecvTimeoutError::Timeout) => {
                        preview_due = None;
                        if let Some(mut old) = preview_child.take() {
                            let _ = old.kill();
                            let _ = old.wait();
                        }
                        preview_child = backend.spawn_preview();
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            None => match rx.recv() {
                Ok(cmd) => cmd,
                Err(_) => break,
            },
        };

        // 合并已排队的后续命令，拖动/连按时只执行最终状态，避免命令积压
        let mut batch = vec![first];
        while let Ok(c) = rx.try_recv() {
            batch.push(c);
        }
        let mut seq = 0u64;
        let mut need_query = false;
        let mut preview_requested = false;
        for cmd in batch {
            match cmd {
                AudioCmd::Refresh { seq: s } => {
                    seq = seq.max(s);
                    need_query = true;
                }
                AudioCmd::SetVolume { value, seq: s } => {
                    seq = seq.max(s);
                    if !last.available {
                        continue;
                    }
                    if last.muted {
                        if let Err(e) = backend.set_mute(false) {
                            eprintln!("[audio] 取消静音失败: {e}");
                            need_query = true;
                        }
                    }
                    match backend.set_volume(value) {
                        Ok(()) => {
                            last.volume = value;
                            last.muted = false;
                            // 修改成功 → 触发试听音
                            preview_requested = true;
                        }
                        Err(e) => {
                            eprintln!("[audio] 设置音量失败: {e}");
                            need_query = true;
                        }
                    }
                }
                AudioCmd::SetMute { muted, seq: s } => {
                    seq = seq.max(s);
                    if !last.available {
                        continue;
                    }
                    match backend.set_mute(muted) {
                        Ok(()) => {
                            last.muted = muted;
                            // 取消静音成功也响一声，方便确认声音回来了
                            if !muted {
                                preview_requested = true;
                            }
                        }
                        Err(e) => {
                            eprintln!("[audio] 设置静音失败: {e}");
                            need_query = true;
                        }
                    }
                }
            }
        }
        if need_query {
            last = backend.query();
        }
        // 最终处于“有输出且未静音”且本轮有成功修改 → 安排试听；否则取消未播放的试听
        if last.available && !last.muted {
            if preview_requested {
                preview_due = Some(Instant::now() + PREVIEW_DEBOUNCE);
            }
        } else {
            preview_due = None;
            if let Some(mut old) = preview_child.take() {
                let _ = old.kill();
                let _ = old.wait();
            }
        }
        send(&last, seq);
    }

    if let Some(mut old) = preview_child.take() {
        let _ = old.kill();
        let _ = old.wait();
    }
}

struct Backend {
    cli: String,
    /// 试听音播放器（pw-play）
    preview_cli: String,
    runtime: Option<PathBuf>,
    /// 已打印过“不可用”日志（避免每 2 秒刷屏）
    failed: bool,
    /// 已打印过“无法播放试听音”日志（避免每次调节刷屏）
    preview_warned: bool,
    /// 内嵌的试听音 PCM（48kHz 单声道 s16le）
    preview_pcm: Vec<u8>,
}

impl Backend {
    fn detect() -> Self {
        let cli = std::env::var(WPCTL_ENV)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "wpctl".to_string());
        let preview_cli = std::env::var(PW_PLAY_ENV)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "pw-play".to_string());
        let runtime = audio_runtime_dir();
        Self {
            cli,
            preview_cli,
            runtime,
            failed: false,
            preview_warned: false,
            preview_pcm: build_preview_pcm(),
        }
    }

    fn query(&mut self) -> AudioState {
        let parsed = (|| -> Result<AudioState, String> {
            let out = run_wpctl(&self.cli, self.runtime.as_deref(), &["get-volume", SINK])?;
            let st = parse_volume(&out)
                .ok_or_else(|| format!("无法解析 wpctl 输出: {}", out.trim()))?;
            // PipeWire 在没有真实输出设备时会自动创建 "Dummy Output"（node.name = auto_null），
            // 此时 get-volume 仍会返回数值；识别为无输出设备，避免界面显示调不出声音的假音量。
            // inspect 失败不致命（旧版本 wpctl 或权限受限时仍按 get-volume 结果处理）。
            if let Ok(info) = run_wpctl(&self.cli, self.runtime.as_deref(), &["inspect", SINK]) {
                if is_dummy_sink(&info) {
                    return Err("没有可用的音频输出设备（仅 Dummy Output）".to_string());
                }
            }
            Ok(st)
        })();
        match parsed {
            Ok(st) => {
                if self.failed {
                    eprintln!("[audio] 音频输出已可用（音量 {}%）", st.percent());
                    self.failed = false;
                }
                st
            }
            Err(e) => {
                if !self.failed {
                    eprintln!("[audio] 音频输出不可用: {e}");
                    self.failed = true;
                }
                AudioState::unavailable()
            }
        }
    }

    fn set_volume(&self, value: f32) -> Result<(), String> {
        let pct = (value.clamp(0.0, 1.0) * 100.0).round() as i32;
        run_wpctl(
            &self.cli,
            self.runtime.as_deref(),
            &["set-volume", SINK, &format!("{pct}%")],
        )
        .map(|_| ())
    }

    fn set_mute(&self, muted: bool) -> Result<(), String> {
        run_wpctl(
            &self.cli,
            self.runtime.as_deref(),
            &["set-mute", SINK, if muted { "1" } else { "0" }],
        )
        .map(|_| ())
    }

    /// 播放一段短试听音：不等待播放结束，返回子进程句柄供下次播放前打断。
    /// 音频流音量固定 1.0，实际响度由系统默认输出设备的音量决定。
    fn spawn_preview(&mut self) -> Option<Child> {
        let mut cmd = Command::new(&self.preview_cli);
        cmd.args([
            "--raw",
            "--format",
            "s16",
            "--rate",
            "48000",
            "--channels",
            "1",
            "--volume",
            "1.0",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
        if let Some(dir) = &self.runtime {
            cmd.env("XDG_RUNTIME_DIR", dir);
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                if !self.preview_warned {
                    eprintln!("[audio] 无法播放试听音（{}）: {e}", self.preview_cli);
                    self.preview_warned = true;
                }
                return None;
            }
        };
        if let Some(mut stdin) = child.stdin.take() {
            // PCM 很短（约 19KB），一次写入不会堵住；drop stdin 后 pw-play 收到 EOF 开始/结束播放
            let _ = stdin.write_all(&self.preview_pcm);
        }
        Some(child)
    }
}

/// 生成试听音 PCM：48kHz 单声道 s16le，约 0.2 秒的柔和“叮”声——基音为中央 C
/// （C4 = 261.63Hz，叠加少量二次谐波 523.25Hz），首尾淡入淡出避免爆音。
fn build_preview_pcm() -> Vec<u8> {
    const SR: f32 = 48_000.0;
    const DUR: f32 = 0.20;
    /// 中央 C（C4）。
    const MIDDLE_C_HZ: f32 = 261.63;
    const TWO_PI: f32 = std::f32::consts::TAU;
    let n = (SR * DUR) as usize;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = i as f32 / SR;
        let attack = (t / 0.006).min(1.0);
        let release = ((DUR - t) / 0.045).min(1.0);
        let env = attack * release;
        let s = (TWO_PI * MIDDLE_C_HZ * t).sin()
            + 0.22 * (TWO_PI * MIDDLE_C_HZ * 2.0 * t).sin();
        let v = (s * 0.40 * env * 32767.0).clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// 判断 `wpctl inspect @DEFAULT_AUDIO_SINK@` 的输出是否是 PipeWire 自动生成的 Dummy Output。
fn is_dummy_sink(inspect_output: &str) -> bool {
    inspect_output.lines().any(|l| {
        let line = l.trim();
        let line = line.strip_prefix('*').map(str::trim_start).unwrap_or(line);
        line == "node.name = \"auto_null\""
    })
}

/// 解析 `wpctl get-volume @DEFAULT_AUDIO_SINK@` 的标准输出：
/// `Volume: 0.70` 或 `Volume: 0.70 [MUTED]`。
fn parse_volume(output: &str) -> Option<AudioState> {
    for line in output.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("Volume:") {
            let volume: f32 = rest.split_whitespace().next()?.parse().ok()?;
            let muted = rest.contains("[MUTED]");
            return Some(AudioState {
                volume: volume.clamp(0.0, 1.0),
                muted,
                available: true,
            });
        }
    }
    None
}

/// 查找 PipeWire 用户会话的运行时目录。
///
/// kidbox-host 由 systemd 以 `XDG_RUNTIME_DIR=/run/kidbox` 启动，但 PipeWire
/// 在 `/run/user/<uid>` 下；优先用显式覆盖、其次 XDG_RUNTIME_DIR（若其中有
/// pipewire-0）、再扫描 /run/user/<uid>，最后回退继承的 XDG_RUNTIME_DIR。
fn audio_runtime_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os(AUDIO_RUNTIME_ENV) {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return Some(p);
        }
    }
    let has_pipewire = |p: &Path| p.join("pipewire-0").exists();
    let xdg = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    if let Some(p) = &xdg {
        if has_pipewire(p) {
            return Some(p.clone());
        }
    }

    #[cfg(unix)]
    {
        let base = Path::new("/run/user");
        if let Ok(rd) = std::fs::read_dir(base) {
            let mut dirs: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| has_pipewire(p))
                .collect();
            let uid = unsafe { libc::geteuid() };
            let own = base.join(uid.to_string());
            if dirs.iter().any(|p| p == &own) {
                return Some(own);
            }
            dirs.sort();
            if let Some(p) = dirs.into_iter().next() {
                return Some(p);
            }
        }
    }
    xdg
}

/// 带硬超时运行 wpctl：stdout 返回，失败时带上 stderr 最后一行（跳过 RTKit 警告）。
fn run_wpctl(cli: &str, runtime: Option<&Path>, args: &[&str]) -> Result<String, String> {
    let mut cmd = Command::new(cli);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = runtime {
        cmd.env("XDG_RUNTIME_DIR", dir);
    }
    let mut child = cmd.spawn().map_err(|e| format!("无法执行 {cli}: {e}"))?;
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    let deadline = Instant::now() + CMD_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("{cli} 执行超时"));
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("等待 {cli} 失败: {e}"));
            }
        }
    };
    let mut out = String::new();
    if let Some(mut s) = stdout.take() {
        let _ = s.read_to_string(&mut out);
    }
    let mut err = String::new();
    if let Some(mut s) = stderr.take() {
        let _ = s.read_to_string(&mut err);
    }
    if !status.success() {
        let last_line = err
            .lines()
            .rev()
            .map(|l| l.trim())
            .find(|l| !l.is_empty())
            .unwrap_or("无错误输出");
        return Err(format!("{cli} 失败（{status}）: {last_line}"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_volume_variants() {
        let st = parse_volume("Volume: 0.70\n").expect("应解析普通音量");
        assert!((st.volume - 0.70).abs() < 1e-6);
        assert!(!st.muted);
        assert!(st.available);
        assert_eq!(st.percent(), 70);

        let st = parse_volume("Volume: 0.35 [MUTED]\n").expect("应解析静音状态");
        assert!((st.volume - 0.35).abs() < 1e-6);
        assert!(st.muted);
        assert_eq!(st.percent(), 35);

        assert!(parse_volume("").is_none());
        assert!(parse_volume("No default sink\n").is_none());
        assert!(parse_volume("Volume: abc\n").is_none());
    }

    #[test]
    fn dummy_output_is_not_a_real_sink() {
        let dummy = "  * media.class = \"Audio/Sink\"\n  * node.description = \"Dummy Output\"\n  * node.name = \"auto_null\"\n";
        let real = "  * media.class = \"Audio/Sink\"\n  * node.description = \"soundcore Motion 300\"\n  * node.name = \"bluez_output.F4_2B_7D_28_7E_C8.1\"\n";
        assert!(is_dummy_sink(dummy));
        assert!(!is_dummy_sink(real));
        assert!(!is_dummy_sink(""));
    }

    #[test]
    fn numeric_adjustments_are_clamped_and_quantized() {
        assert_eq!(AudioState::unavailable().percent(), 0);
        let mut st = AudioState {
            volume: 0.667,
            muted: true,
            available: true,
        };
        assert_eq!(st.percent(), 67);
        st.volume = 1.4;
        assert_eq!(st.percent(), 100);
        st.volume = -0.3;
        assert_eq!(st.percent(), 0);
    }

    #[test]
    fn preview_pcm_is_short_faded_and_bounded() {
        let pcm = build_preview_pcm();
        // 48kHz 单声道 s16le 0.20 秒 = 9600 采样 = 19200 字节
        assert_eq!(pcm.len(), 19_200);
        let samples: Vec<i16> = pcm
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        let peak = samples.iter().map(|s| s.abs()).max().unwrap_or(0);
        assert!(
            (8_000..30_000).contains(&peak),
            "试听音应清晰但不削波，peak={peak}"
        );
        assert!(samples[0].abs() < 200, "开头应淡入");
        assert!(samples[samples.len() - 1].abs() < 200, "结尾应淡出");
        // 基频为中央 C（C4 = 261.63Hz）：0.2 秒内约 52 个过零周期
        let rising_zero_crossings = samples
            .windows(2)
            .filter(|w| w[0] <= 0 && w[1] > 0)
            .count();
        assert!(
            (46..=58).contains(&rising_zero_crossings),
            "试听音应为中央 C（0.2 秒约 52 个周期过零），实际周期数={rising_zero_crossings}"
        );
    }

    /// 用假的 wpctl + pw-play 脚本跑通：初始查询 → 调音量（成功后播放试听音）→
    /// 静音（不播放）→ 调音量自动取消静音（再次播放试听音）。
    #[cfg(unix)]
    #[test]
    fn fake_wpctl_roundtrip() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("kidbox-audio-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("创建临时目录");
        let state = dir.join("state");
        let marks = dir.join("played");
        let script = dir.join("wpctl");
        let body = format!(
            "#!/bin/sh\nSTATE=\"{}\"\n[ -f \"$STATE\" ] || printf 'Volume: 0.50\\n' > \"$STATE\"\ncase \"$1\" in\n  get-volume) cat \"$STATE\" ;;\n  inspect) echo '  * node.name = \"fake_sink\"' ;;\n  set-volume)\n    v=${{3%\\%}}\n    awk -v p=\"$v\" 'BEGIN {{ printf \"Volume: %.2f\\n\", p/100.0 }}' > \"$STATE\" ;;\n  set-mute)\n    if [ \"$3\" = \"1\" ]; then\n      grep -q MUTED \"$STATE\" || sed -i 's/$/ [MUTED]/' \"$STATE\"\n    else\n      sed -i 's/ \\[MUTED\\]//' \"$STATE\"\n    fi ;;\nesac\n",
            state.display()
        );
        std::fs::write(&script, body).expect("写入假 wpctl");
        let mut perms = std::fs::metadata(&script).expect("stat").permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script, perms).expect("chmod");

        // 假 pw-play：把 stdin 的 PCM 读掉并记录一次播放（同时记录参数）
        let preview = dir.join("pw-play");
        let preview_body = format!(
            "#!/bin/sh\ncat > \"{}/pcm.bin\"\nprintf '%s\\n' \"$*\" >> \"{}/played.args\"\nprintf 'x' >> \"{}\"\n",
            dir.display(),
            dir.display(),
            marks.display()
        );
        std::fs::write(&preview, preview_body).expect("写入假 pw-play");
        let mut perms = std::fs::metadata(&preview).expect("stat").permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&preview, perms).expect("chmod");

        // 设置环境变量后创建控制器（其他测试不读取这些变量）
        std::env::set_var(WPCTL_ENV, &script);
        std::env::set_var(PW_PLAY_ENV, &preview);
        std::env::set_var(AUDIO_RUNTIME_ENV, &dir);
        let mut ctl = AudioControl::new(None);

        let wait_for = |ctl: &mut AudioControl, pred: &dyn Fn(&AudioState) -> bool| {
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                ctl.poll();
                if pred(ctl.state()) {
                    return true;
                }
                thread::sleep(Duration::from_millis(20));
            }
            false
        };
        let play_count = |dir: &Path| -> usize {
            std::fs::read_to_string(dir.join("played"))
                .map(|s| s.len())
                .unwrap_or(0)
        };
        let wait_plays = |dir: &Path, n: usize| -> bool {
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if play_count(dir) >= n {
                    return true;
                }
                thread::sleep(Duration::from_millis(20));
            }
            false
        };

        assert!(
            wait_for(&mut ctl, &|s| s.available),
            "应识别到假 wpctl 提供的音频输出"
        );
        assert_eq!(ctl.state().percent(), 50);
        assert_eq!(play_count(&dir), 0, "初始查询不应播放试听音");

        ctl.set_volume(0.8);
        assert_eq!(ctl.state().percent(), 80, "本地应乐观更新");
        thread::sleep(Duration::from_millis(120));
        ctl.poll();
        assert_eq!(
            std::fs::read_to_string(&state).expect("读状态文件").trim(),
            "Volume: 0.80",
            "假 wpctl 应收到 80% 的 set-volume"
        );
        assert!(
            wait_plays(&dir, 1),
            "调音量成功后应通过 pw-play 播放试听音"
        );
        let args = std::fs::read_to_string(dir.join("played.args")).expect("读播放参数");
        assert!(
            args.contains("--raw") && args.contains("s16") && args.trim_end().ends_with('-'),
            "试听音应通过 stdin 原始 PCM 播放，实际参数: {args:?}"
        );
        let pcm = std::fs::read(dir.join("pcm.bin")).expect("读取假 pw-play 收到的 PCM");
        assert_eq!(pcm.len(), build_preview_pcm().len(), "试听音 PCM 应完整送达");
        assert_eq!(play_count(&dir), 1, "一次调音量只播一声");

        ctl.toggle_mute();
        assert!(ctl.muted(), "本地应乐观进入静音");
        thread::sleep(Duration::from_millis(180));
        ctl.poll();
        assert!(
            std::fs::read_to_string(&state)
                .expect("读状态文件")
                .contains("[MUTED]"),
            "假 wpctl 应收到静音命令"
        );
        assert_eq!(play_count(&dir), 1, "静音成功不应播放试听音");

        ctl.adjust(0.05);
        assert!(!ctl.muted(), "调音量应自动取消静音");
        thread::sleep(Duration::from_millis(120));
        ctl.poll();
        let content = std::fs::read_to_string(&state).expect("读状态文件");
        assert_eq!(content.trim(), "Volume: 0.85");
        assert!(!content.contains("[MUTED]"));
        assert!(
            wait_plays(&dir, 2),
            "取消静音/调音量成功后应再播放一次试听音"
        );
        assert_eq!(play_count(&dir), 2);

        // 取消静音（不静音时不重复发命令）也应在成功后播放试听音
        ctl.set_muted(true);
        thread::sleep(Duration::from_millis(120));
        ctl.poll();
        ctl.set_muted(false);
        assert!(
            wait_plays(&dir, 3),
            "取消静音成功后应播放试听音确认恢复"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
