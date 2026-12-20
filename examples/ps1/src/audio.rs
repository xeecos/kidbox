//! 音频输出：把 SPU 的 44.1kHz 立体声样本通过 PipeWire 流式播放。
//!
//! 常驻一个 `pw-play --raw ... -` 子进程从 stdin 读 s16le PCM；专用写线程消费
//! 同步通道里的样本块并阻塞写入。模拟线程只做 `try_send`，音频设备慢/断开时
//! 丢弃新块而不是卡住游戏。可用 `KIDBOX_PS1_AUDIO=off` 关闭，`KIDBOX_PW_PLAY`
//! 覆盖播放器路径（测试用假脚本）。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;

/// 音频通道缓冲块数（每块约 1 帧 ≈ 16.87ms，8 块 ≈ 135ms 上限，避免堆积延迟）。
const QUEUE_CHUNKS: usize = 8;
/// 启动时预填约 110ms 静音（4851 立体声采样 = 19404 字节），
/// 覆盖蓝牙 A2DP 节点 2.5 倍 quantum（42.7ms × 2.5），避免 pw-play 回调阻塞欠载。
const PREFILL_BYTES: usize = 4851 * 4;
/// 紧急低水位阈值（~45ms，略高于蓝牙 42.7ms quantum）与应急垫音时长（~25ms）。
#[cfg(target_os = "linux")]
const LOW_WATER_BYTES: usize = 1985 * 4;
#[cfg(target_os = "linux")]
const EMERGENCY_PAD_BYTES: usize = 1102 * 4;
const BYTES_PER_SEC: f64 = 44_100.0 * 4.0;

#[cfg(target_os = "linux")]
fn pipe_unread_bytes(fd: std::os::unix::io::RawFd) -> Option<usize> {
    const FIONREAD: std::os::raw::c_ulong = 0x541B;
    extern "C" {
        fn ioctl(fd: std::os::raw::c_int, request: std::os::raw::c_ulong, ...) -> std::os::raw::c_int;
    }
    let mut n: std::os::raw::c_int = 0;
    let rc = unsafe { ioctl(fd, FIONREAD, &mut n as *mut std::os::raw::c_int) };
    if rc == 0 && n >= 0 {
        Some(n as usize)
    } else {
        None
    }
}

#[cfg(not(target_os = "linux"))]
fn pipe_unread_bytes(_fd: i32) -> Option<usize> {
    None
}

pub struct AudioOut {
    tx: Option<SyncSender<Vec<u8>>>,
    pool: Arc<Mutex<Vec<Vec<u8>>>>,
    alive: Arc<AtomicBool>,
    pipe_active: Arc<AtomicBool>,
    pipe_bytes: Arc<AtomicUsize>,
    queued_bytes: Arc<AtomicUsize>,
    last_sample: Mutex<(i16, i16)>,
}

impl AudioOut {
    pub fn new() -> Self {
        if std::env::var("KIDBOX_PS1_AUDIO")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "none" | "false"))
            .unwrap_or(false)
        {
            eprintln!("[ps1] 音频输出已通过 KIDBOX_PS1_AUDIO 关闭");
            return Self::disabled();
        }
        let player = std::env::var("KIDBOX_PS1_PW_PLAY")
            .or_else(|_| std::env::var("KIDBOX_PW_PLAY"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "pw-play".to_string());

        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(QUEUE_CHUNKS);
        let pool: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::with_capacity(QUEUE_CHUNKS)));
        let pool_thread = Arc::clone(&pool);
        let alive = Arc::new(AtomicBool::new(true));
        let alive_thread = alive.clone();
        let pipe_active = Arc::new(AtomicBool::new(false));
        let pipe_active_thread = pipe_active.clone();
        let pipe_bytes = Arc::new(AtomicUsize::new(0));
        let pipe_bytes_thread = pipe_bytes.clone();
        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let queued_bytes_thread = queued_bytes.clone();
        let player_for_thread = player.clone();
        let spawned = thread::Builder::new()
            .name("ps1-audio".to_string())
            .spawn(move || {
                #[cfg(target_os = "linux")]
                use std::os::unix::io::AsRawFd;

                let runtime = audio_runtime_dir();
                let mut cmd = Command::new(&player_for_thread);
                cmd.args([
                    "--raw",
                    "--format",
                    "s16",
                    "--rate",
                    "44100",
                    "--channels",
                    "2",
                    "--latency",
                    "120ms",
                    "--volume",
                    "1.0",
                    "-",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
                if let Some(dir) = &runtime {
                    cmd.env("XDG_RUNTIME_DIR", dir);
                }
                let mut child = match cmd.spawn() {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("[ps1] 启动音频输出失败（{player_for_thread}）：{e}");
                        alive_thread.store(false, Ordering::Relaxed);
                        return;
                    }
                };
                let Some(mut stdin) = child.stdin.take() else {
                    alive_thread.store(false, Ordering::Relaxed);
                    return;
                };
                // 首帧到达（或静默超过 200ms 后恢复）时预填 110ms 静音，
                // 让蓝牙 A2DP 节点（42.7ms quantum）起播即有充足缓冲，避免 pw-play 回调阻塞。
                let prefill = vec![0u8; PREFILL_BYTES];
                #[cfg(target_os = "linux")]
                let emergency_pad = vec![0u8; EMERGENCY_PAD_BYTES];
                let mut last_write: Option<std::time::Instant> = None;
                while let Ok(mut bytes) = rx.recv() {
                    let chunk_len = bytes.len();
                    if !alive_thread.load(Ordering::Relaxed) {
                        queued_bytes_thread.fetch_sub(chunk_len, Ordering::Relaxed);
                        break;
                    }
                    let need_prefill = last_write
                        .map(|t| t.elapsed() >= std::time::Duration::from_millis(200))
                        .unwrap_or(true);
                    if need_prefill {
                        if let Err(e) = stdin.write_all(&prefill) {
                            eprintln!("[ps1] 音频预填写入失败（{e}），后续静音");
                            queued_bytes_thread.fetch_sub(chunk_len, Ordering::Relaxed);
                            alive_thread.store(false, Ordering::Relaxed);
                            break;
                        }
                    } else {
                        // 极少数读盘/重场景卡顿导致管道跌破 45ms 时补 25ms 垫音，
                        // 保住 pw-play 零欠载，且绝不加速视频帧率。
                        #[cfg(target_os = "linux")]
                        if let Some(unread) = pipe_unread_bytes(stdin.as_raw_fd()) {
                            if unread < LOW_WATER_BYTES {
                                let _ = stdin.write_all(&emergency_pad);
                            }
                        }
                    }
                    if let Err(e) = stdin.write_all(&bytes) {
                        eprintln!("[ps1] 音频写入失败（{e}），后续静音");
                        queued_bytes_thread.fetch_sub(chunk_len, Ordering::Relaxed);
                        alive_thread.store(false, Ordering::Relaxed);
                        break;
                    }
                    queued_bytes_thread.fetch_sub(chunk_len, Ordering::Relaxed);
                    #[cfg(target_os = "linux")]
                    if let Some(unread) = pipe_unread_bytes(stdin.as_raw_fd()) {
                        pipe_bytes_thread.store(unread, Ordering::Relaxed);
                        pipe_active_thread.store(true, Ordering::Relaxed);
                    }
                    last_write = Some(std::time::Instant::now());
                    bytes.clear();
                    if let Ok(mut p) = pool_thread.lock() {
                        if p.len() < QUEUE_CHUNKS {
                            p.push(bytes);
                        }
                    }
                }
                pipe_active_thread.store(false, Ordering::Relaxed);
                drop(stdin);
                let _ = child.wait();
            });
        if let Err(e) = spawned {
            eprintln!("[ps1] 启动音频线程失败：{e}");
            return Self::disabled();
        }
        eprintln!(
            "[ps1] 音频输出: {player}（PipeWire / {}，latency=120ms）",
            audio_runtime_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "继承环境".to_string())
        );
        Self {
            tx: Some(tx),
            pool,
            alive,
            pipe_active,
            pipe_bytes,
            queued_bytes,
            last_sample: Mutex::new((0, 0)),
        }
    }

    fn disabled() -> Self {
        Self {
            tx: None,
            pool: Arc::new(Mutex::new(Vec::new())),
            alive: Arc::new(AtomicBool::new(false)),
            pipe_active: Arc::new(AtomicBool::new(false)),
            pipe_bytes: Arc::new(AtomicUsize::new(0)),
            queued_bytes: Arc::new(AtomicUsize::new(0)),
            last_sample: Mutex::new((0, 0)),
        }
    }

    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    /// 返回当前待播放音频缓冲时长（毫秒：内核管道未读字节 + 写线程队列字节），
    /// 供动态音频重采样率控制（DRC）锁定蓝牙/音频硬件时钟，避免视频变速与 pw-play 欠载。
    pub fn buffered_ms(&self) -> Option<f64> {
        if !self.alive() || !self.pipe_active.load(Ordering::Relaxed) {
            return None;
        }
        let bytes = self.pipe_bytes.load(Ordering::Relaxed)
            + self.queued_bytes.load(Ordering::Relaxed);
        Some(bytes as f64 / BYTES_PER_SEC * 1000.0)
    }

    /// 追加一帧立体声样本，并连续线性重采样到 `out_frames` 个 44.1kHz 输出采样。
    /// 当 `out_frames == samples.len()` 时直接原样拷贝；音频线程阻塞不影响这里。
    pub fn push_resampled(&self, samples: &[(i16, i16)], out_frames: usize) {
        if samples.is_empty() || out_frames == 0 || !self.alive() {
            return;
        }
        let Some(tx) = &self.tx else { return };
        let mut bytes = self
            .pool
            .lock()
            .ok()
            .and_then(|mut p| p.pop())
            .unwrap_or_else(|| Vec::with_capacity(out_frames * 4));
        bytes.clear();
        bytes.reserve(out_frames * 4);
        let n_in = samples.len();
        let prev = self
            .last_sample
            .lock()
            .map(|mut last| {
                let p = *last;
                *last = samples[n_in - 1];
                p
            })
            .unwrap_or((0, 0));
        if out_frames == n_in {
            for &(l, r) in samples {
                bytes.extend_from_slice(&l.to_le_bytes());
                bytes.extend_from_slice(&r.to_le_bytes());
            }
        } else {
            let step = n_in as f64 / out_frames as f64;
            let sample_at = |idx: usize| -> (i16, i16) {
                if idx == 0 {
                    prev
                } else {
                    samples[(idx - 1).min(n_in - 1)]
                }
            };
            for i in 0..out_frames {
                let pos = (i as f64 + 1.0) * step;
                let k = (pos.floor() as usize).min(n_in);
                let frac = pos - k as f64;
                let (l0, r0) = sample_at(k);
                let (l1, r1) = sample_at((k + 1).min(n_in));
                let l = (l0 as f64 + (l1 as f64 - l0 as f64) * frac)
                    .round()
                    .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
                let r = (r0 as f64 + (r1 as f64 - r0 as f64) * frac)
                    .round()
                    .clamp(i16::MIN as f64, i16::MAX as f64) as i16;
                bytes.extend_from_slice(&l.to_le_bytes());
                bytes.extend_from_slice(&r.to_le_bytes());
            }
        }
        let len = bytes.len();
        self.queued_bytes.fetch_add(len, Ordering::Relaxed);
        if tx.try_send(bytes).is_err() {
            self.queued_bytes.fetch_sub(len, Ordering::Relaxed);
        }
    }
}

/// 查找 PipeWire 用户会话运行时目录（kidbox-host 服务环境是 /run/kidbox）。
fn audio_runtime_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("KIDBOX_AUDIO_RUNTIME_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return Some(p);
        }
    }
    let has_socket = |p: &Path| p.join("pipewire-0").exists() || p.join("pulse/native").exists();
    let xdg = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    if let Some(p) = &xdg {
        if has_socket(p) {
            return Some(p.clone());
        }
    }
    let base = Path::new("/run/user");
    if let Ok(rd) = std::fs::read_dir(base) {
        let mut dirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| has_socket(p))
            .collect();
        let own = base.join(format!("{}", current_uid()));
        if dirs.iter().any(|p| p == &own) {
            return Some(own);
        }
        dirs.sort();
        if let Some(p) = dirs.into_iter().next() {
            return Some(p);
        }
    }
    xdg
}

fn current_uid() -> u32 {
    #[cfg(unix)]
    {
        unsafe { libc::geteuid() }
    }
    #[cfg(not(unix))]
    {
        1000
    }
}
