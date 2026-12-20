//! 程序化球场音频引擎：44.1kHz 立体声实时合成 + PipeWire（`pw-play --raw`）流式播放。
//!
//! 特点：
//! - 常驻球场观众环境音（动态带通噪声，随 `crowd_excitement` 实时起伏）
//! - 多声道音效混音：踢球、大力抽射、头球、击中门柱、入网、铲球、短/双/长哨、欢呼、叹息、嘘声、菜单音效
//! - Windows 或无 `pw-play` 环境自动静音降级，绝不阻塞游戏线程。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;

const SAMPLE_RATE: f32 = 44_100.0;
const CHUNK_FRAMES: usize = 735; // 1 帧 @ 60Hz ≈ 16.67ms
const PREFILL_BYTES: usize = 4851 * 4; // 110ms 预填静音，兼顾蓝牙 A2DP quantum

#[derive(Clone, Copy, Debug)]
pub enum Sfx {
    KickSoft,
    KickHard,
    Header,
    PostHit,
    NetSwish,
    SlideTackle,
    WhistleShort,
    WhistleDouble,
    WhistleLong,
    CrowdCheer,
    CrowdOoh,
    CrowdBoo,
    MenuMove,
    MenuConfirm,
    MenuBack,
}

struct Voice {
    kind: Sfx,
    t: f32,
    dur: f32,
    phase: f32,
}

pub struct AudioOut {
    tx: Option<Sender<Sfx>>,
    alive: Arc<AtomicBool>,
    excitement: Arc<AtomicU32>, // f32 bits in [0.0, 1.0]
}

impl AudioOut {
    pub fn new() -> Self {
        let disabled = std::env::var("KIDBOX_SOCCER_AUDIO")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "none" | "false"))
            .unwrap_or(false);
        if disabled {
            return Self::disabled();
        }
        let player = std::env::var("KIDBOX_PW_PLAY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "pw-play".to_string());

        let (tx, rx) = mpsc::channel::<Sfx>();
        let alive = Arc::new(AtomicBool::new(true));
        let excitement = Arc::new(AtomicU32::new(0.15f32.to_bits()));

        let alive_t = Arc::clone(&alive);
        let exc_t = Arc::clone(&excitement);
        let spawned = thread::Builder::new()
            .name("soccer-audio".to_string())
            .spawn(move || synth_thread(&player, rx, alive_t, exc_t));
        if spawned.is_err() {
            return Self::disabled();
        }
        Self {
            tx: Some(tx),
            alive,
            excitement,
        }
    }

    fn disabled() -> Self {
        Self {
            tx: None,
            alive: Arc::new(AtomicBool::new(false)),
            excitement: Arc::new(AtomicU32::new(0.0f32.to_bits())),
        }
    }

    pub fn play(&self, sfx: Sfx) {
        if !self.alive.load(Ordering::Relaxed) {
            return;
        }
        if let Some(tx) = &self.tx {
            let _ = tx.send(sfx);
        }
    }

    pub fn set_excitement(&self, level: f32) {
        self.excitement
            .store(level.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }
}

impl Drop for AudioOut {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Relaxed);
    }
}

fn synth_thread(
    player: &str,
    rx: Receiver<Sfx>,
    alive: Arc<AtomicBool>,
    excitement: Arc<AtomicU32>,
) {
    let runtime = audio_runtime_dir();
    let mut cmd = Command::new(player);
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
        "0.95",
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
        Err(_) => {
            alive.store(false, Ordering::Relaxed);
            return;
        }
    };
    let Some(mut stdin) = child.stdin.take() else {
        alive.store(false, Ordering::Relaxed);
        return;
    };

    // 启动预填静音避免蓝牙 A2DP 起播欠载
    let prefill = vec![0u8; PREFILL_BYTES];
    if stdin.write_all(&prefill).is_err() {
        alive.store(false, Ordering::Relaxed);
        let _ = child.wait();
        return;
    }

    let mut voices: Vec<Voice> = Vec::with_capacity(24);
    let mut buf = vec![0u8; CHUNK_FRAMES * 4];
    let mut rng_state: u32 = 0x1357_9BDF;
    let mut crowd_lp_l = 0.0f32;
    let mut crowd_lp_r = 0.0f32;
    let mut crowd_bp_l = 0.0f32;
    let mut crowd_bp_r = 0.0f32;
    let mut cur_exc = 0.12f32;
    let dt = 1.0 / SAMPLE_RATE;

    let mut next_noise = || -> f32 {
        let mut x = rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        rng_state = x;
        ((x & 0xFFFF) as f32 / 32767.5) - 1.0
    };

    while alive.load(Ordering::Relaxed) {
        while let Ok(sfx) = rx.try_recv() {
            let dur = match sfx {
                Sfx::KickSoft => 0.11,
                Sfx::KickHard => 0.18,
                Sfx::Header => 0.12,
                Sfx::PostHit => 0.55,
                Sfx::NetSwish => 0.42,
                Sfx::SlideTackle => 0.30,
                Sfx::WhistleShort => 0.32,
                Sfx::WhistleDouble => 0.65,
                Sfx::WhistleLong => 0.95,
                Sfx::CrowdCheer => 2.8,
                Sfx::CrowdOoh => 1.35,
                Sfx::CrowdBoo => 1.5,
                Sfx::MenuMove => 0.06,
                Sfx::MenuConfirm => 0.16,
                Sfx::MenuBack => 0.11,
            };
            if voices.len() < 24 {
                voices.push(Voice {
                    kind: sfx,
                    t: 0.0,
                    dur,
                    phase: 0.0,
                });
            }
        }

        let target_exc = f32::from_bits(excitement.load(Ordering::Relaxed)).clamp(0.0, 1.0);
        for i in 0..CHUNK_FRAMES {
            cur_exc += (target_exc - cur_exc) * 0.00025;
            // 球场底噪（带通双声道，营造开阔体育场声场）
            let nl = next_noise();
            let nr = next_noise();
            crowd_lp_l += (nl - crowd_lp_l) * 0.075;
            crowd_lp_r += (nr - crowd_lp_r) * 0.075;
            crowd_bp_l += (crowd_lp_l - crowd_bp_l) * 0.012;
            crowd_bp_r += (crowd_lp_r - crowd_bp_r) * 0.012;
            let bed_gain = 0.025 + cur_exc * 0.11;
            let mut l = (crowd_lp_l - crowd_bp_l) * bed_gain;
            let mut r = (crowd_lp_r - crowd_bp_r) * bed_gain;

            let n_fx = next_noise();
            let mut v_idx = 0;
            while v_idx < voices.len() {
                let v = &mut voices[v_idx];
                let p = (v.t / v.dur).clamp(0.0, 1.0);
                let env = (1.0 - p) * (1.0 - p);
                let (sl, sr) = match v.kind {
                    Sfx::KickSoft => {
                        let f = 140.0 * (1.0 - p * 0.65);
                        v.phase += f * dt * std::f32::consts::TAU;
                        let s = (v.phase.sin() * 0.55 + n_fx * 0.28) * (-v.t * 36.0).exp() * 0.55;
                        (s, s)
                    }
                    Sfx::KickHard => {
                        let f = 185.0 * (1.0 - p * 0.72);
                        v.phase += f * dt * std::f32::consts::TAU;
                        let thump = v.phase.sin() * (-v.t * 24.0).exp();
                        let snap = n_fx * (-v.t * 58.0).exp() * 0.6;
                        let s = (thump * 0.85 + snap) * 0.72;
                        (s, s)
                    }
                    Sfx::Header => {
                        let f = 115.0 * (1.0 - p * 0.5);
                        v.phase += f * dt * std::f32::consts::TAU;
                        let s = (v.phase.sin() * 0.7 + n_fx * 0.2) * (-v.t * 34.0).exp() * 0.45;
                        (s, s)
                    }
                    Sfx::PostHit => {
                        // 金属门柱空心回响（双频谐振）
                        v.phase += 420.0 * dt * std::f32::consts::TAU;
                        let ring = (v.phase.sin() * 0.65 + (v.phase * 2.38).sin() * 0.35)
                            * (-v.t * 6.5).exp();
                        let hit = n_fx * (-v.t * 65.0).exp() * 0.45;
                        let s = (ring * 0.62 + hit) * 0.7;
                        (s, s * 0.92)
                    }
                    Sfx::NetSwish => {
                        let a = (p * std::f32::consts::PI).sin();
                        let s = n_fx * a * (-v.t * 4.0).exp() * 0.28;
                        (s * 0.9, s * 1.1)
                    }
                    Sfx::SlideTackle => {
                        let a = (p * std::f32::consts::PI).sin();
                        let s = n_fx * a * 0.30;
                        (s * 1.05, s * 0.95)
                    }
                    Sfx::WhistleShort => {
                        let f = 2780.0 + (v.t * 38.0).sin() * 140.0;
                        v.phase += f * dt * std::f32::consts::TAU;
                        let gate = ((v.t * 50.0).min(1.0)) * (((v.dur - v.t) * 40.0).clamp(0.0, 1.0));
                        let s = (v.phase.sin() * 0.75 + n_fx * 0.08) * gate * 0.26;
                        (s, s)
                    }
                    Sfx::WhistleDouble => {
                        let active = v.t < 0.24 || (v.t > 0.33 && v.t < 0.62);
                        let f = 2820.0 + (v.t * 42.0).sin() * 160.0;
                        v.phase += f * dt * std::f32::consts::TAU;
                        let s = if active {
                            (v.phase.sin() * 0.78 + n_fx * 0.08) * 0.26
                        } else {
                            0.0
                        };
                        (s, s)
                    }
                    Sfx::WhistleLong => {
                        let f = 2720.0 + (v.t * 34.0).sin() * 150.0;
                        v.phase += f * dt * std::f32::consts::TAU;
                        let gate = ((v.t * 45.0).min(1.0)) * (((v.dur - v.t) * 14.0).clamp(0.0, 1.0));
                        let s = (v.phase.sin() * 0.78 + n_fx * 0.08) * gate * 0.28;
                        (s, s)
                    }
                    Sfx::CrowdCheer => {
                        let rise = (v.t / 0.28).min(1.0);
                        let fade = (1.0 - p).powf(0.85);
                        let swell = 0.75 + 0.25 * (v.t * 3.1).sin();
                        let s = (crowd_lp_l * 0.6 + n_fx * 0.4) * rise * fade * swell * 0.55;
                        let s2 = (crowd_lp_r * 0.6 + next_noise() * 0.4) * rise * fade * swell * 0.55;
                        (s, s2)
                    }
                    Sfx::CrowdOoh => {
                        let a = (p * std::f32::consts::PI).sin();
                        let f = 260.0 - p * 90.0;
                        v.phase += f * dt * std::f32::consts::TAU;
                        let s = (v.phase.sin() * 0.2 + crowd_lp_l * 0.8) * a * 0.36;
                        (s, s * 0.94)
                    }
                    Sfx::CrowdBoo => {
                        let a = (p * std::f32::consts::PI).sin();
                        let f = 185.0 + (v.t * 2.5).sin() * 15.0;
                        v.phase += f * dt * std::f32::consts::TAU;
                        let s = (v.phase.sin() * 0.28 + crowd_lp_l * 0.7) * a * 0.32;
                        (s, s)
                    }
                    Sfx::MenuMove => {
                        v.phase += 660.0 * dt * std::f32::consts::TAU;
                        let s = v.phase.sin() * env * 0.14;
                        (s, s)
                    }
                    Sfx::MenuConfirm => {
                        let f = if p < 0.45 { 587.3 } else { 880.0 };
                        v.phase += f * dt * std::f32::consts::TAU;
                        let s = v.phase.sin() * (1.0 - p) * 0.20;
                        (s, s)
                    }
                    Sfx::MenuBack => {
                        v.phase += (440.0 - p * 140.0) * dt * std::f32::consts::TAU;
                        let s = v.phase.sin() * env * 0.16;
                        (s, s)
                    }
                };
                l += sl;
                r += sr;
                v.t += dt;
                if v.t >= v.dur {
                    voices.swap_remove(v_idx);
                } else {
                    v_idx += 1;
                }
            }

            let li = (l.clamp(-0.98, 0.98) * 32767.0) as i16;
            let ri = (r.clamp(-0.98, 0.98) * 32767.0) as i16;
            let o = i * 4;
            buf[o..o + 2].copy_from_slice(&li.to_le_bytes());
            buf[o + 2..o + 4].copy_from_slice(&ri.to_le_bytes());
        }

        if stdin.write_all(&buf).is_err() {
            alive.store(false, Ordering::Relaxed);
            break;
        }
    }

    drop(stdin);
    let _ = child.wait();
}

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
