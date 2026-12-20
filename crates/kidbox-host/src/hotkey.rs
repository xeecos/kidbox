//! 硬件级强制退出热键监听。
//!
//! Linux：后台线程扫描 `/dev/input/event*`（evdev），监听：
//!   - 手柄/键盘：`BTN_SELECT + BTN_START`（Select + Start）
//!   - 键盘：`KEY_LEFTMETA + KEY_ESC`（Super/LeftMeta + Esc）
//! 组合键持续按住 **1.5 秒** 后立即触发 `supervisor.trigger_stop_current()` 强杀当前应用。
//!
//! 权限不足（普通用户不在 `input` 组）或没有输入设备时：打印一次清晰警告并优雅降级，
//! 绝不 panic，也不影响主机其他功能。
//!
//! 非 Linux 平台（macOS / Windows 桌面调试）：提供空实现桩，保证跨平台编译通过。

use crate::supervisor::Supervisor;
use std::sync::Arc;

/// 组合键需要持续按住的时长。
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub const COMBO_HOLD: std::time::Duration = std::time::Duration::from_millis(1500);

/// 启动后台热键监听线程（非阻塞，失败也不影响主流程）。
pub fn spawn_hotkey_listener(supervisor: Arc<Supervisor>) {
    #[cfg(target_os = "linux")]
    {
        linux_impl::spawn(supervisor);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = supervisor;
        eprintln!("[hotkey] 当前平台不是 Linux，evdev 硬件热键不可用，已降级跳过（桌面调试正常）");
    }
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use evdev::{Device, EventType, KeyCode};
    use std::collections::HashSet;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    use std::thread;
    use std::time::{Duration, Instant};

    fn key_esc() -> u16 {
        KeyCode::KEY_ESC.code()
    }
    fn key_left_meta() -> u16 {
        KeyCode::KEY_LEFTMETA.code()
    }
    fn btn_select() -> u16 {
        KeyCode::BTN_SELECT.code()
    }
    fn btn_start() -> u16 {
        KeyCode::BTN_START.code()
    }

    fn is_combo_key(code: u16) -> bool {
        code == key_esc()
            || code == key_left_meta()
            || code == btn_select()
            || code == btn_start()
    }

    struct ComboState {
        /// 当前所有设备上处于按下状态的组合键键码
        pressed: Mutex<HashSet<u16>>,
        /// 当前是否满足组合键
        active: AtomicBool,
        /// 本次组合键开始按下的时间
        armed_at: Mutex<Option<Instant>>,
        /// 本次长按是否已经触发过（避免重复触发）
        fired: AtomicBool,
    }

    impl ComboState {
        fn new() -> Self {
            Self {
                pressed: Mutex::new(HashSet::new()),
                active: AtomicBool::new(false),
                armed_at: Mutex::new(None),
                fired: AtomicBool::new(false),
            }
        }

        /// 根据当前按下集合判断组合键状态；刚按下时启动 1.5s 定时检查线程。
        fn evaluate(self: &Arc<Self>, supervisor: &Arc<Supervisor>) {
            let is_active = {
                let p = self.pressed.lock().unwrap_or_else(|e| e.into_inner());
                let pad = p.contains(&btn_select()) && p.contains(&btn_start());
                let kb = p.contains(&key_left_meta()) && p.contains(&key_esc());
                pad || kb
            };
            self.active.store(is_active, Ordering::SeqCst);
            if !is_active {
                *self.armed_at.lock().unwrap_or_else(|e| e.into_inner()) = None;
                self.fired.store(false, Ordering::SeqCst);
                return;
            }
            let need_arm = {
                let mut armed = self.armed_at.lock().unwrap_or_else(|e| e.into_inner());
                if armed.is_none() {
                    *armed = Some(Instant::now());
                    true
                } else {
                    false
                }
            };
            if need_arm {
                self.fired.store(false, Ordering::SeqCst);
                let state = Arc::clone(self);
                let sup = Arc::clone(supervisor);
                let _ = thread::Builder::new()
                    .name("kidbox-hotkey-hold".into())
                    .spawn(move || {
                        thread::sleep(COMBO_HOLD);
                        state.check_hold(&sup);
                    });
            }
        }

        /// 1.5 秒后由定时线程调用：确认仍然按住且尚未触发，才执行强杀。
        fn check_hold(&self, supervisor: &Arc<Supervisor>) {
            if !self.active.load(Ordering::SeqCst) {
                return;
            }
            let armed = *self.armed_at.lock().unwrap_or_else(|e| e.into_inner());
            let Some(started) = armed else { return };
            if started.elapsed() < COMBO_HOLD {
                return; // 曾经松开后又重新按下，等新的定时线程
            }
            if self.fired.swap(true, Ordering::SeqCst) {
                return; // 本次长按已触发
            }
            eprintln!("[hotkey] 检测到强制退出组合键（Select+Start / Super+Esc 长按 1.5s）");
            supervisor.push_system_log(
                "硬件热键：检测到 Select+Start / Super+Esc 长按 1.5 秒，强制退出当前应用",
            );
            supervisor.trigger_stop_current();
        }
    }

    pub fn spawn(supervisor: Arc<Supervisor>) {
        let res = thread::Builder::new()
            .name("kidbox-hotkey".into())
            .spawn(move || monitor_loop(supervisor));
        if let Err(e) = res {
            eprintln!("[hotkey] 启动热键监听线程失败，已降级: {e}");
        }
    }

    fn monitor_loop(supervisor: Arc<Supervisor>) {
        let state = Arc::new(ComboState::new());
        // 已打开的设备路径 -> 读线程是否仍在运行
        let active: Arc<Mutex<HashSet<PathBuf>>> = Arc::new(Mutex::new(HashSet::new()));
        let mut warned = false;

        loop {
            // 扫描当前可访问的 /dev/input/event*（evdev::enumerate 会自动跳过打开失败的设备）
            let devices: Vec<(PathBuf, Device)> = evdev::enumerate().collect();

            for (path, device) in devices {
                let is_new = {
                    let mut set = active.lock().unwrap_or_else(|e| e.into_inner());
                    if set.contains(&path) {
                        false
                    } else {
                        set.insert(path.clone());
                        true
                    }
                };
                if !is_new {
                    drop(device);
                    continue;
                }
                let st = Arc::clone(&state);
                let sup = Arc::clone(&supervisor);
                let set = Arc::clone(&active);
                let path_for_thread = path.clone();
                let spawned = thread::Builder::new()
                    .name(format!("hotkey-{}", path.display()))
                    .spawn(move || {
                        device_loop(device, st, sup);
                        set.lock().unwrap_or_else(|e| e.into_inner()).remove(&path_for_thread);
                    });
                if spawned.is_err() {
                    active.lock().unwrap_or_else(|e| e.into_inner()).remove(&path);
                }
            }

            let count = active.lock().unwrap_or_else(|e| e.into_inner()).len();
            if count == 0 && !warned {
                warned = true;
                eprintln!(
                    "[hotkey] 警告：未发现可访问的 /dev/input/event*（当前用户无权限或没有输入设备）。\
                     硬件强制退出热键已禁用并优雅降级；可将用户加入 input 组（sudo usermod -aG input $USER）\
                     或以 root 运行以启用。"
                );
            } else if count > 0 && warned {
                // 之后恢复了设备，不再重复警告
            }

            // 每 2 秒重新扫描一次，支持设备热插拔
            thread::sleep(Duration::from_secs(2));
        }
    }

    fn device_loop(mut device: Device, state: Arc<ComboState>, supervisor: Arc<Supervisor>) {
        loop {
            match device.fetch_events() {
                Ok(events) => {
                    let mut touched = false;
                    for ev in events {
                        if ev.event_type() != EventType::KEY {
                            continue;
                        }
                        let code = ev.code();
                        if !is_combo_key(code) {
                            continue;
                        }
                        match ev.value() {
                            1 => {
                                state
                                    .pressed
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .insert(code);
                                touched = true;
                            }
                            0 => {
                                state
                                    .pressed
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .remove(&code);
                                touched = true;
                            }
                            _ => {} // 自动重复（2）忽略
                        }
                    }
                    if touched {
                        state.evaluate(&supervisor);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    // 设备被拔出/读取结束：退出本线程，由 monitor_loop 重新扫描
                    eprintln!("[hotkey] 输入设备读取结束（可能已拔出）: {e}");
                    break;
                }
            }
        }
    }
}
