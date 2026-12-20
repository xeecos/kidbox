//! 输入映射：键盘 + gilrs 手柄 → PS1 数字手柄按键位图（`emulator_core::pad::button`）。
//!
//! 键盘：方向键 = 十字键；Z=×（Cross） X=○（Circle） A=□（Square） S=△（Triangle）；
//!       Q=L1 E=R1 W=L2 R=R2；Enter=Start Backspace=Select；Esc 或鼠标右键=退出；
//!       F3=帧率覆盖层；F5=重启。
//! 手柄：十字键/左摇杆 = 方向；南/东/北/西 = ×/○/□/△（X/Y 交换适配 Pocket Controller 物理键位）；L1/R1/L2/R2；Start/Select；
//!       SELECT 键（或 Mode）= Select。

use eframe::egui::{self, Key};
use emulator_core::button;
use gilrs::{Axis, Button, Gilrs};

/// 一帧的输入汇总。
pub struct Polled {
    /// PS1 手柄按键位图
    pub buttons: u16,
    /// 退出应用（Esc 或鼠标右键）
    pub exit: bool,
    /// 切换帧率覆盖层（F3）
    pub toggle_stats: bool,
    /// 重新启动当前镜像（F5）
    pub restart: bool,
    /// 当前连接的手柄数量（供覆盖层显示）
    pub gamepads: usize,
}

pub struct InputHub {
    gilrs: Option<Gilrs>,
    last_buttons: u16,
}

/// `KIDBOX_PS1_INPUT_DEBUG=1` 时在日志里打印按键位图变化，便于排查手柄映射。
fn input_debug_enabled() -> bool {
    static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("KIDBOX_PS1_INPUT_DEBUG").is_some())
}

impl InputHub {
    pub fn new() -> Self {
        let gilrs = match Gilrs::new() {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("[ps1] 手柄子系统初始化失败（{e}），仅键盘可用");
                None
            }
        };
        Self {
            gilrs,
            last_buttons: 0,
        }
    }

    pub fn poll(&mut self, ctx: &egui::Context) -> Polled {
        // 驱动 gilrs 更新各手柄状态（读取事件队列即可，不必逐事件处理）
        if let Some(gilrs) = self.gilrs.as_mut() {
            while gilrs.next_event().is_some() {}
        }

        let mut buttons = 0u16;
        let mut exit = false;
        let mut toggle_stats = false;
        let mut restart = false;

        ctx.input(|i| {
            let mut press = |k: Key, mask: u16| {
                if i.key_down(k) {
                    buttons |= mask;
                }
            };
            press(Key::ArrowUp, button::UP);
            press(Key::ArrowDown, button::DOWN);
            press(Key::ArrowLeft, button::LEFT);
            press(Key::ArrowRight, button::RIGHT);
            press(Key::Z, button::CROSS);
            press(Key::X, button::CIRCLE);
            press(Key::A, button::SQUARE);
            press(Key::S, button::TRIANGLE);
            press(Key::Q, button::L1);
            press(Key::E, button::R1);
            press(Key::W, button::L2);
            press(Key::R, button::R2);
            press(Key::Space, button::CROSS);
            press(Key::Enter, button::START);
            press(Key::Backspace, button::SELECT);
            exit = i.key_pressed(Key::Escape) || i.pointer.secondary_clicked();
            toggle_stats = i.key_pressed(Key::F3);
            restart = i.key_pressed(Key::F5);
        });

        let mut gamepads = 0usize;
        if let Some(gilrs) = &self.gilrs {
            for (_id, gp) in gilrs.gamepads() {
                if !gp.is_connected() {
                    continue;
                }
                gamepads += 1;
                let b = |btn: Button, mask: u16, out: &mut u16| {
                    if gp.is_pressed(btn) {
                        *out |= mask;
                    }
                };
                let mut pad = 0u16;
                b(Button::DPadUp, button::UP, &mut pad);
                b(Button::DPadDown, button::DOWN, &mut pad);
                b(Button::DPadLeft, button::LEFT, &mut pad);
                b(Button::DPadRight, button::RIGHT, &mut pad);
                b(Button::South, button::CROSS, &mut pad);
                b(Button::East, button::CIRCLE, &mut pad);
                // 交换 X/Y（gilrs North=BTN_X、West=BTN_Y）以匹配物理左(□)/上(△)键位
                b(Button::North, button::SQUARE, &mut pad);
                b(Button::West, button::TRIANGLE, &mut pad);
                b(Button::LeftTrigger, button::L1, &mut pad);
                b(Button::RightTrigger, button::R1, &mut pad);
                b(Button::LeftTrigger2, button::L2, &mut pad);
                b(Button::RightTrigger2, button::R2, &mut pad);
                b(Button::LeftThumb, button::L3, &mut pad);
                b(Button::RightThumb, button::R3, &mut pad);
                b(Button::Start, button::START, &mut pad);
                b(Button::Select, button::SELECT, &mut pad);
                b(Button::Mode, button::SELECT, &mut pad);
                // 模拟扳机
                if gp.value(Axis::LeftZ) > 0.5 {
                    pad |= button::L2;
                }
                if gp.value(Axis::RightZ) > 0.5 {
                    pad |= button::R2;
                }
                // 左摇杆（死区 0.5，数字映射）
                let sx = gp.value(Axis::LeftStickX);
                let sy = gp.value(Axis::LeftStickY);
                if sx > 0.5 {
                    pad |= button::RIGHT;
                } else if sx < -0.5 {
                    pad |= button::LEFT;
                }
                // gilrs Linux 后端把 Y 轴统一为：上 = 正、下 = 负
                if sy > 0.5 {
                    pad |= button::UP;
                } else if sy < -0.5 {
                    pad |= button::DOWN;
                }
                // 十字键若以 ABS_HAT0X/Y 报告且未转成按钮，同样映射到方向键
                let dx = gp.value(Axis::DPadX);
                let dy = gp.value(Axis::DPadY);
                if dx > 0.5 {
                    pad |= button::RIGHT;
                } else if dx < -0.5 {
                    pad |= button::LEFT;
                }
                if dy > 0.5 {
                    pad |= button::UP;
                } else if dy < -0.5 {
                    pad |= button::DOWN;
                }
                buttons |= pad;
            }
        }

        if input_debug_enabled() && buttons != self.last_buttons {
            self.last_buttons = buttons;
            eprintln!(
                "[ps1] 输入调试: 手柄按键位图=0x{buttons:04x} 手柄数={gamepads}"
            );
        }

        Polled {
            buttons,
            exit,
            toggle_stats,
            restart,
            gamepads,
        }
    }
}
