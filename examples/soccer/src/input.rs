//! 输入子系统：键盘 + gilrs 手柄（与 KidBox Pocket Controller 物理键位完全对齐）。
//!
//! 键盘：
//! - 方向键：移动 / 菜单导航
//! - Z / 空格 = ×（短传 / 逼抢 / 确认）
//! - X        = ○（长传 / 传中 / 铲球 / 返回）
//! - A        = □（射门 / 头球 / 协防）
//! - S        = △（直塞 / 门将出击）
//! - Q / E    = L1（换人 / 组合键）/ R1（冲刺）
//! - W / R    = L2（攻守心态）/ R2（精密控球 / 弧线）
//! - Enter    = Start（暂停 / 跳过）
//! - Backspace / V = Select（切换视角）
//! - 1/2/3/4  = 局部微操指令（前插/回撤/逼抢/要球；亦支持 L2+△×□○ 或 右摇杆 轻拨）
//! - 5/6/7/8  = 循环调整战术滑块（防线高度/压迫强度/进攻宽度/传球冒险）
//! - Esc / 鼠标右键 = 退出
//! - F3       = 切换帧率 OSD
//! - F9       = 开始/停止本地录像（MJPEG AVI，默认存 $HOME/kidbox_data/soccer/records/）

use crate::math::Vec2;
use eframe::egui::{self, Key};
use football_core::command::MicroCommandKind;
use gilrs::{Axis, Button, Gilrs};

pub use football_core::input::{BtnState, FrameInput};

#[derive(Default)]
struct BtnTracker {
    held: bool,
    hold_secs: f32,
    last_press_time: f32,
}

impl BtnTracker {
    fn update(&mut self, down: bool, dt: f32, now: f32) -> BtnState {
        let pressed = down && !self.held;
        let released = !down && self.held;
        let released_hold = if released { self.hold_secs } else { 0.0 };
        let double_tap = pressed && (now - self.last_press_time) < 0.28 && now > 0.05;
        if pressed {
            self.last_press_time = now;
            self.hold_secs = 0.0;
        } else if down {
            self.hold_secs += dt;
        } else {
            self.hold_secs = 0.0;
        }
        self.held = down;
        BtnState {
            held: down,
            pressed,
            released,
            hold_secs: self.hold_secs,
            released_hold,
            double_tap,
        }
    }
}

pub struct InputHub {
    gilrs: Option<Gilrs>,
    time: f32,
    pass: BtnTracker,
    long_pass: BtnTracker,
    shoot: BtnTracker,
    through: BtnTracker,
    switch: BtnTracker,
    sprint: BtnTracker,
    tactics: BtnTracker,
    finesse: BtnTracker,
    start: BtnTracker,
    select: BtnTracker,
    last_menu_x: i8,
    last_menu_y: i8,
    menu_repeat_x: f32,
    menu_repeat_y: f32,
    l2_combo_used: bool,
    rstick_latched: bool,
}

impl InputHub {
    pub fn new() -> Self {
        let gilrs = match Gilrs::new() {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("[soccer] 手柄初始化失败（{e}），仅使用键盘");
                None
            }
        };
        Self {
            gilrs,
            time: 0.0,
            pass: BtnTracker::default(),
            long_pass: BtnTracker::default(),
            shoot: BtnTracker::default(),
            through: BtnTracker::default(),
            switch: BtnTracker::default(),
            sprint: BtnTracker::default(),
            tactics: BtnTracker::default(),
            finesse: BtnTracker::default(),
            start: BtnTracker::default(),
            select: BtnTracker::default(),
            last_menu_x: 0,
            last_menu_y: 0,
            menu_repeat_x: 0.0,
            menu_repeat_y: 0.0,
            l2_combo_used: false,
            rstick_latched: false,
        }
    }

    pub fn poll(&mut self, ctx: &egui::Context, dt: f32) -> FrameInput {
        self.time += dt;
        if let Some(gilrs) = self.gilrs.as_mut() {
            while gilrs.next_event().is_some() {}
        }

        let mut mx = 0.0f32;
        let mut my = 0.0f32;
        let mut b_pass = false;
        let mut b_long = false;
        let mut b_shoot = false;
        let mut b_through = false;
        let mut b_switch = false;
        let mut b_sprint = false;
        let mut b_tactics = false;
        let mut b_finesse = false;
        let mut b_start = false;
        let mut b_select = false;
        let mut exit = false;
        let mut toggle_stats = false;
        let mut toggle_record = false;
        let mut micro_cmd: Option<MicroCommandKind> = None;
        let mut slider_delta = [0i8; 4];

        ctx.input(|i| {
            if i.key_down(Key::ArrowLeft) {
                mx -= 1.0;
            }
            if i.key_down(Key::ArrowRight) {
                mx += 1.0;
            }
            if i.key_down(Key::ArrowUp) {
                my -= 1.0;
            }
            if i.key_down(Key::ArrowDown) {
                my += 1.0;
            }
            b_pass |= i.key_down(Key::Z) || i.key_down(Key::Space);
            b_long |= i.key_down(Key::X);
            b_shoot |= i.key_down(Key::A);
            b_through |= i.key_down(Key::S);
            b_switch |= i.key_down(Key::Q);
            b_sprint |= i.key_down(Key::E) || i.modifiers.shift;
            b_tactics |= i.key_down(Key::W);
            b_finesse |= i.key_down(Key::R);
            b_start |= i.key_down(Key::Enter);
            b_select |= i.key_down(Key::Backspace) || i.key_down(Key::V);
            exit = i.key_pressed(Key::Escape) || i.pointer.secondary_clicked();
            toggle_stats = i.key_pressed(Key::F3);
            toggle_record = i.key_pressed(Key::F9);
            // M4.2: 键盘直达局部微操指令（1/2/3/4）与全局战术滑块循环（5/6/7/8）
            if i.key_pressed(Key::Num1) {
                micro_cmd = Some(MicroCommandKind::RunInBehind);
            } else if i.key_pressed(Key::Num2) {
                micro_cmd = Some(MicroCommandKind::DropSupport);
            } else if i.key_pressed(Key::Num3) {
                micro_cmd = Some(MicroCommandKind::PressTarget);
            } else if i.key_pressed(Key::Num4) {
                micro_cmd = Some(MicroCommandKind::CallForPass);
            }
            if i.key_pressed(Key::Num5) {
                slider_delta[0] = 1;
            }
            if i.key_pressed(Key::Num6) {
                slider_delta[1] = 1;
            }
            if i.key_pressed(Key::Num7) {
                slider_delta[2] = 1;
            }
            if i.key_pressed(Key::Num8) {
                slider_delta[3] = 1;
            }
        });

        let mut gamepads = 0usize;
        if let Some(gilrs) = &self.gilrs {
            for (_id, gp) in gilrs.gamepads() {
                if !gp.is_connected() {
                    continue;
                }
                gamepads += 1;
                b_pass |= gp.is_pressed(Button::South);
                b_long |= gp.is_pressed(Button::East);
                // Pocket Controller X/Y 交换适配：North=□, West=△
                b_shoot |= gp.is_pressed(Button::North);
                b_through |= gp.is_pressed(Button::West);
                b_switch |= gp.is_pressed(Button::LeftTrigger);
                b_sprint |= gp.is_pressed(Button::RightTrigger);
                b_tactics |= gp.is_pressed(Button::LeftTrigger2) || gp.value(Axis::LeftZ) > 0.45;
                b_finesse |= gp.is_pressed(Button::RightTrigger2) || gp.value(Axis::RightZ) > 0.45;
                b_start |= gp.is_pressed(Button::Start);
                b_select |= gp.is_pressed(Button::Select) || gp.is_pressed(Button::Mode);

                // D-Pad
                if gp.is_pressed(Button::DPadLeft) || gp.value(Axis::DPadX) < -0.45 {
                    mx -= 1.0;
                }
                if gp.is_pressed(Button::DPadRight) || gp.value(Axis::DPadX) > 0.45 {
                    mx += 1.0;
                }
                if gp.is_pressed(Button::DPadUp) || gp.value(Axis::DPadY) > 0.45 {
                    my -= 1.0;
                }
                if gp.is_pressed(Button::DPadDown) || gp.value(Axis::DPadY) < -0.45 {
                    my += 1.0;
                }
                // 左摇杆模拟量（死区 0.22，gilrs Linux Y 向上为正）
                let sx = gp.value(Axis::LeftStickX);
                let sy = gp.value(Axis::LeftStickY);
                let stick_len = (sx * sx + sy * sy).sqrt();
                if stick_len > 0.22 {
                    let k = ((stick_len - 0.22) / 0.78).clamp(0.0, 1.0);
                    mx += (sx / stick_len) * k;
                    my -= (sy / stick_len) * k;
                }
                // 右摇杆轻拨四向微操指令（回中解锁防连发）
                let rx = gp.value(Axis::RightStickX);
                let ry = gp.value(Axis::RightStickY);
                let rlen = (rx * rx + ry * ry).sqrt();
                if rlen < 0.30 {
                    self.rstick_latched = false;
                } else if !self.rstick_latched && rlen > 0.68 {
                    self.rstick_latched = true;
                    micro_cmd = if ry.abs() >= rx.abs() {
                        Some(if ry > 0.0 {
                            MicroCommandKind::RunInBehind
                        } else {
                            MicroCommandKind::DropSupport
                        })
                    } else {
                        Some(if rx < 0.0 {
                            MicroCommandKind::PressTarget
                        } else {
                            MicroCommandKind::CallForPass
                        })
                    };
                }
            }
        }

        let move_vec = Vec2::new(mx, my).clamp_len(1.0);

        // 菜单方向防抖 + 长按连发
        let raw_mx = if move_vec.x > 0.55 {
            1
        } else if move_vec.x < -0.55 {
            -1
        } else {
            0
        };
        let raw_my = if move_vec.y > 0.55 {
            1
        } else if move_vec.y < -0.55 {
            -1
        } else {
            0
        };

        let mut menu_x = 0i8;
        if raw_mx != 0 {
            if raw_mx != self.last_menu_x {
                menu_x = raw_mx;
                self.menu_repeat_x = 0.34;
            } else {
                self.menu_repeat_x -= dt;
                if self.menu_repeat_x <= 0.0 {
                    menu_x = raw_mx;
                    self.menu_repeat_x = 0.13;
                }
            }
        }
        self.last_menu_x = raw_mx;

        let mut menu_y = 0i8;
        if raw_my != 0 {
            if raw_my != self.last_menu_y {
                menu_y = raw_my;
                self.menu_repeat_y = 0.34;
            } else {
                self.menu_repeat_y -= dt;
                if self.menu_repeat_y <= 0.0 {
                    menu_y = raw_my;
                    self.menu_repeat_y = 0.13;
                }
            }
        }
        self.last_menu_y = raw_my;

        let now = self.time;
        let mut st_pass = self.pass.update(b_pass, dt, now);
        let mut st_long = self.long_pass.update(b_long, dt, now);
        let mut st_shoot = self.shoot.update(b_shoot, dt, now);
        let mut st_through = self.through.update(b_through, dt, now);
        let mut st_tactics = self.tactics.update(b_tactics, dt, now);

        // L2（W）短按循环心态；L2 + △/×/□/○ 组合下发局部微操指令（不冲突原有按键手感）
        if st_tactics.pressed {
            self.l2_combo_used = false;
        }
        if st_tactics.held {
            if st_through.pressed {
                micro_cmd = Some(MicroCommandKind::RunInBehind);
                st_through.pressed = false;
                st_through.held = false;
                self.l2_combo_used = true;
            } else if st_pass.pressed {
                micro_cmd = Some(MicroCommandKind::DropSupport);
                st_pass.pressed = false;
                st_pass.held = false;
                self.l2_combo_used = true;
            } else if st_shoot.pressed {
                micro_cmd = Some(MicroCommandKind::PressTarget);
                st_shoot.pressed = false;
                st_shoot.held = false;
                self.l2_combo_used = true;
            } else if st_long.pressed {
                micro_cmd = Some(MicroCommandKind::CallForPass);
                st_long.pressed = false;
                st_long.held = false;
                self.l2_combo_used = true;
            }
        }
        st_tactics.pressed = st_tactics.released && !self.l2_combo_used;

        FrameInput {
            move_vec,
            pass: st_pass,
            long_pass: st_long,
            shoot: st_shoot,
            through: st_through,
            switch: self.switch.update(b_switch, dt, now),
            sprint: self.sprint.update(b_sprint, dt, now),
            tactics: st_tactics,
            finesse: self.finesse.update(b_finesse, dt, now),
            start: self.start.update(b_start, dt, now),
            select: self.select.update(b_select, dt, now),
            exit,
            toggle_stats,
            toggle_record,
            menu_dir: (menu_x, menu_y),
            gamepads,
            micro_cmd,
            slider_delta,
        }
    }
}
