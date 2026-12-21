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
//! - Esc / 鼠标右键 = 退出
//! - F3       = 切换帧率 OSD
//! - F9       = 开始/停止本地录像（MJPEG AVI，默认存 $HOME/kidbox_data/soccer/records/）

use crate::math::Vec2;
use eframe::egui::{self, Key};
use gilrs::{Axis, Button, Gilrs};

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BtnState {
    pub held: bool,
    pub pressed: bool,
    pub released: bool,
    pub hold_secs: f32,
    /// 按下瞬间的释放蓄力时长（供松开触发传射蓄力使用）。
    pub released_hold: f32,
    /// 双击检测（0.28s 内连续按下）。
    pub double_tap: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameInput {
    pub move_vec: Vec2,
    pub pass: BtnState,      // ×
    pub long_pass: BtnState, // ○
    pub shoot: BtnState,     // □
    pub through: BtnState,   // △
    pub switch: BtnState,    // L1
    pub sprint: BtnState,    // R1
    pub tactics: BtnState,   // L2
    pub finesse: BtnState,   // R2
    pub start: BtnState,
    pub select: BtnState,
    pub exit: bool,
    pub toggle_stats: bool,
    /// F9：开始/停止本地录像（MJPEG AVI）
    pub toggle_record: bool,
    /// 菜单防抖方向 (-1/0/+1, -1/0/+1)
    pub menu_dir: (i8, i8),
    pub gamepads: usize,
}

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
}

impl FrameInput {
    /// 本帧是否有任何玩家操作（方向/摇杆/任意按键/功能键）。
    /// 用于主界面空闲计时：超过阈值无操作则自动进入 CPU vs CPU 自动比赛。
    pub fn any_activity(&self) -> bool {
        self.move_vec.x != 0.0
            || self.move_vec.y != 0.0
            || self.menu_dir != (0, 0)
            || self.pass.held
            || self.long_pass.held
            || self.shoot.held
            || self.through.held
            || self.switch.held
            || self.sprint.held
            || self.tactics.held
            || self.finesse.held
            || self.start.held
            || self.select.held
            || self.exit
            || self.toggle_stats
            || self.toggle_record
    }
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
        FrameInput {
            move_vec,
            pass: self.pass.update(b_pass, dt, now),
            long_pass: self.long_pass.update(b_long, dt, now),
            shoot: self.shoot.update(b_shoot, dt, now),
            through: self.through.update(b_through, dt, now),
            switch: self.switch.update(b_switch, dt, now),
            sprint: self.sprint.update(b_sprint, dt, now),
            tactics: self.tactics.update(b_tactics, dt, now),
            finesse: self.finesse.update(b_finesse, dt, now),
            start: self.start.update(b_start, dt, now),
            select: self.select.update(b_select, dt, now),
            exit,
            toggle_stats,
            toggle_record,
            menu_dir: (menu_x, menu_y),
            gamepads,
        }
    }
}
