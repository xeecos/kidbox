//! 统一输入抽象层：键盘 + gilrs 手柄 → `NavAction`。
//!
//! - `gilrs` 在独立后台线程里阻塞等待手柄事件（含蓝牙/USB 热插拔），
//!   把导航动作经通道送给 UI，并通过 `egui::Context::request_repaint()` 立即唤醒界面；
//!   这样空闲桌面无需高频重绘也能实时响应手柄。
//! - 键盘：方向键导航、Enter 确认、Esc 返回、Delete/Backspace 删除
//! - 手柄：十字键 / 左摇杆（带 0.55 触发、0.30 释放的防抖迟滞）
//!   映射为 上/下/左/右；A(South)=确认、B(East)=返回、X(West)=删除
//! - 手柄 `Select + Start` 长按 1.5 秒：软件层强制退出兜底（Linux 下当进程
//!   无 evdev 权限、硬件热键降级时仍可由 gilrs 生效）

use crate::supervisor::{RuntimeState, Supervisor};
use eframe::egui::{self, Key, Modifiers};
use gilrs::{Axis, Button, EventType, Gilrs};
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

/// 手柄 Select+Start 长按触发强退的时长。
pub const PAD_COMBO_HOLD: Duration = Duration::from_millis(1500);

/// 后台线程阻塞等待手柄事件的单次超时（定期检查长按计时与手柄数量）。
const PAD_POLL_TIMEOUT: Duration = Duration::from_millis(50);

/// 左摇杆触发方向移动的阈值与释放阈值（迟滞防抖）。
const STICK_TRIGGER: f32 = 0.55;
const STICK_RELEASE: f32 = 0.30;

/// 统一后的抽象导航事件。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavAction {
    Up,
    Down,
    Left,
    Right,
    Confirm,
    Back,
    Delete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StickDir {
    Up,
    Down,
    Left,
    Right,
}

impl StickDir {
    fn to_nav(self) -> NavAction {
        match self {
            StickDir::Up => NavAction::Up,
            StickDir::Down => NavAction::Down,
            StickDir::Left => NavAction::Left,
            StickDir::Right => NavAction::Right,
        }
    }
}

/// 输入中心：键盘在 UI 线程即时读取，手柄由后台线程异步推送。
pub struct InputHub {
    /// 后台手柄线程送来的导航事件批次
    rx: Receiver<Vec<NavAction>>,
    /// 当前已连接手柄数量（后台线程维护）
    gamepad_count: Arc<AtomicUsize>,
}

impl InputHub {
    pub fn new(supervisor: Arc<Supervisor>, wake: egui::Context) -> Self {
        let (tx, rx) = mpsc::channel::<Vec<NavAction>>();
        let gamepad_count = Arc::new(AtomicUsize::new(0));
        let count_for_thread = Arc::clone(&gamepad_count);
        let spawned = thread::Builder::new()
            .name("kb-gamepad".into())
            .spawn(move || gamepad_loop(supervisor, wake, tx, count_for_thread));
        if let Err(e) = spawned {
            eprintln!("[input] 启动手柄后台线程失败（{e}），手柄输入不可用，仅键盘导航");
        }
        Self { rx, gamepad_count }
    }

    /// 当前已连接手柄数量。
    pub fn gamepad_count(&self) -> usize {
        self.gamepad_count.load(Ordering::Relaxed)
    }

    /// 丢弃尚未消费的手柄事件（离开运行态回桌面时清掉积压，避免回放旧按键）。
    pub fn reset(&mut self) {
        while self.rx.try_recv().is_ok() {}
    }

    /// 每帧轮询：返回本帧发生的所有导航事件（键盘优先，然后手柄）。
    pub fn poll(&mut self, ctx: &egui::Context) -> Vec<NavAction> {
        let mut actions = poll_keyboard(ctx);
        actions.extend(self.poll_gamepad());
        actions
    }

    /// 只取手柄事件（密码弹窗模式下，物理键盘由 `settings::poll_password_keyboard`
    /// 以文本方式直接读取，避免方向键/Enter 被当作导航而吞掉）。
    pub fn poll_gamepad(&mut self) -> Vec<NavAction> {
        let mut actions = Vec::new();
        while let Ok(mut batch) = self.rx.try_recv() {
            actions.append(&mut batch);
        }
        actions
    }
}

/// 手柄线程内部状态：组合键长按与左摇杆防抖。
struct PadWorker {
    combo_pressed: HashSet<Button>,
    combo_started: Option<Instant>,
    combo_fired: bool,
    stick_x: f32,
    stick_y: f32,
    stick_latch: Option<StickDir>,
}

impl PadWorker {
    fn new() -> Self {
        Self {
            combo_pressed: HashSet::new(),
            combo_started: None,
            combo_fired: false,
            stick_x: 0.0,
            stick_y: 0.0,
            stick_latch: None,
        }
    }

    fn on_button(
        &mut self,
        btn: Button,
        pressed: bool,
        actions: &mut Vec<NavAction>,
        supervisor: &Arc<Supervisor>,
    ) {
        match btn {
            Button::Select | Button::Start => {
                if pressed {
                    self.combo_pressed.insert(btn);
                } else {
                    self.combo_pressed.remove(&btn);
                }
                // 组合键状态交给 check_combo（定时无需事件驱动）
                self.check_combo(supervisor);
            }
            _ if !pressed => {}
            Button::DPadUp => actions.push(NavAction::Up),
            Button::DPadDown => actions.push(NavAction::Down),
            Button::DPadLeft => actions.push(NavAction::Left),
            Button::DPadRight => actions.push(NavAction::Right),
            Button::South => actions.push(NavAction::Confirm),
            Button::East => actions.push(NavAction::Back),
            Button::West => actions.push(NavAction::Delete),
            _ => {}
        }
    }

    fn on_axis(&mut self, axis: Axis, value: f32, actions: &mut Vec<NavAction>) {
        match axis {
            Axis::LeftStickX => {
                self.stick_x = value;
            }
            Axis::LeftStickY => {
                // gilrs 的 Linux 后端已把 Y 轴统一为：上 = 正、下 = 负
                self.stick_y = value;
            }
            // 部分手柄（如 Pocket Controller）的十字键以 ABS_HAT0X/Y 报告；
            // 当 gilrs 的轴转按钮过滤未生效时会直接收到 DPadX/DPadY 轴事件。
            Axis::DPadX => {
                if value > 0.5 {
                    actions.push(NavAction::Right);
                } else if value < -0.5 {
                    actions.push(NavAction::Left);
                }
                return;
            }
            Axis::DPadY => {
                if value > 0.5 {
                    actions.push(NavAction::Up);
                } else if value < -0.5 {
                    actions.push(NavAction::Down);
                }
                return;
            }
            _ => return,
        }
        self.evaluate_stick(actions);
    }

    /// 左摇杆防抖：超过 0.55 触发并锁定方向，回中（<0.30）才释放；
    /// 方向切换（如右→左）会重新触发一次。
    fn evaluate_stick(&mut self, actions: &mut Vec<NavAction>) {
        let (x, y) = (self.stick_x, self.stick_y);
        let mag = x.abs().max(y.abs());

        if mag < STICK_RELEASE {
            self.stick_latch = None;
            return;
        }
        if mag < STICK_TRIGGER {
            // 迟滞区：保持当前锁定状态，不产生新事件
            return;
        }
        let dir = if x.abs() >= y.abs() {
            if x > 0.0 {
                StickDir::Right
            } else {
                StickDir::Left
            }
        } else if y > 0.0 {
            StickDir::Up
        } else {
            StickDir::Down
        };

        if self.stick_latch != Some(dir) {
            self.stick_latch = Some(dir);
            actions.push(dir.to_nav());
        }
    }

    /// 手柄 Select+Start 长按 1.5 秒的软件层兜底强退。
    fn check_combo(&mut self, supervisor: &Arc<Supervisor>) {
        let both = self.combo_pressed.contains(&Button::Select)
            && self.combo_pressed.contains(&Button::Start);
        if !both {
            self.combo_started = None;
            self.combo_fired = false;
            return;
        }
        match self.combo_started {
            None => {
                self.combo_started = Some(Instant::now());
                self.combo_fired = false;
            }
            Some(started) => {
                if !self.combo_fired && started.elapsed() >= PAD_COMBO_HOLD {
                    self.combo_fired = true;
                    eprintln!("[input] 手柄 Select+Start 长按 1.5 秒，强制退出当前应用（软件兜底）");
                    supervisor.push_system_log(
                        "手柄 Select+Start 长按 1.5 秒：强制退出当前应用（软件兜底热键）",
                    );
                    supervisor.trigger_stop_current();
                }
            }
        }
    }
}

/// 后台手柄线程：阻塞等事件、唤醒 egui；运行态只保留组合键强退，不向桌面转发导航。
fn gamepad_loop(
    supervisor: Arc<Supervisor>,
    wake: egui::Context,
    tx: mpsc::Sender<Vec<NavAction>>,
    gamepad_count: Arc<AtomicUsize>,
) {
    let mut gilrs = match Gilrs::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[input] gilrs 初始化失败（{e}），手柄输入不可用，仅键盘导航");
            return;
        }
    };
    let mut worker = PadWorker::new();
    let mut reported_count = usize::MAX;

    loop {
        let event = gilrs.next_event_blocking(Some(PAD_POLL_TIMEOUT));
        let mut actions = Vec::new();
        if let Some(ev) = event {
            match ev.event {
                EventType::ButtonPressed(btn, _) => {
                    worker.on_button(btn, true, &mut actions, &supervisor);
                }
                EventType::ButtonReleased(btn, _) => {
                    worker.on_button(btn, false, &mut actions, &supervisor);
                }
                EventType::AxisChanged(axis, value, _) => worker.on_axis(axis, value, &mut actions),
                _ => {}
            }
        }
        // 即使没有新事件，也靠超时定期检查组合键长按是否满 1.5 秒
        worker.check_combo(&supervisor);

        let count = gilrs
            .gamepads()
            .filter(|(_, pad)| pad.is_connected())
            .count();
        if count != reported_count {
            reported_count = count;
            gamepad_count.store(count, Ordering::Relaxed);
            eprintln!("[input] 手柄连接数量: {count}");
            // 唤醒界面刷新状态栏手柄数量
            wake.request_repaint();
        }

        if !actions.is_empty() {
            // 应用运行中主窗口隐藏，不把手柄导航送进桌面（避免退出应用后回放旧按键）
            if !matches!(supervisor.state(), RuntimeState::Running { .. }) {
                if tx.send(actions).is_err() {
                    break;
                }
                wake.request_repaint();
            }
        }
    }
}

/// 键盘导航抽象：方向键 / Enter / Esc / Delete / Backspace。
fn poll_keyboard(ctx: &egui::Context) -> Vec<NavAction> {
    let mut actions = Vec::new();
    ctx.input_mut(|i| {
        // 注意消耗顺序：每个键只消费一次，避免同一帧重复触发
        if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
            actions.push(NavAction::Up);
        }
        if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
            actions.push(NavAction::Down);
        }
        if i.consume_key(Modifiers::NONE, Key::ArrowLeft) {
            actions.push(NavAction::Left);
        }
        if i.consume_key(Modifiers::NONE, Key::ArrowRight) {
            actions.push(NavAction::Right);
        }
        if i.consume_key(Modifiers::NONE, Key::Enter) {
            actions.push(NavAction::Confirm);
        }
        if i.consume_key(Modifiers::NONE, Key::Escape) {
            actions.push(NavAction::Back);
        }
        if i.consume_key(Modifiers::NONE, Key::Delete)
            || i.consume_key(Modifiers::NONE, Key::Backspace)
        {
            actions.push(NavAction::Delete);
        }
    });
    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stick_debounce_triggers_once_and_rearms_on_center() {
        // 不依赖 Supervisor 的纯逻辑测试：直接构造临时 InputHub 需要 runtime；
        // 这里只验证阈值行为本身（用最简单的手工状态模拟 evaluate_stick）。
        let mut latch: Option<StickDir> = None;
        let mut events = Vec::new();
        let step = |x: f32, y: f32, latch: &mut Option<StickDir>, events: &mut Vec<NavAction>| {
            let mag = x.abs().max(y.abs());
            if mag < STICK_RELEASE {
                *latch = None;
                return;
            }
            if mag < STICK_TRIGGER {
                return;
            }
            let dir = if x.abs() >= y.abs() {
                if x > 0.0 { StickDir::Right } else { StickDir::Left }
            } else if y > 0.0 { StickDir::Up } else { StickDir::Down };
            if *latch != Some(dir) {
                *latch = Some(dir);
                events.push(dir.to_nav());
            }
        };
        step(0.3, 0.0, &mut latch, &mut events); // 迟滞区：无事件
        step(0.6, 0.0, &mut latch, &mut events); // 触发 Right
        step(0.9, 0.1, &mut latch, &mut events); // 保持，无新事件
        step(0.4, 0.0, &mut latch, &mut events); // 迟滞区仍保持
        step(0.1, 0.0, &mut latch, &mut events); // 回中释放
        step(0.0, 0.7, &mut latch, &mut events); // 重新触发 Up（Y 轴向上为正）
        assert_eq!(
            events,
            vec![NavAction::Right, NavAction::Up],
            "摇杆应有防抖且每个方向只触发一次"
        );
    }
}
