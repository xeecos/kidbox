//! 纯逻辑帧输入契约（按键状态与动作结构，无 GUI/手柄驱动依赖）。

use crate::command::MicroCommandKind;
use crate::math::Vec2;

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
    /// M4.2: 玩家本帧触发的局部微操指令（上升沿单次触发）
    pub micro_cmd: Option<MicroCommandKind>,
    /// M4.2: 玩家本帧调整全局战术滑块的增量（`[def_line, press_intensity, attack_width, pass_risk]`）
    pub slider_delta: [i8; 4],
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
            || self.micro_cmd.is_some()
            || self.slider_delta != [0; 4]
    }
}
