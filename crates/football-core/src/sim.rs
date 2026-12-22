//! WE2002 风格 11v11 足球物理、规则、状态机、定位球、点球大战、回放缓冲与相机控制。

use crate::events::Sfx;
use crate::input::FrameInput;
use crate::math::{angle_diff, lerp, lerp_angle, look_at, mat4_mul, perspective, wrap_angle, Mat4, Quat, Rng, Vec2, Vec3};
use crate::physics::{self, BallTuning};
use crate::teams::{resolve_away_kit, Condition, Formation, Kit, PlayerRole, TeamDef, TEAMS};
use std::collections::VecDeque;
use std::f32::consts::{FRAC_PI_2, PI};

// 标准国际足联球场尺寸（米）
pub const PITCH_HALF_X: f32 = 52.5;
pub const PITCH_HALF_Z: f32 = 34.0;
pub const GOAL_HALF_Z: f32 = 3.66;
pub const GOAL_HEIGHT: f32 = 2.44;
pub const GOAL_DEPTH: f32 = 2.25;
pub const POST_RADIUS: f32 = 0.085;
pub const PENALTY_BOX_X: f32 = 16.5;
pub const PENALTY_BOX_HALF_Z: f32 = 20.16;
pub const GOAL_BOX_X: f32 = 5.5;
pub const GOAL_BOX_HALF_Z: f32 = 9.16;
pub const PENALTY_SPOT_X: f32 = 41.5;
pub const BALL_RADIUS: f32 = 0.22;
pub const GRAVITY: f32 = 13.0;
pub const PLAYER_RADIUS: f32 = 0.44;
pub const GK_DIVE_RECOVER_DUR: f32 = 0.96;
pub const MAX_REPLAY_FRAMES: usize = 300; // 5s @ 60Hz
/// 固定物理步长（60Hz）。
pub const FIXED_DT: f32 = 1.0 / 60.0;
/// 默认高层 AI 决策间隔（每 6 帧 = 10Hz 触发一次决策）。
pub const DEFAULT_DECISION_INTERVAL: u32 = 6;
/// 短传练习中上抢的客队防守球员（客队 15 号，非门将）。
pub const PRACTICE_CHASER_IDX: usize = 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Difficulty {
    Beginner,
    Amateur,
    Professional,
    TopPlayer,
}

impl Difficulty {
    #[allow(dead_code)]
    pub const ALL: [Difficulty; 4] = [
        Difficulty::Beginner,
        Difficulty::Amateur,
        Difficulty::Professional,
        Difficulty::TopPlayer,
    ];

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Beginner => "入门 ★",
            Self::Amateur => "业余 ★★",
            Self::Professional => "职业 ★★★",
            Self::TopPlayer => "顶尖 ★★★★★",
        }
    }

    pub fn skill(self) -> f32 {
        match self {
            Self::Beginner => 0.56,
            Self::Amateur => 0.72,
            Self::Professional => 0.87,
            Self::TopPlayer => 0.99,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Beginner => Self::Amateur,
            Self::Amateur => Self::Professional,
            Self::Professional => Self::TopPlayer,
            Self::TopPlayer => Self::Beginner,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeOfDay {
    Day,
    Sunset,
    Night,
}

impl TimeOfDay {
    #[allow(dead_code)]
    pub const ALL: [TimeOfDay; 3] = [TimeOfDay::Day, TimeOfDay::Sunset, TimeOfDay::Night];

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Day => "晴朗日场",
            Self::Sunset => "黄昏余晖",
            Self::Night => "璀璨夜场",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Day => Self::Sunset,
            Self::Sunset => Self::Night,
            Self::Night => Self::Day,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraMode {
    WeWide,
    Normal,
    Broadcast,
    Vertical,
}

impl CameraMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::WeWide => "实况广角",
            Self::Normal => "标准视角",
            Self::Broadcast => "电视转播",
            Self::Vertical => "纵向视角",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::WeWide => Self::Normal,
            Self::Normal => Self::Broadcast,
            Self::Broadcast => Self::Vertical,
            Self::Vertical => Self::WeWide,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mentality {
    Defensive,
    Balanced,
    Attacking,
}

impl Mentality {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Defensive => "防守",
            Self::Balanced => "均衡",
            Self::Attacking => "进攻",
        }
    }

    pub fn cycle(self) -> Self {
        match self {
            Self::Defensive => Self::Balanced,
            Self::Balanced => Self::Attacking,
            Self::Attacking => Self::Defensive,
        }
    }

    pub fn x_shift(self) -> f32 {
        match self {
            Self::Defensive => -0.14,
            Self::Balanced => 0.0,
            Self::Attacking => 0.14,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassMode {
    SemiAuto,
    Auto,
    Manual,
}

impl PassMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::SemiAuto => "半自动",
            Self::Auto => "自动",
            Self::Manual => "手动",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::SemiAuto => Self::Auto,
            Self::Auto => Self::Manual,
            Self::Manual => Self::SemiAuto,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::SemiAuto => Self::Manual,
            Self::Auto => Self::SemiAuto,
            Self::Manual => Self::Auto,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MatchConfig {
    pub home_team: usize,
    pub away_team: usize,
    pub home_formation: Formation,
    pub away_formation: Formation,
    pub difficulty: Difficulty,
    pub match_mins_real: f32, // 现实分钟数（例如 3 / 5 / 10）
    pub time_of_day: TimeOfDay,
    pub pass_mode: PassMode,
    pub offside_enabled: bool,
    pub extra_time_enabled: bool,
    pub penalties_enabled: bool,
    pub ai_home: bool,
    pub penalty_shootout_only: bool,
    pub practice_mode: bool,
    /// 自动比赛（CPU vs CPU）：双方 AI 自主比赛，半场/加时休息自动推进，用于演示与整机验证。
    pub auto_play: bool,
    /// 回退到重构前的球体物理参数（`BallTuning::legacy()`），用于 A/B 对比。
    pub legacy_ball_physics: bool,
    /// 使用无外部依赖的 `ChaCha8Rng`（支持 `(seed, stream)` 独立并行流）。
    pub use_chacha_rng: bool,
    /// 快速无头模式：跳过录像缓冲、横幅、相机、音效队列、球网波纹等纯表现逻辑，并隐含跳过回放阶段。
    pub fast_headless: bool,
    /// 跳过进球回放阶段（`GoalScored` 后直接开球）。
    pub skip_replays: bool,
    /// 高层 AI 决策间隔（物理帧数，默认 6 帧 = 10Hz；合法范围 1..=12）。
    pub decision_interval: u32,
    /// 某队外场球员是否由外部控制器接管（仍保留门将逻辑与门将抱球退区规则）。
    pub external_outfield_ai: [bool; 2],
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            home_team: 0, // BRA
            away_team: 1, // FRA
            home_formation: TEAMS[0].default_formation,
            away_formation: TEAMS[1].default_formation,
            difficulty: Difficulty::Amateur,
            match_mins_real: 4.0,
            time_of_day: TimeOfDay::Night,
            pass_mode: PassMode::SemiAuto,
            offside_enabled: true,
            extra_time_enabled: true,
            penalties_enabled: true,
            ai_home: false,
            penalty_shootout_only: false,
            practice_mode: false,
            auto_play: false,
            legacy_ball_physics: false,
            use_chacha_rng: false,
            fast_headless: false,
            skip_replays: false,
            decision_interval: DEFAULT_DECISION_INTERVAL,
            external_outfield_ai: [false, false],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PracticeDrill {
    Dribble,
    ShortPass,
    ThroughBall,
    LongPass,
    Shooting,
}

impl PracticeDrill {
    pub fn next(self) -> Self {
        match self {
            Self::Dribble => Self::ShortPass,
            Self::ShortPass => Self::ThroughBall,
            Self::ThroughBall => Self::LongPass,
            Self::LongPass => Self::Shooting,
            Self::Shooting => Self::Dribble,
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Dribble => "带球练习",
            Self::ShortPass => "短传练习",
            Self::ThroughBall => "直传练习",
            Self::LongPass => "长传练习",
            Self::Shooting => "射门练习",
        }
    }

    #[allow(dead_code)]
    pub fn label_en(self) -> &'static str {
        match self {
            Self::Dribble => "DRIBBLE",
            Self::ShortPass => "SHORT PASS",
            Self::ThroughBall => "THROUGH BALL",
            Self::LongPass => "LONG PASS",
            Self::Shooting => "SHOOTING",
        }
    }

    pub fn hint_zh(self) -> &'static str {
        match self {
            Self::Dribble => "绕橘色标志桶练习变速变向 · R1冲刺 / R2微操盘带 · □随时射门",
            Self::ShortPass => "按 × 在 1 名防守球员逼抢下三角短传 · L1点按重置球位",
            Self::ThroughBall => "看准队友前插按 △ 直塞身后 · L1+△ 挑传",
            Self::LongPass => "蓄力按 ○ 长传转移至远端队友 · L1+□ 吊射",
            Self::Shooting => "蓄力按 □ 射门 · R2+□ 弧线搓射 · L1+□ 挑射",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayerAction {
    Normal,
    Trapping,
    ShotWindup,
    Kicking,
    Sliding,
    Stumbled,
    Jumping,
    GkDiving,
    GkDiveRecover,
    GkPickup,
    GkHolding,
    GkThrowing,
    Celebrating,
    SetPiece,
    ThrowInHold,
    ThrowInRelease,
    Feint,
}

#[derive(Clone, Debug)]
pub struct Player {
    pub id: usize, // 0..11 home, 11..22 away
    pub team: usize, // 0 home, 1 away
    pub slot: usize, // 0..11
    pub name: &'static str,
    pub number: u8,
    pub role: PlayerRole,
    pub condition: Condition,
    // 有效属性 (0.0 .. ~1.12)
    pub speed: f32,
    pub accel: f32,
    pub shoot_power: f32,
    pub shoot_acc: f32,
    pub pass: f32,
    pub dribble: f32,
    pub defense: f32,
    pub header: f32,
    pub gk: f32,
    pub max_stamina: f32,
    pub skin: [f32; 3],
    pub hair: [f32; 3],

    // 物理状态
    pub pos: Vec3,
    pub vel: Vec3,
    pub facing: f32, // rad, 0 => +X, +PI/2 => +Z
    pub stamina: f32,
    pub action: PlayerAction,
    pub action_timer: f32,
    pub anim_phase: f32,
    pub anim_speed: f32,
    pub kick_cd: f32,
    pub yellow_cards: u8,
    pub red_card: bool,
    /// 本局是否激活参与（用于小场/课程模式与红牌纪律状态解耦）。
    pub active: bool,
    pub one_two_sprint: f32,
    pub dive_dir: f32, // -1 left / +1 right along Z
    pub has_ball: bool,
    pub home_anchor: (f32, f32),
    /// 惯性俯仰倾角（rad，负=加速前倾，正=急停后仰）
    pub lean_pitch: f32,
    /// 惯性侧倾角（rad，高速变向/转弯向心压弯）
    pub lean_roll: f32,
    /// 射门蓄力/引腿挥摆进度（0.0..1.0，用于 3D 后摆蓄力与下压击球动画）
    pub shot_windup_frac: f32,
    /// 高空胸部停球标记（true=胸部缓冲停球，false=脚背/大腿缓冲停球）
    pub trap_high: bool,
    /// 节奏性盘带下次触球冷却（秒）
    pub dribble_touch_cd: f32,
    /// 当前连续控球时间（秒，驱动真实停球→带球观察→出球节奏）
    pub possession_time: f32,
    /// 个人错峰视觉反应计时器（秒）
    pub ai_react_timer: f32,
    /// 上一次视觉反应时锁定的移动目标
    pub ai_cached_target: Vec3,
    /// 当前帧玩家/AI 的即时移动转向意图（用于急转弯时第 1 帧响应控球）
    pub dribble_intent: Vec3,
    /// 双击 R1 重趟球保护计时器（期间不强行收回前方趟出的球）
    pub knock_on_timer: f32,
    /// 离散带球脚踢动作计时器（秒，驱动 3D 脚背轻挑/拨球动画）
    pub dribble_kick_timer: f32,
    /// 贴身对抗动量交换冷却（秒），防止每帧重复冲量
    pub bump_cd: f32,
}

impl Player {
    /// 球员本局是否处于可上场参与状态（已激活且未被红牌罚下）。
    #[inline]
    pub fn is_available(&self) -> bool {
        self.active && !self.red_card
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.facing.cos(), 0.0, self.facing.sin())
    }

    pub fn move_speed_cap(&self, sprinting: bool, has_ball: bool) -> f32 {
        let base = 4.65 + self.speed * 1.45; // ~5.6..6.1 m/s
        let stam_fac = 0.80 + 0.20 * self.stamina.clamp(0.0, 1.0);
        let spr = if sprinting && self.stamina > 0.06 {
            1.24
        } else {
            1.0
        };
        let ball_pen = if has_ball {
            0.84 + 0.06 * self.dribble
        } else {
            1.0
        };
        base * stam_fac * spr * ball_pen
    }

    /// 爆发型指数 `[-1, 1]`（阶段 3 加速原型）：
    /// 加速度与盘带灵巧占优、绝对速度略低者 → 正（爆发型，如罗纳尔多/齐达内/亨利）；
    /// 高大强壮的强力型（速度/头球/防守占比高、灵巧低，如科勒/斯塔姆、门将）→ 负（长距型）。
    /// 基于 `TEAMS` 原始属性分布标定：中位数约 0.16 → 映射后约 0，极值约 ±1。
    pub fn burst_index(&self) -> f32 {
        let raw = (self.accel * 0.6 + self.dribble * 0.4) - self.speed * 0.55 - 0.35;
        (raw / 0.105).clamp(-1.0, 1.0)
    }

    /// 贴身对抗冲量用的相对质量指数（≈0.85–1.18）：防守/头球/速度属性占比高者更“沉”。
    pub fn mass_index(&self) -> f32 {
        let core = self.defense * 0.45 + self.header * 0.35 + self.speed * 0.20;
        (0.85 + (core - 0.55) * 0.55).clamp(0.85, 1.18)
    }

    /// 统一牛顿力学移动与动作惯性解算器（三段式发力加速曲线、急停制动、速度相关转向半径、锐角折返滑步与重心倾角）。
    pub fn steer_with_inertia(
        &mut self,
        desired_dir: Vec3,
        desired_speed: f32,
        dt: f32,
        look_override: Option<f32>,
    ) {
        let old_vel = self.vel;
        let v = Vec3::new(self.vel.x, 0.0, self.vel.z);
        let spd = v.xz_len();
        let agility = 0.84 + self.dribble * 0.22 + self.accel * 0.14;

        // 三段式人体冲刺力-速曲线：起步爆发快、中段匀加速、极速渐近。
        // 阶段 3 加速原型：按 `burst_index`（b）缩放三段发力，不改 `move_speed_cap` 极速上限——
        // 爆发型（b>0）0–5.2 m/s 更快、极速段收敛稍慢；长距型（b<0）起步稍慢、5.2 m/s 以上更猛。
        let b = self.burst_index();
        let (early_f, mid_f, late_f) = if b >= 0.0 {
            (1.0 + 0.22 * b, 1.0 + 0.10 * b, 1.0 - 0.22 * b)
        } else {
            (1.0 + 0.10 * b, 1.0 + 0.15 * b, 1.0 - 0.45 * b)
        };
        let base_accel = if spd < 2.5 {
            (11.0 + self.accel * 3.8) * early_f
        } else if spd < 5.2 {
            (6.6 + self.accel * 2.6) * mid_f
        } else {
            (4.2 + self.accel * 1.8) * late_f
        };
        let max_decel = 9.2 + self.accel * 3.0 + self.dribble * 1.2;

        if desired_speed > 0.12 && desired_dir.xz_len() > 0.05 {
            self.dribble_intent = desired_dir.normalize_or_zero();
        } else {
            self.dribble_intent = Vec3::ZERO;
        }

        let new_vel = if desired_speed <= 0.12 || desired_dir.xz_len() < 0.05 {
            // 惯性滑行制动至停下
            let new_spd = (spd - max_decel * dt).max(0.0);
            if new_spd <= 0.02 || spd < 1e-4 {
                Vec3::ZERO
            } else {
                v.scale(new_spd / spd)
            }
        } else {
            let want_dir = Vec3::new(desired_dir.x, 0.0, desired_dir.z).normalize_or_zero();
            if spd < 0.75 {
                let new_spd = (spd + base_accel * dt).min(desired_speed);
                want_dir.scale(new_spd)
            } else {
                let cur_dir = v.scale(1.0 / spd);
                let align = cur_dir.dot(want_dir).clamp(-1.0, 1.0);
                if align < 0.25 {
                    // 高速急停折返（> ~75°）：分解为沿惯性方向的蹬地制动 + 垂直侧向鞋钉抓地切变 + 少量目标向发力
                    let brake_v = cur_dir.scale((spd - max_decel * 1.08 * dt).max(0.0));
                    let lat_vec = want_dir.sub(cur_dir.scale(align));
                    let lat_push = lat_vec.scale(max_decel * 0.78 * dt);
                    let rev_push = want_dir.scale(base_accel * 0.25 * dt);
                    let mut cand = brake_v.add(lat_push).add(rev_push);
                    let cspd = cand.xz_len();
                    if cspd > desired_speed {
                        cand = cand.scale(desired_speed / cspd);
                    }
                    cand
                } else {
                    // 速度相关转弯半径限制 + 转弯动能损耗
                    let speed_frac = (spd / 7.5).clamp(0.0, 1.0);
                    let max_turn = lerp(10.2, 3.6, speed_frac * speed_frac) * agility;
                    let cur_ang = cur_dir.z.atan2(cur_dir.x);
                    let want_ang = want_dir.z.atan2(want_dir.x);
                    let diff_ang = angle_diff(cur_ang, want_ang);
                    let step_ang = diff_ang.clamp(-max_turn * dt, max_turn * dt);
                    let next_ang = cur_ang + step_ang;
                    let next_dir = Vec3::new(next_ang.cos(), 0.0, next_ang.sin());

                    let turn_bleed = ((1.0 - align) * 0.45).min(0.38);
                    let eff_target_spd = desired_speed * (1.0 - turn_bleed);
                    let new_spd = if eff_target_spd > spd {
                        (spd + base_accel * dt).min(eff_target_spd)
                    } else {
                        (spd - max_decel * dt).max(eff_target_spd)
                    };
                    next_dir.scale(new_spd)
                }
            }
        };

        self.vel = Vec3::new(new_vel.x, self.vel.y, new_vel.z);

        let new_spd = new_vel.xz_len();
        if let Some(ang) = look_override {
            self.facing = lerp_angle(self.facing, ang, (6.2 * dt).min(1.0));
        } else if new_spd > 0.35 {
            let turn_k = lerp(7.5, 4.8, (new_spd / 7.5).clamp(0.0, 1.0));
            self.facing = lerp_angle(
                self.facing,
                new_vel.z.atan2(new_vel.x),
                (turn_k * dt).min(1.0),
            );
        } else if desired_dir.xz_len() > 0.1 {
            self.facing = lerp_angle(
                self.facing,
                desired_dir.z.atan2(desired_dir.x),
                (6.8 * dt).min(1.0),
            );
        }

        // 由瞬时加速度投影到球员局部坐标系生成前倾/后仰/侧倾角
        let inv_dt = 1.0 / dt.max(1e-4);
        let ax = (new_vel.x - old_vel.x) * inv_dt;
        let az = (new_vel.z - old_vel.z) * inv_dt;
        let (sf, cf) = self.facing.sin_cos();
        let fwd_acc = ax * cf + az * sf;
        let lat_acc = ax * (-sf) + az * cf;
        let target_pitch = if fwd_acc >= 0.0 {
            -(fwd_acc / 11.0).clamp(0.0, 1.0) * 0.24
        } else {
            (-fwd_acc / 12.0).clamp(0.0, 1.0) * 0.32
        };
        let target_roll = (lat_acc / 10.5).clamp(-1.0, 1.0) * 0.28;
        let filt = (dt * 10.0).min(1.0);
        self.lean_pitch = lerp(self.lean_pitch, target_pitch, filt);
        self.lean_roll = lerp(self.lean_roll, target_roll, filt);
    }
}

#[derive(Clone, Debug)]
pub struct Ball {
    pub pos: Vec3,
    pub vel: Vec3,
    pub spin: Vec3, // rad/s; y 分量产生香蕉球水平弧线，x/z 产生落叶球/回旋
    pub rot: Quat,
    pub owner: Option<usize>,
    pub last_touch_team: usize,
    pub last_touch_player: Option<usize>,
    pub pass_release_pos: Vec3,
    pub pass_team: Option<usize>,
    /// 传球出手瞬间对方处于越位位置的球员位掩码
    pub offside_mask: u32,
    pub in_goal: Option<usize>, // 进球方 (0/1)
    pub was_shot: bool,
    pub shot_team: usize,
    /// 无旋球（电梯球）随机扰动：独立于 `MatchSim::rng` 的确定性种子
    pub knuckle_seed: u32,
    /// 距离下次更换扰动方向的时间（秒）
    pub knuckle_timer: f32,
    /// 当前无旋扰动加速度（m/s²，水平垂直于速度方向为主）
    pub knuckle_accel: Vec3,
}

impl Default for Ball {
    fn default() -> Self {
        Self {
            pos: Vec3::new(0.0, BALL_RADIUS, 0.0),
            vel: Vec3::ZERO,
            spin: Vec3::ZERO,
            rot: Quat::IDENTITY,
            owner: None,
            last_touch_team: 0,
            last_touch_player: None,
            pass_release_pos: Vec3::ZERO,
            pass_team: None,
            offside_mask: 0,
            in_goal: None,
            was_shot: false,
            shot_team: 0,
            knuckle_seed: 0x5EED_2002,
            knuckle_timer: 0.0,
            knuckle_accel: Vec3::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetPieceKind {
    KickOff,
    ThrowIn,
    CornerKick,
    GoalKick,
    FreeKick,
    PenaltyKick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchPhase {
    KickOff,
    Playing,
    GoalScored,
    Replay,
    ThrowIn,
    CornerKick,
    GoalKick,
    FreeKick,
    PenaltyKick,
    Offside,
    HalfTime,
    ExtraTimeBreak,
    PenaltyShootout,
    FullTime,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct GoalEvent {
    pub team: usize,
    pub scorer_name: &'static str,
    pub scorer_num: u8,
    pub minute: u32,
    pub is_penalty: bool,
}

#[derive(Clone, Debug, Default)]
pub struct TeamStats {
    pub shots: u32,
    pub shots_on_target: u32,
    pub passes: u32,
    pub passes_completed: u32,
    /// 直塞次数（含直塞式传球，不含高球长传）
    pub through_passes: u32,
    /// 长传次数（含边路传中与高球长传）
    pub long_passes: u32,
    /// 进攻半场向己方半场方向的回传球次数（用于评估前场回传倾向）
    pub back_passes: u32,
    pub tackles: u32,
    pub fouls: u32,
    pub corners: u32,
    pub offsides: u32,
    pub yellow_cards: u32,
    pub red_cards: u32,
    pub possession_ticks: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ReplayPlayer {
    pub pos: Vec3,
    pub facing: f32,
    pub action: PlayerAction,
    pub anim_phase: f32,
    pub anim_speed: f32,
    pub dive_dir: f32,
    pub action_timer: f32,
    pub lean_pitch: f32,
    pub lean_roll: f32,
    pub shot_windup_frac: f32,
    pub trap_high: bool,
    pub dribble_kick_timer: f32,
}

#[derive(Clone, Debug)]
pub struct ReplayFrame {
    pub ball_pos: Vec3,
    pub ball_rot: Quat,
    pub players: [ReplayPlayer; 22],
    pub ref_pos: Vec3,
    pub ref_facing: f32,
    pub ref_speed: f32,
    pub net_ripple_team: Option<usize>,
    pub net_ripple_pos: Vec3,
    pub net_ripple_amp: f32,
    pub net_ripple_time: f32,
}

#[derive(Clone, Debug)]
pub struct ShootoutState {
    pub active_team: usize,
    pub round: u32, // 0-indexed kick pair
    pub home_results: Vec<bool>,
    pub away_results: Vec<bool>,
    pub kicker_idx: usize,
    pub keeper_idx: usize,
    pub aim_z: f32,
    pub charge: f32,
    pub kicking: bool,
    pub wait_timer: f32,
    pub result_banner: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChargeKind {
    None,
    Pass,
    Through,
    LongPass,
    Shoot,
}

/// 连续预输入的「方向 + 动作」缓冲指令（最多排队 2 条，时机合适时按 FIFO 顺序依次执行）。
#[derive(Clone, Copy, Debug)]
pub struct QueuedAction {
    pub kind: ChargeKind,
    pub dir: Vec2,
    pub power: f32,
    pub loft: bool,
    pub chip: bool,
    pub finesse: bool,
    pub one_two: bool,
    pub ttl: f32,
    pub min_delay: f32,
    pub from_player: Option<usize>,
    pub pre_touch: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct PendingShot {
    pub shooter: usize,
    pub input_dir: Vec2,
    pub power: f32,
    pub chip: bool,
    pub finesse: bool,
    pub timer: f32,
    pub total: f32,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct Banner {
    pub title: String,
    pub subtitle: String,
    pub color: [u8; 3],
    pub timer: f32,
    pub duration: f32,
}

#[derive(Clone, Debug)]
pub struct CameraState {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
    pub mode: CameraMode,
    pub orbit_angle: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0.0, 26.0, 46.0),
            target: Vec3::ZERO,
            fov_deg: 42.0,
            mode: CameraMode::WeWide,
            orbit_angle: 0.0,
        }
    }
}

pub struct MatchSim {
    pub cfg: MatchConfig,
    pub home_kit: Kit,
    pub away_kit: Kit,
    pub home_gk_kit: Kit,
    pub away_gk_kit: Kit,

    pub players: Vec<Player>,
    pub ball: Ball,
    pub ref_pos: Vec3,
    pub ref_facing: f32,
    pub ref_anim: f32,
    pub ref_speed: f32,

    pub score: [u32; 2],
    pub stats: [TeamStats; 2],
    pub goals: Vec<GoalEvent>,
    pub half: u8, // 1, 2, 3 (ET1), 4 (ET2)
    pub match_clock_secs: f32, // 虚拟比赛秒 (0..5400+)
    pub stoppage_secs: f32,
    pub phase: MatchPhase,
    pub phase_timer: f32,
    pub set_piece_team: usize,
    pub set_piece_pos: Vec3,
    pub set_piece_taker: usize,
    pub set_piece_aim: f32,
    pub last_set_piece: SetPieceKind,
    pub kickoff_team: usize,
    /// home 队当前进攻方向：+1 表示向右 (+X) 进攻，-1 表示向左 (-X) 进攻（半场交换）。
    pub home_attack_dir: f32,

    pub active_home: usize,
    pub second_press_idx: Option<usize>,
    pub home_mentality: Mentality,
    pub away_mentality: Mentality,
    pub charge_kind: ChargeKind,
    pub charge_val: f32,
    pub charge_loft: bool,
    pub charge_finesse: bool,
    pub charge_chip: bool,
    pub aim_indicator_pos: Option<Vec3>,

    // 球网抖动
    pub net_ripple_team: Option<usize>, // 被击中的球门所属方 (0 或 1，按球门位置 left=0/right=1)
    pub net_ripple_pos: Vec3,
    pub net_ripple_amp: f32,
    pub net_ripple_time: f32,

    // 回放
    pub replay_buf: VecDeque<ReplayFrame>,
    pub replay_cursor: f32,
    pub replay_active: bool,
    pub replay_goal_team: usize,

    // 点球大战
    pub shootout: Option<ShootoutState>,

    // 旗帜与相机
    pub banner: Option<Banner>,
    pub camera: CameraState,
    pub crowd_excitement: f32,
    pub sfx_queue: Vec<Sfx>,
    pub rng: Rng,
    pub frame_count: u64,
    pub title_demo: bool,
    pub corner_flag_phase: f32,
    pub last_scorer: Option<usize>,
    pub post_hit_cd: f32,
    pub gk_hold_timer: f32,
    pub ai_think_timer: f32,
    pub winner: Option<usize>,
    pub pass_target_hint: Option<usize>,
    pub pass_receiver: Option<usize>,
    /// 直塞（带提前量传球）的预期落点：接球人优先向该点前插迎球，
    /// 避免球从身前滚过时被“回身/原地接球”变成传到脚下（非直塞时为 None）。
    pub pass_lead_pos: Option<Vec3>,
    pub preview_pass_target: Option<usize>,
    pub one_two_flag: bool,
    pub pending_shot: Option<PendingShot>,
    /// 连续 2 次「方向 + 动作」预输入指令队列
    pub action_queue: VecDeque<QueuedAction>,
    /// 当前蓄力期间最后一次有效摇杆方向
    pub charge_dir: Vec2,
    // 自由练习模式
    pub practice_drill: PracticeDrill,
    pub practice_reset_timer: f32,
    pub practice_cones: Vec<Vec3>,
    pub practice_shots: u32,
    pub practice_goals: u32,
    pub practice_short_passes: u32,
    pub practice_through_passes: u32,
    pub practice_long_passes: u32,
    /// 玩家手动切人后的自动切人冷却（秒），避免手动选择的光标被下一帧立刻抢回
    pub cursor_lock_timer: f32,
    l1_combo_used: bool,
    /// 当前生效的球体物理参数（默认阶段 1 新模型，可由 `cfg.legacy_ball_physics` 切回旧版）
    pub ball_tuning: BallTuning,
}

/// 双频步进返回摘要。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepSummary {
    pub substeps: u32,
    pub score_delta: [u32; 2],
    pub phase: MatchPhase,
    pub frame_count: u64,
    pub match_ended: bool,
}

impl MatchSim {
    pub fn new(cfg: MatchConfig, seed: u32) -> Self {
        Self::new_seeded(cfg, seed as u64, 0)
    }

    pub fn new_chacha(mut cfg: MatchConfig, seed: u64, stream: u64) -> Self {
        cfg.use_chacha_rng = true;
        Self::new_seeded(cfg, seed, stream)
    }

    pub fn new_seeded(cfg: MatchConfig, seed: u64, stream: u64) -> Self {
        let mut cfg = cfg;
        if cfg.auto_play {
            // 自动比赛：双方均由 AI 驱动，且不进入练习/点球专用入口
            cfg.ai_home = true;
            cfg.practice_mode = false;
            cfg.penalty_shootout_only = false;
        }
        let ball_tuning = if cfg.legacy_ball_physics {
            BallTuning::legacy()
        } else {
            BallTuning::v2()
        };
        let mut rng = if cfg.use_chacha_rng {
            Rng::chacha8(seed, stream)
        } else {
            Rng::new(seed as u32)
        };
        let home_def = &TEAMS[cfg.home_team % TEAMS.len()];
        let away_def = &TEAMS[cfg.away_team % TEAMS.len()];
        let home_kit = home_def.home_kit;
        let away_kit = resolve_away_kit(home_def, away_def);

        let mut players = Vec::with_capacity(22);
        for team_idx in 0..2 {
            let tdef = if team_idx == 0 { home_def } else { away_def };
            let form = if team_idx == 0 {
                cfg.home_formation
            } else {
                cfg.away_formation
            };
            let anchors = form.anchors();
            for slot in 0..11 {
                let tpl = tdef.players[slot];
                let cond = Condition::random(&mut rng);
                let m = cond.stat_mult();
                let sc = |v: u8| ((v as f32 / 100.0) * m).clamp(0.42, 1.14);
                let id = team_idx * 11 + slot;
                let (ax, az, role) = anchors[slot];
                players.push(Player {
                    id,
                    team: team_idx,
                    slot,
                    name: tpl.name,
                    number: tpl.number,
                    role,
                    condition: cond,
                    speed: sc(tpl.speed),
                    accel: sc(tpl.accel),
                    shoot_power: sc(tpl.shoot_power),
                    shoot_acc: sc(tpl.shoot_acc),
                    pass: sc(tpl.pass),
                    dribble: sc(tpl.dribble),
                    defense: sc(tpl.defense),
                    header: sc(tpl.header),
                    gk: sc(tpl.gk),
                    max_stamina: (tpl.stamina as f32 / 100.0).clamp(0.65, 1.0),
                    skin: tpl.skin,
                    hair: tpl.hair,
                    pos: Vec3::ZERO,
                    vel: Vec3::ZERO,
                    facing: if team_idx == 0 { 0.0 } else { PI },
                    stamina: 1.0,
                    action: PlayerAction::Normal,
                    action_timer: 0.0,
                    anim_phase: rng.range(0.0, PI * 2.0),
                    anim_speed: 0.0,
                    kick_cd: 0.0,
                    yellow_cards: 0,
                    red_card: false,
                    active: true,
                    one_two_sprint: 0.0,
                    dive_dir: 0.0,
                    has_ball: false,
                    home_anchor: (ax, az),
                    lean_pitch: 0.0,
                    lean_roll: 0.0,
                    shot_windup_frac: 0.0,
                    trap_high: false,
                    dribble_touch_cd: 0.0,
                    possession_time: 0.0,
                    ai_react_timer: rng.range(0.0, 0.24),
                    ai_cached_target: Vec3::ZERO,
                    dribble_intent: Vec3::ZERO,
                    knock_on_timer: 0.0,
                    dribble_kick_timer: 0.0,
                    bump_cd: 0.0,
                });
            }
        }

        let mut sim = Self {
            cfg,
            home_kit,
            away_kit,
            home_gk_kit: home_def.gk_kit,
            away_gk_kit: away_def.gk_kit,
            players,
            ball: Ball::default(),
            ref_pos: Vec3::new(0.0, 0.0, 10.0),
            ref_facing: -FRAC_PI_2,
            ref_anim: 0.0,
            ref_speed: 0.0,
            score: [0, 0],
            stats: [TeamStats::default(), TeamStats::default()],
            goals: Vec::new(),
            half: 1,
            match_clock_secs: 0.0,
            stoppage_secs: 0.0,
            phase: MatchPhase::KickOff,
            phase_timer: 1.2,
            set_piece_team: 0,
            set_piece_pos: Vec3::ZERO,
            set_piece_taker: 10,
            set_piece_aim: 0.0,
            last_set_piece: SetPieceKind::KickOff,
            kickoff_team: 0,
            home_attack_dir: 1.0,
            active_home: 10,
            second_press_idx: None,
            home_mentality: Mentality::Balanced,
            away_mentality: Mentality::Balanced,
            charge_kind: ChargeKind::None,
            charge_val: 0.0,
            charge_loft: false,
            charge_finesse: false,
            charge_chip: false,
            aim_indicator_pos: None,
            net_ripple_team: None,
            net_ripple_pos: Vec3::ZERO,
            net_ripple_amp: 0.0,
            net_ripple_time: 0.0,
            replay_buf: if cfg.fast_headless || cfg.skip_replays {
                VecDeque::new()
            } else {
                VecDeque::with_capacity(MAX_REPLAY_FRAMES + 4)
            },
            replay_cursor: 0.0,
            replay_active: false,
            replay_goal_team: 0,
            shootout: None,
            banner: None,
            camera: CameraState::default(),
            crowd_excitement: 0.22,
            sfx_queue: if cfg.fast_headless {
                Vec::new()
            } else {
                Vec::with_capacity(16)
            },
            rng,
            frame_count: 0,
            title_demo: false,
            corner_flag_phase: 0.0,
            last_scorer: None,
            post_hit_cd: 0.0,
            gk_hold_timer: 0.0,
            ai_think_timer: 0.0,
            winner: None,
            pass_target_hint: None,
            pass_receiver: None,
            pass_lead_pos: None,
            preview_pass_target: None,
            one_two_flag: false,
            pending_shot: None,
            action_queue: VecDeque::with_capacity(2),
            charge_dir: Vec2::ZERO,
            practice_drill: PracticeDrill::Dribble,
            practice_reset_timer: 0.0,
            practice_cones: Vec::new(),
            practice_shots: 0,
            practice_goals: 0,
            practice_short_passes: 0,
            practice_through_passes: 0,
            practice_long_passes: 0,
            cursor_lock_timer: 0.0,
            l1_combo_used: false,
            ball_tuning,
        };

        if cfg.practice_mode {
            sim.setup_practice_drill(PracticeDrill::Dribble);
        } else if cfg.penalty_shootout_only {
            sim.start_penalty_shootout();
        } else {
            sim.setup_kickoff(0, true);
        }
        sim
    }

    pub fn setup_practice_drill(&mut self, drill: PracticeDrill) {
        self.practice_drill = drill;
        self.practice_reset_timer = 0.0;
        self.phase = MatchPhase::Playing;
        self.home_attack_dir = 1.0;
        self.cfg.offside_enabled = false;
        self.cfg.ai_home = false;
        self.charge_kind = ChargeKind::None;
        self.charge_val = 0.0;
        self.charge_dir = Vec2::ZERO;
        self.action_queue.clear();
        self.pending_shot = None;
        self.pass_receiver = None;
        self.pass_lead_pos = None;
        self.pass_target_hint = None;
        self.preview_pass_target = None;
        self.second_press_idx = None;
        self.aim_indicator_pos = None;
        self.gk_hold_timer = 0.0;
        self.practice_cones.clear();

        for p in &mut self.players {
            p.vel = Vec3::ZERO;
            p.has_ball = false;
            p.action = PlayerAction::Normal;
            p.action_timer = 0.0;
            p.kick_cd = 0.0;
            p.stamina = 1.0;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.dribble_intent = Vec3::ZERO;
            p.knock_on_timer = 0.0;
            p.dribble_kick_timer = 0.0;
            p.bump_cd = 0.0;
            p.active = true;
            p.red_card = true;
        }

        // 启用客队守门员 (11)
        self.players[11].red_card = false;
        self.players[11].pos = Vec3::new(PITCH_HALF_X - 2.0, 0.0, 0.0);
        self.players[11].facing = PI;

        // 启用主队 10 号作为核心操控球员
        self.players[10].red_card = false;
        self.players[10].facing = 0.0;

        match drill {
            PracticeDrill::Dribble => {
                self.players[10].pos = Vec3::new(-14.0, 0.0, 0.0);
                self.practice_cones.extend_from_slice(&[
                    Vec3::new(-6.0, 0.0, 3.6),
                    Vec3::new(0.0, 0.0, -3.6),
                    Vec3::new(6.0, 0.0, 3.6),
                    Vec3::new(12.0, 0.0, -3.6),
                    Vec3::new(18.0, 0.0, 3.6),
                    Vec3::new(24.0, 0.0, -3.6),
                ]);
            }
            PracticeDrill::ShortPass => {
                self.players[10].pos = Vec3::new(-2.0, 0.0, 0.0);
                for (idx, pos) in [
                    (8, Vec3::new(10.0, 0.0, -9.0)),
                    (9, Vec3::new(20.0, 0.0, 0.0)),
                    (7, Vec3::new(10.0, 0.0, 9.0)),
                ] {
                    self.players[idx].red_card = false;
                    self.players[idx].pos = pos;
                    self.players[idx].home_anchor = (pos.x / PITCH_HALF_X, pos.z / PITCH_HALF_Z);
                    self.players[idx].facing = PI;
                }
                // 加入一名客队抢球者：中路压迫传球线路、贴身抢断，得球后带开等玩家反抢
                self.players[PRACTICE_CHASER_IDX].red_card = false;
                self.players[PRACTICE_CHASER_IDX].pos = Vec3::new(8.0, 0.0, 0.0);
                self.players[PRACTICE_CHASER_IDX].facing = PI;
            }
            PracticeDrill::ThroughBall => {
                self.players[10].pos = Vec3::new(-4.0, 0.0, 0.0);
                for (idx, pos) in [
                    (9, Vec3::new(8.0, 0.0, -5.0)),
                    (7, Vec3::new(10.0, 0.0, 10.0)),
                ] {
                    self.players[idx].red_card = false;
                    self.players[idx].pos = pos;
                    self.players[idx].home_anchor = (pos.x / PITCH_HALF_X, pos.z / PITCH_HALF_Z);
                    self.players[idx].facing = 0.0;
                }
            }
            PracticeDrill::LongPass => {
                self.players[10].pos = Vec3::new(-12.0, 0.0, -14.0);
                for (idx, pos) in [
                    (7, Vec3::new(14.0, 0.0, 16.0)),
                    (9, Vec3::new(24.0, 0.0, -2.0)),
                ] {
                    self.players[idx].red_card = false;
                    self.players[idx].pos = pos;
                    self.players[idx].home_anchor = (pos.x / PITCH_HALF_X, pos.z / PITCH_HALF_Z);
                    self.players[idx].facing = PI;
                }
            }
            PracticeDrill::Shooting => {
                self.players[10].pos = Vec3::new(26.0, 0.0, 0.0);
            }
        }

        self.active_home = 10;
        self.players[10].has_ball = true;
        self.ball = Ball::default();
        self.ball.owner = Some(10);
        self.ball.pos = self.players[10].pos.add(Vec3::new(0.55, BALL_RADIUS, 0.0));
        self.ball.last_touch_team = 0;
        self.ball.last_touch_player = Some(10);
        self.push_banner(drill.label_zh(), drill.hint_zh(), [120, 235, 165], 2.0);
    }

    fn step_practice_ai(&mut self, dt: f32) {
        let diff = self.cfg.difficulty.skill();
        crate::ai::update_goalkeeper(self, 11, dt, diff);

        // 短传练习的客队抢球者：追球压迫 / 贴身抢断 / 抢下后带开
        if self.practice_drill == PracticeDrill::ShortPass
            && self.players[PRACTICE_CHASER_IDX].is_available()
        {
            self.step_practice_chaser(PRACTICE_CHASER_IDX, dt, diff);
        }

        let bp = self.ball.pos;
        let t_wave = self.frame_count as f32 * 0.03;
        for i in 1..11 {
            if !self.players[i].is_available() {
                continue;
            }
            self.players[i].stamina = 1.0;
            if i == self.active_home {
                continue;
            }
            if !matches!(
                self.players[i].action,
                PlayerAction::Normal | PlayerAction::Feint | PlayerAction::Trapping
            ) {
                continue;
            }
            let p_pos = self.players[i].pos;
            if self.pass_receiver == Some(i) && self.ball.owner.is_none() {
                let spr = self.players[i].move_speed_cap(true, false);
                let (ip, _t) = self.predict_ball_intercept(p_pos, spr);
                let delta = ip.sub(p_pos);
                if delta.xz_len() > 0.35 {
                    self.players[i].steer_with_inertia(delta, spr, dt, None);
                } else {
                    let look = bp.sub(p_pos);
                    let ang = if look.xz_len() > 0.2 {
                        Some(look.z.atan2(look.x))
                    } else {
                        None
                    };
                    self.players[i].steer_with_inertia(Vec3::ZERO, 0.0, dt, ang);
                }
            } else if self.practice_drill == PracticeDrill::ThroughBall {
                let lane_z = if i == 9 { -5.5 } else { 10.5 };
                let target_x = if p_pos.x > 42.0 {
                    (bp.x + 6.0).clamp(6.0, 28.0)
                } else {
                    (bp.x + 18.0).clamp(10.0, 44.0)
                };
                let target = Vec3::new(target_x, 0.0, lane_z);
                let delta = target.sub(p_pos);
                let dist = delta.xz_len();
                let spd = self.players[i].move_speed_cap(dist > 6.0, false) * 0.85;
                if dist > 0.6 {
                    self.players[i].steer_with_inertia(delta, spd, dt, None);
                } else {
                    let look = bp.sub(p_pos);
                    let ang = if look.xz_len() > 0.2 {
                        Some(look.z.atan2(look.x))
                    } else {
                        None
                    };
                    self.players[i].steer_with_inertia(Vec3::ZERO, 0.0, dt, ang);
                }
            } else {
                let base_x = self.players[i].home_anchor.0 * PITCH_HALF_X;
                let base_z = self.players[i].home_anchor.1 * PITCH_HALF_Z;
                let ph = i as f32 * 1.7;
                let target = Vec3::new(
                    base_x + (t_wave + ph).sin() * 1.4,
                    0.0,
                    base_z + (t_wave * 0.8 + ph).cos() * 1.2,
                );
                let delta = target.sub(p_pos);
                let dist = delta.xz_len();
                let look = bp.sub(p_pos);
                let look_ang = if look.xz_len() > 0.2 {
                    Some(look.z.atan2(look.x))
                } else {
                    None
                };
                if dist > 0.45 {
                    let spd = self.players[i].move_speed_cap(false, false) * 0.60;
                    self.players[i].steer_with_inertia(delta, spd, dt, look_ang);
                } else {
                    self.players[i].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_ang);
                }
            }
        }
    }

    /// 短传练习的客队抢球者：无球时追球/逼抢持球人并贴身抢断；抢下球后带开等玩家反抢。
    fn step_practice_chaser(&mut self, ci: usize, dt: f32, diff: f32) {
        self.players[ci].stamina = 1.0;
        if !matches!(
            self.players[ci].action,
            PlayerAction::Normal | PlayerAction::Feint | PlayerAction::Trapping
        ) {
            return;
        }
        let p_pos = self.players[ci].pos;
        let bp = self.ball.pos;
        let owner = self.ball.owner;

        if owner == Some(ci) {
            // 已抢下球：朝客队进攻方向（-X）慢带几步，不传不射，等玩家按住 ×/○ 逼抢反抢
            let dir = Vec3::new(-1.0, 0.0, (-p_pos.z * 0.10).clamp(-0.30, 0.30))
                .normalize_or(Vec3::new(-1.0, 0.0, 0.0));
            let target = Vec3::new(
                (p_pos.x + dir.x * 3.0).clamp(-PITCH_HALF_X + 4.0, PITCH_HALF_X - 4.0),
                0.0,
                (p_pos.z + dir.z * 3.0).clamp(-PITCH_HALF_Z + 3.0, PITCH_HALF_Z - 3.0),
            );
            let delta = target.sub(p_pos);
            let spd = self.players[ci].move_speed_cap(false, true) * 0.58;
            if delta.xz_len() > 0.4 {
                self.players[ci].steer_with_inertia(delta, spd, dt, None);
            } else {
                self.players[ci].steer_with_inertia(Vec3::ZERO, 0.0, dt, None);
            }
            return;
        }

        // 追球：有人持球则扑向持球人（预判一点跑动），无主球则奔向预测拦截点
        let target = if let Some(o) = owner {
            self.players[o].pos.add(self.players[o].vel.scale(0.10))
        } else {
            let spr = self.players[ci].move_speed_cap(true, false);
            self.predict_ball_intercept(p_pos, spr).0
        };
        let delta = target.sub(p_pos);
        let dist = delta.xz_len();
        let spd = self.players[ci].move_speed_cap(true, false) * (0.80 + 0.16 * diff);
        let look = bp.sub(p_pos);
        let look_ang = if look.xz_len() > 0.2 {
            Some(look.z.atan2(look.x))
        } else {
            None
        };
        if dist > 0.30 {
            self.players[ci].steer_with_inertia(delta, spd, dt, None);
        } else {
            self.players[ci].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_ang);
        }

        // 贴身抢断（attempt_standing_tackle 自带 0.45s 冷却，避免每帧判定）
        if self.players[ci].kick_cd <= 0.0 && p_pos.dist_xz(bp) < 0.86 {
            if let Some(o) = owner {
                if o / 11 == 0 && p_pos.dist_xz(self.players[o].pos) < 1.22 {
                    self.attempt_standing_tackle(ci);
                }
            }
        }
    }

    pub fn home_def(&self) -> &'static TeamDef {
        &TEAMS[self.cfg.home_team % TEAMS.len()]
    }

    pub fn away_def(&self) -> &'static TeamDef {
        &TEAMS[self.cfg.away_team % TEAMS.len()]
    }

    /// 某队当前进攻方向（+1 向 +X 球门进攻，-1 向 -X 球门进攻）。
    #[inline]
    pub fn attack_dir(&self, team: usize) -> f32 {
        if team == 0 {
            self.home_attack_dir
        } else {
            -self.home_attack_dir
        }
    }

    /// 某队防守的球门（位于其己方底线）。
    #[inline]
    pub fn own_goal_x(&self, team: usize) -> f32 {
        -self.attack_dir(team) * PITCH_HALF_X
    }

    /// 某队进攻的目标球门 X 坐标。
    #[inline]
    pub fn target_goal_x(&self, team: usize) -> f32 {
        self.attack_dir(team) * PITCH_HALF_X
    }

    /// 将左侧(-X)/右侧(+X)球门映射到对应的防守队伍 (0=home, 1=away)。
    #[allow(dead_code)]
    #[inline]
    pub fn goal_side_is_right(&self, attacking_team: usize) -> bool {
        self.attack_dir(attacking_team) > 0.0
    }

    /// 守门员是否已把球控制在手中（下蹲捡球 / 倒地抱球起身 / 站立抱球）。
    /// 此期间对方球员必须快速退出禁区且不得挡在门将面前。
    #[inline]
    pub fn gk_holding_ball(&self) -> Option<usize> {
        let o = self.ball.owner?;
        let p = &self.players[o];
        (p.role == PlayerRole::Gk
            && matches!(
                p.action,
                PlayerAction::GkHolding | PlayerAction::GkPickup | PlayerAction::GkDiveRecover
            ))
        .then_some(o)
    }

    /// 对方是否还有人滞留在门将防守的禁区附近（含 `margin` 米缓冲带，排除被罚下球员与门将）。
    /// 门将抱球后据此等待对手退出禁区再开球，避免把球直接发到堵在面前 / 禁区内的对手身上。
    #[inline]
    pub fn opponents_in_gk_box(&self, gk_team: usize, margin: f32) -> bool {
        let gx = self.own_goal_x(gk_team);
        let inw = self.attack_dir(gk_team);
        self.players.iter().any(|p| {
            let dx = (p.pos.x - gx) * inw;
            p.team != gk_team
                && p.is_available()
                && p.role != PlayerRole::Gk
                && dx > -1.0
                && dx < PENALTY_BOX_X + margin
                && p.pos.z.abs() < PENALTY_BOX_HALF_Z + margin
        })
    }

    /// 门将发球通道是否畅通：身前 8.5m、横向 ±3.2m 走廊及 2.2m 贴身范围内没有对方球员。
    #[inline]
    pub fn gk_release_lane_clear(&self, gk_idx: usize) -> bool {
        let gk = &self.players[gk_idx];
        let gk_pos = gk.pos;
        let inw = self.attack_dir(gk.team);
        !self.players.iter().any(|p| {
            if p.team == gk.team || !p.is_available() || p.role == PlayerRole::Gk {
                return false;
            }
            let ahead = (p.pos.x - gk_pos.x) * inw;
            let lateral = (p.pos.z - gk_pos.z).abs();
            (ahead > -0.4 && ahead < 8.5 && lateral < 3.2) || p.pos.dist_xz(gk_pos) < 2.2
        })
    }

    pub fn set_active_slots(&mut self, home_slots: &[usize], away_slots: &[usize]) {
        for p in &mut self.players {
            p.active = false;
            p.has_ball = false;
            p.vel = Vec3::ZERO;
            p.pos = Vec3::new(0.0, 0.0, 44.0);
        }
        for &slot in home_slots {
            if slot < 11 {
                self.players[slot].active = true;
            }
        }
        for &slot in away_slots {
            if slot < 11 {
                self.players[11 + slot].active = true;
            }
        }
        if let Some(o) = self.ball.owner {
            if !self.players[o].is_available() {
                self.ball.owner = None;
            }
        }
        if !self.players[self.active_home].is_available() {
            let next_home = (1..11)
                .rev()
                .find(|&i| self.players[i].is_available())
                .or_else(|| (0..11).find(|&i| self.players[i].is_available()))
                .unwrap_or(0);
            self.active_home = next_home;
        }
    }

    pub fn available_player_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.players
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.is_available().then_some(i))
    }

    #[inline]
    fn push_sfx(&mut self, sfx: Sfx) {
        if !self.cfg.fast_headless {
            self.sfx_queue.push(sfx);
        }
    }

    pub fn take_sfx(&mut self) -> Vec<Sfx> {
        std::mem::take(&mut self.sfx_queue)
    }

    pub fn push_banner(&mut self, title: impl Into<String>, subtitle: impl Into<String>, color: [u8; 3], dur: f32) {
        if self.cfg.fast_headless {
            return;
        }
        self.banner = Some(Banner {
            title: title.into(),
            subtitle: subtitle.into(),
            color,
            timer: dur,
            duration: dur.max(0.1),
        });
    }

    pub fn apply_formation(&mut self, team: usize, form: Formation) {
        if team == 0 {
            self.cfg.home_formation = form;
        } else {
            self.cfg.away_formation = form;
        }
        let anchors = form.anchors();
        for slot in 0..11 {
            let p = &mut self.players[team * 11 + slot];
            p.home_anchor = (anchors[slot].0, anchors[slot].1);
            p.role = anchors[slot].2;
        }
    }

    pub fn setup_kickoff(&mut self, kicking_team: usize, show_banner: bool) {
        self.phase = MatchPhase::KickOff;
        self.phase_timer = if show_banner { 1.35 } else { 0.75 };
        self.set_piece_team = kicking_team;
        self.last_set_piece = SetPieceKind::KickOff;
        self.charge_kind = ChargeKind::None;
        self.charge_val = 0.0;
        self.charge_dir = Vec2::ZERO;
        self.action_queue.clear();
        self.gk_hold_timer = 0.0;
        self.second_press_idx = None;
        self.pass_receiver = None;
        self.pass_lead_pos = None;
        self.pass_target_hint = None;
        self.pending_shot = None;
        self.aim_indicator_pos = None;

        self.ball = Ball::default();
        self.ball.last_touch_team = kicking_team;

        for i in 0..22 {
            let team = i / 11;
            let slot = i % 11;
            let dir = self.attack_dir(team);
            let p = &mut self.players[i];
            p.vel = Vec3::ZERO;
            p.has_ball = false;
            p.action = PlayerAction::Normal;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.ai_cached_target = Vec3::ZERO;
            p.action_timer = 0.0;
            p.kick_cd = 0.0;
            p.one_two_sprint = 0.0;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.ai_cached_target = Vec3::ZERO;
            p.facing = if dir > 0.0 { 0.0 } else { PI };

            if !p.is_available() {
                p.pos = Vec3::new(0.0, 0.0, 44.0);
                continue;
            }
            if slot == 0 {
                p.pos = Vec3::new(-dir * (PITCH_HALF_X - 2.0), 0.0, 0.0);
            } else {
                // 所有非开球球员严格在己方半场
                let raw_x = (p.home_anchor.0 - 0.16).clamp(-0.92, -0.08);
                let mut x = raw_x * PITCH_HALF_X * dir;
                let mut z = p.home_anchor.1 * (PITCH_HALF_Z - 4.0) * dir;
                // 开球队两名前锋站在中圈开球位置
                if team == kicking_team && slot == 10 {
                    x = -dir * 0.7;
                    z = 0.0;
                } else if team == kicking_team && slot == 9 {
                    x = -dir * 1.4;
                    z = dir * 2.2;
                } else if team != kicking_team && (x * x + z * z).sqrt() < 10.5 {
                    x = -dir * 11.2;
                }
                p.pos = Vec3::new(x, 0.0, z);
            }
        }
        let taker_base = kicking_team * 11;
        let taker = if self.players[taker_base + 10].is_available() {
            taker_base + 10
        } else {
            (1..11)
                .rev()
                .map(|s| taker_base + s)
                .find(|&i| self.players[i].is_available())
                .or_else(|| (0..11).map(|s| taker_base + s).find(|&i| self.players[i].is_available()))
                .unwrap_or(taker_base)
        };
        let taker_dir = self.attack_dir(kicking_team);
        if taker % 11 != 10 && taker % 11 != 0 && self.players[taker].is_available() {
            self.players[taker].pos = Vec3::new(-taker_dir * 0.7, 0.0, 0.0);
        }
        self.set_piece_taker = taker;
        self.players[self.set_piece_taker].action = PlayerAction::SetPiece;
        if kicking_team == 0 {
            self.active_home = taker;
        } else if !self.players[self.active_home].is_available() {
            self.active_home = (1..11)
                .rev()
                .find(|&i| self.players[i].is_available())
                .or_else(|| (0..11).find(|&i| self.players[i].is_available()))
                .unwrap_or(0);
        }
        self.ref_pos = Vec3::new(-2.0, 0.0, 12.0);
        self.ref_facing = -FRAC_PI_2;
        if show_banner {
            let label = match self.half {
                1 => "上半场开球",
                2 => "下半场开球",
                3 => "加时赛上半场",
                _ => "加时赛下半场",
            };
            self.push_banner(label, "KICK OFF", [255, 224, 96], 1.5);
        }
    }

    pub fn start_penalty_shootout(&mut self) {
        self.phase = MatchPhase::PenaltyShootout;
        self.score = [0, 0];
        self.shootout = Some(ShootoutState {
            active_team: 0,
            round: 0,
            home_results: Vec::new(),
            away_results: Vec::new(),
            kicker_idx: 10,
            keeper_idx: 11,
            aim_z: 0.0,
            charge: 0.0,
            kicking: false,
            wait_timer: 0.0,
            result_banner: None,
        });
        self.setup_shootout_kick();
        self.push_banner("点球大战", "PENALTY SHOOTOUT", [255, 212, 64], 2.0);
        self.push_sfx(Sfx::WhistleShort);
    }

    fn setup_shootout_kick(&mut self) {
        let Some(so) = self.shootout.as_mut() else {
            return;
        };
        let team = so.active_team;
        let opp = 1 - team;
        let dir = 1.0f32; // 点球大战统一面向 +X 球门
        self.home_attack_dir = if team == 0 { 1.0 } else { -1.0 };
        let kicker_slot = 10 - (so.round as usize % 10);
        so.kicker_idx = team * 11 + kicker_slot;
        so.keeper_idx = opp * 11;
        so.aim_z = 0.0;
        so.charge = 0.0;
        so.kicking = false;
        so.wait_timer = 0.0;
        so.result_banner = None;

        for i in 0..22 {
            let p = &mut self.players[i];
            p.vel = Vec3::ZERO;
            p.has_ball = false;
            p.action = PlayerAction::Normal;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.ai_cached_target = Vec3::ZERO;
            p.action_timer = 0.0;
            p.kick_cd = 0.0;
            if i == so.kicker_idx {
                p.pos = Vec3::new(PENALTY_SPOT_X - 3.6, 0.0, 0.0);
                p.facing = 0.0;
                p.action = PlayerAction::SetPiece;
            } else if i == so.keeper_idx {
                p.pos = Vec3::new(PITCH_HALF_X - 0.35, 0.0, 0.0);
                p.facing = PI;
            } else {
                // 其他球员在中圈列队观看
                let row = (i % 11) as f32;
                let side = if i / 11 == 0 { -1.0 } else { 1.0 };
                p.pos = Vec3::new(-4.0, 0.0, side * (4.0 + row * 1.4));
                p.facing = 0.0;
            }
        }
        self.ball = Ball::default();
        self.ball.pos = Vec3::new(PENALTY_SPOT_X, BALL_RADIUS, 0.0);
        self.ball.last_touch_team = team;
        self.set_piece_team = team;
        self.set_piece_pos = self.ball.pos;
        self.set_piece_taker = so.kicker_idx;
        self.active_home = if team == 0 { so.kicker_idx } else { 0 };
        let _ = dir;
        self.ref_pos = Vec3::new(PENALTY_SPOT_X - 3.0, 0.0, 12.0);
        self.ref_facing = -1.2;
        self.net_ripple_amp = 0.0;
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let proj = perspective(self.camera.fov_deg.to_radians(), aspect, 0.4, 240.0);
        let view = look_at(self.camera.eye, self.camera.target, Vec3::Y);
        mat4_mul(proj, view)
    }

    /// 固定步长主更新（推荐 dt = 1.0 / 60.0）。
    pub fn step(&mut self, dt: f32, input: &FrameInput) {
        self.step_with_hook(dt, input, |_, _| {});
    }

    /// 带外场控制回调的固定步长更新：在 `MatchPhase::Playing` 期间、AI 更新之前触发 `hook`。
    pub fn step_with_hook<F>(&mut self, dt: f32, input: &FrameInput, hook: F)
    where
        F: FnMut(&mut MatchSim, f32),
    {
        self.frame_count = self.frame_count.wrapping_add(1);
        self.post_hit_cd = (self.post_hit_cd - dt).max(0.0);

        if !self.cfg.fast_headless {
            self.corner_flag_phase += dt * 2.8;

            // 更新横幅
            if let Some(b) = &mut self.banner {
                b.timer -= dt;
                if b.timer <= 0.0 {
                    self.banner = None;
                }
            }

            // 球网波纹衰减
            if self.net_ripple_amp > 0.001 {
                self.net_ripple_time += dt;
                self.net_ripple_amp *= (-dt * 2.4).exp();
            } else {
                self.net_ripple_amp = 0.0;
                self.net_ripple_team = None;
            }
        }

        // 视角切换
        if input.select.pressed && !self.title_demo {
            self.camera.mode = self.camera.mode.next();
            self.push_sfx(Sfx::MenuMove);
            self.push_banner("视角切换", self.camera.mode.label_zh(), [140, 210, 255], 1.1);
        }

        // 攻守心态切换 (L2) 或练习模式切换训练项目 + L1 点按重置球位
        if self.cfg.practice_mode && !self.title_demo {
            if input.tactics.pressed {
                let next = self.practice_drill.next();
                self.setup_practice_drill(next);
                self.push_sfx(Sfx::MenuMove);
            }
            if input.switch.pressed {
                self.l1_combo_used = false;
            }
            if input.switch.held
                && (input.shoot.pressed
                    || input.through.pressed
                    || input.pass.pressed
                    || input.long_pass.pressed)
            {
                self.l1_combo_used = true;
            }
            if input.switch.released && !self.l1_combo_used {
                self.setup_practice_drill(self.practice_drill);
                self.push_sfx(Sfx::MenuMove);
            }
        } else if input.tactics.pressed && !self.title_demo && !self.cfg.ai_home {
            self.home_mentality = self.home_mentality.cycle();
            self.push_sfx(Sfx::MenuMove);
            self.push_banner("战术心态", self.home_mentality.label_zh(), [255, 224, 120], 1.0);
        }

        // 氛围热度随球距球门接近度变化
        if !self.cfg.fast_headless {
            let goal_prox = (self.ball.pos.x.abs() / PITCH_HALF_X).clamp(0.0, 1.0);
            let base_exc = 0.14 + goal_prox * 0.28 + if self.ball.was_shot { 0.35 } else { 0.0 };
            self.crowd_excitement = lerp(self.crowd_excitement, base_exc.clamp(0.1, 1.0), dt * 2.5);
        }

        if self.phase != MatchPhase::Playing {
            self.action_queue.clear();
            self.charge_dir = Vec2::ZERO;
        }

        match self.phase {
            MatchPhase::Replay => {
                self.step_replay(dt, input);
            }
            MatchPhase::GoalScored => {
                self.phase_timer -= dt;
                self.step_ball_physics(dt, true);
                self.step_celebration(dt);
                self.step_referee(dt);
                if self.phase_timer <= 0.0
                    || (!self.title_demo && !self.cfg.auto_play && (input.pass.pressed || input.start.pressed))
                {
                    if !self.cfg.fast_headless
                        && !self.cfg.skip_replays
                        && self.replay_buf.len() > 60
                        && !self.title_demo
                    {
                        self.phase = MatchPhase::Replay;
                        self.replay_active = true;
                        self.replay_cursor = 0.0;
                        self.push_banner("REPLAY", "精彩回放 · 按 ×/Start 跳过", [255, 220, 80], 5.5);
                    } else {
                        self.setup_kickoff(1 - self.replay_goal_team, false);
                        self.push_sfx(Sfx::WhistleShort);
                    }
                }
            }
            MatchPhase::HalfTime => {
                self.phase_timer -= dt;
                if self.title_demo || self.cfg.auto_play {
                    if self.phase_timer <= 0.0 {
                        self.advance_from_halftime();
                    }
                } else if input.pass.pressed || input.start.pressed {
                    self.advance_from_halftime();
                }
            }
            MatchPhase::ExtraTimeBreak => {
                self.phase_timer -= dt;
                if input.pass.pressed
                    || input.start.pressed
                    || (self.title_demo || self.cfg.auto_play) && self.phase_timer <= 0.0
                {
                    self.advance_from_et_break();
                }
            }
            MatchPhase::FullTime => {
                // 等待 UI 处理
            }
            MatchPhase::PenaltyShootout => {
                self.step_shootout(dt, input);
            }
            MatchPhase::KickOff => {
                self.step_kickoff_wait(dt, input);
            }
            MatchPhase::ThrowIn
            | MatchPhase::CornerKick
            | MatchPhase::GoalKick
            | MatchPhase::FreeKick
            | MatchPhase::PenaltyKick => {
                self.step_set_piece(dt, input);
            }
            MatchPhase::Offside => {
                self.phase_timer -= dt;
                self.step_ball_physics(dt, true);
                if self.phase_timer <= 0.0 {
                    let opp = 1 - self.set_piece_team;
                    self.start_free_kick(opp, self.set_piece_pos);
                }
            }
            MatchPhase::Playing => {
                self.step_playing_with_hook(dt, input, hook);
            }
        }

        if !self.cfg.fast_headless {
            self.update_camera(dt);
        }
    }

    /// 双频步进接口：执行 `substeps`（默认 `cfg.decision_interval`，钳位至 `1..=12`）个固定 60Hz 物理帧，
    /// 每帧在 AI 更新前调用 `apply_substep(sim, substep_idx, FIXED_DT)`，提前结束时（如 `FullTime`）返回。
    pub fn step_decision<F>(
        &mut self,
        substeps: Option<u32>,
        input: &FrameInput,
        mut apply_substep: F,
    ) -> StepSummary
    where
        F: FnMut(&mut MatchSim, u32, f32),
    {
        let n = substeps.unwrap_or(self.cfg.decision_interval).clamp(1, 12);
        let start_score = self.score;
        let mut executed = 0u32;
        for k in 0..n {
            self.step_with_hook(FIXED_DT, input, |sim, dt| apply_substep(sim, k, dt));
            executed += 1;
            if self.phase == MatchPhase::FullTime {
                break;
            }
        }
        StepSummary {
            substeps: executed,
            score_delta: [
                self.score[0].saturating_sub(start_score[0]),
                self.score[1].saturating_sub(start_score[1]),
            ],
            phase: self.phase,
            frame_count: self.frame_count,
            match_ended: self.phase == MatchPhase::FullTime,
        }
    }

    fn advance_from_halftime(&mut self) {
        self.half = 2;
        self.home_attack_dir = -self.home_attack_dir;
        self.match_clock_secs = 45.0 * 60.0;
        self.stoppage_secs = 0.0;
        // 中场体能恢复
        for p in &mut self.players {
            p.stamina = (p.stamina + 0.34).min(1.0);
        }
        self.kickoff_team = 1 - self.kickoff_team;
        self.setup_kickoff(self.kickoff_team, true);
        self.push_sfx(Sfx::WhistleShort);
    }

    fn advance_from_et_break(&mut self) {
        self.half = 4;
        self.home_attack_dir = -self.home_attack_dir;
        self.match_clock_secs = 105.0 * 60.0;
        self.stoppage_secs = 0.0;
        for p in &mut self.players {
            p.stamina = (p.stamina + 0.14).min(1.0);
        }
        self.setup_kickoff(1 - self.kickoff_team, true);
        self.push_sfx(Sfx::WhistleShort);
    }

    fn step_replay(&mut self, dt: f32, input: &FrameInput) {
        self.replay_cursor += dt * 60.0 * 0.56; // 0.56x 慢动作回放
        let idx = self.replay_cursor as usize;
        if idx >= self.replay_buf.len() || input.pass.pressed || input.start.pressed {
            self.replay_active = false;
            self.banner = None;
            self.setup_kickoff(1 - self.replay_goal_team, false);
            self.push_sfx(Sfx::WhistleShort);
            return;
        }
        let rf = &self.replay_buf[idx];
        self.ball.pos = rf.ball_pos;
        self.ball.rot = rf.ball_rot;
        for i in 0..22 {
            let p = &mut self.players[i];
            p.pos = rf.players[i].pos;
            p.facing = rf.players[i].facing;
            p.action = rf.players[i].action;
            p.anim_phase = rf.players[i].anim_phase;
            p.anim_speed = rf.players[i].anim_speed;
            p.dive_dir = rf.players[i].dive_dir;
            p.action_timer = rf.players[i].action_timer;
            p.lean_pitch = rf.players[i].lean_pitch;
            p.lean_roll = rf.players[i].lean_roll;
            p.shot_windup_frac = rf.players[i].shot_windup_frac;
            p.trap_high = rf.players[i].trap_high;
            p.dribble_kick_timer = rf.players[i].dribble_kick_timer;
        }
        self.ref_pos = rf.ref_pos;
        self.ref_facing = rf.ref_facing;
        self.ref_speed = rf.ref_speed;
        self.net_ripple_team = rf.net_ripple_team;
        self.net_ripple_pos = rf.net_ripple_pos;
        self.net_ripple_amp = rf.net_ripple_amp;
        self.net_ripple_time = rf.net_ripple_time;
    }

    /// 双频步进便利接口：按 `cfg.decision_interval` 执行并由 `action_exec::apply_semantic_actions` 应用语义动作。
    pub fn step_semantic_decision(
        &mut self,
        actions: &[crate::action_exec::SemanticAction; 22],
        input: &FrameInput,
    ) -> StepSummary {
        self.step_decision(None, input, |sim, k, dt| {
            crate::action_exec::apply_semantic_actions(sim, actions, k, dt);
        })
    }

    fn record_replay_frame(&mut self) {
        if self.cfg.fast_headless || self.cfg.skip_replays {
            return;
        }
        let mut arr = [ReplayPlayer {
            pos: Vec3::ZERO,
            facing: 0.0,
            action: PlayerAction::Normal,
            anim_phase: 0.0,
            anim_speed: 0.0,
            dive_dir: 0.0,
            action_timer: 0.0,
            lean_pitch: 0.0,
            lean_roll: 0.0,
            shot_windup_frac: 0.0,
            trap_high: false,
            dribble_kick_timer: 0.0,
        }; 22];
        for (i, p) in self.players.iter().enumerate() {
            arr[i] = ReplayPlayer {
                pos: p.pos,
                facing: p.facing,
                action: p.action,
                anim_phase: p.anim_phase,
                anim_speed: p.anim_speed,
                dive_dir: p.dive_dir,
                action_timer: p.action_timer,
                lean_pitch: p.lean_pitch,
                lean_roll: p.lean_roll,
                shot_windup_frac: p.shot_windup_frac,
                trap_high: p.trap_high,
                dribble_kick_timer: p.dribble_kick_timer,
            };
        }
        if self.replay_buf.len() >= MAX_REPLAY_FRAMES {
            self.replay_buf.pop_front();
        }
        self.replay_buf.push_back(ReplayFrame {
            ball_pos: self.ball.pos,
            ball_rot: self.ball.rot,
            players: arr,
            ref_pos: self.ref_pos,
            ref_facing: self.ref_facing,
            ref_speed: self.ref_speed,
            net_ripple_team: self.net_ripple_team,
            net_ripple_pos: self.net_ripple_pos,
            net_ripple_amp: self.net_ripple_amp,
            net_ripple_time: self.net_ripple_time,
        });
    }

    fn step_celebration(&mut self, dt: f32) {
        let scorer = self.last_scorer.unwrap_or(10);
        let s_pos = self.players[scorer].pos;
        for i in 0..22 {
            let p = &mut self.players[i];
            if !p.is_available() {
                continue;
            }
            if p.team == self.replay_goal_team {
                p.action = PlayerAction::Celebrating;
                p.anim_phase += dt * 7.5;
                if i == scorer {
                    // 进球者冲向角旗区庆祝
                    let target = Vec3::new(p.pos.x.signum() * 36.0, 0.0, 22.0);
                    let dir = target.sub(p.pos).normalize_or_zero();
                    p.pos = p.pos.add(dir.scale(dt * 4.5));
                    p.pos.x = p.pos.x.clamp(-PITCH_HALF_X + 2.0, PITCH_HALF_X - 2.0);
                    p.pos.z = p.pos.z.clamp(-PITCH_HALF_Z + 2.0, PITCH_HALF_Z - 2.0);
                    p.anim_speed = 4.5;
                    if dir.xz_len() > 0.1 {
                        p.facing = lerp_angle(p.facing, dir.z.atan2(dir.x), dt * 6.0);
                    }
                } else if p.pos.dist_xz(s_pos) > 3.2 && p.slot != 0 {
                    let dir = s_pos.sub(p.pos).normalize_or_zero();
                    p.pos = p.pos.add(dir.scale(dt * 3.8));
                    p.anim_speed = 3.8;
                    p.facing = lerp_angle(p.facing, dir.z.atan2(dir.x), dt * 6.0);
                } else {
                    p.anim_speed = lerp(p.anim_speed, 0.0, (dt * 8.0).min(1.0));
                }
            } else {
                p.vel = Vec3::ZERO;
                p.anim_speed = lerp(p.anim_speed, 0.0, (dt * 8.0).min(1.0));
                p.action = PlayerAction::Normal;
            }
        }
    }

    fn step_kickoff_wait(&mut self, dt: f32, input: &FrameInput) {
        self.phase_timer -= dt;
        let human_kick = self.set_piece_team == 0
            && !self.cfg.ai_home
            && (input.pass.pressed || input.shoot.pressed || input.through.pressed || input.move_vec.len() > 0.4);
        if human_kick || self.phase_timer <= 0.0 {
            let taker = self.set_piece_taker;
            let mate = self.find_best_pass_target(taker, Vec2::new(-self.attack_dir(self.set_piece_team), 0.1), false);
            self.phase = MatchPhase::Playing;
            self.push_sfx(Sfx::WhistleShort);
            if let Some(m_idx) = mate {
                let to_m = self.players[m_idx].pos.sub(self.ball.pos).normalize_or(Vec3::new(-self.attack_dir(self.set_piece_team), 0.0, 0.0));
                self.kick_ball(taker, to_m.scale(17.0), Vec3::ZERO, false, false);
                self.assign_pass_receiver(self.set_piece_team, taker, Some(m_idx));
            } else {
                self.ball.owner = Some(taker);
                self.players[taker].has_ball = true;
            }
            self.players[taker].action = PlayerAction::Kicking;
            self.players[taker].action_timer = 0.25;
        }
    }

    fn step_set_piece(&mut self, dt: f32, input: &FrameInput) {
        self.phase_timer -= dt;
        let team = self.set_piece_team;
        let taker = self.set_piece_taker;
        let is_human = team == 0 && !self.cfg.ai_home;
        let dir = self.attack_dir(team);
        let is_throw_in = self.phase == MatchPhase::ThrowIn;
        let throw_side = if self.set_piece_pos.z >= 0.0 { 1.0 } else { -1.0 };
        let throw_inbound = -throw_side;

        if is_throw_in {
            crate::ai::update_throw_in_ai(self, dt);
            self.step_players(dt);
            // 界外球发球人双脚固定在边线外持球等待，防止被碰撞推离
            self.players[taker].pos = Vec3::new(
                self.set_piece_pos.x,
                0.0,
                throw_side * (PITCH_HALF_Z + 0.45),
            );
            self.players[taker].vel = Vec3::ZERO;
            self.players[taker].action = PlayerAction::ThrowInHold;
            self.players[taker].action_timer = 0.0;
            // FIFA 第 15 条：对方球员距发球点须至少 2m
            let opp = 1 - team;
            let tp = self.set_piece_pos;
            for s in 0..11 {
                let j = opp * 11 + s;
                if !self.players[j].is_available() {
                    continue;
                }
                let d = self.players[j].pos.dist_xz(tp);
                if d < 2.15 {
                    let away = self.players[j]
                        .pos
                        .sub(tp)
                        .normalize_or(Vec3::new(0.0, 0.0, throw_inbound));
                    let mut p = tp.add(away.scale(2.25));
                    p.x = p.x.clamp(-PITCH_HALF_X + 1.2, PITCH_HALF_X - 1.2);
                    p.z = p.z.clamp(-PITCH_HALF_Z + 1.2, PITCH_HALF_Z - 1.2);
                    p.y = 0.0;
                    self.players[j].pos = p;
                }
            }
            self.step_referee(dt);
        }

        if is_human && self.phase != MatchPhase::GoalKick {
            // 玩家调整方向与蓄力
            let aim_turn = input.move_vec.x * dt * 1.45;
            if self.phase == MatchPhase::PenaltyKick {
                self.set_piece_aim = (self.set_piece_aim + input.move_vec.y * dt * 2.4).clamp(-1.0, 1.0);
                self.aim_indicator_pos = Some(Vec3::new(
                    self.target_goal_x(team),
                    0.9,
                    self.set_piece_aim * (GOAL_HALF_Z - 0.35),
                ));
            } else if is_throw_in {
                let inbound_ang = throw_inbound.atan2(0.0);
                if input.move_vec.len() > 0.25 {
                    if input.move_vec.y * throw_inbound > 0.0 {
                        let desired = input.move_vec.y.atan2(input.move_vec.x);
                        self.set_piece_aim = lerp_angle(self.set_piece_aim, desired, (dt * 7.5).min(1.0));
                    } else {
                        self.set_piece_aim += aim_turn;
                    }
                }
                let off = wrap_angle(self.set_piece_aim - inbound_ang).clamp(-1.36, 1.36);
                self.set_piece_aim = inbound_ang + off;
                let fwd = Vec3::new(self.set_piece_aim.cos(), 0.0, self.set_piece_aim.sin());
                self.players[taker].facing = self.set_piece_aim;
                let tp = self.players[taker].pos;
                self.ball.pos = Vec3::new(tp.x + fwd.x * 0.14, 1.88, tp.z + fwd.z * 0.14);
                self.aim_indicator_pos = Some(self.set_piece_pos.add(fwd.scale(14.0)));
                self.preview_pass_target = if self.cfg.pass_mode != PassMode::Manual {
                    crate::ai::select_best_throw_in_target(self, team, taker, Some(fwd))
                } else {
                    None
                };
            } else {
                self.set_piece_aim += aim_turn;
                let fwd = Vec3::new(self.set_piece_aim.cos(), 0.0, self.set_piece_aim.sin());
                self.players[taker].facing = self.set_piece_aim;
                self.aim_indicator_pos = Some(self.ball.pos.add(fwd.scale(14.0)));
            }

            let hold_throw = is_throw_in && input.through.held;
            if input.shoot.held || input.long_pass.held || input.pass.held || hold_throw {
                self.charge_val = (self.charge_val + dt * 1.25).clamp(0.0, 1.0);
                self.charge_kind = if input.shoot.held {
                    ChargeKind::Shoot
                } else if input.long_pass.held {
                    ChargeKind::LongPass
                } else if hold_throw {
                    ChargeKind::Through
                } else {
                    ChargeKind::Pass
                };
            }

            let fire = input.shoot.released
                || input.long_pass.released
                || input.pass.released
                || (is_throw_in && input.through.released);
            if fire {
                let pwr = self.charge_val.max(0.28);
                self.execute_set_piece(taker, pwr, input.shoot.released, input.long_pass.released);
                self.charge_kind = ChargeKind::None;
                self.charge_val = 0.0;
                self.aim_indicator_pos = None;
                self.preview_pass_target = None;
                return;
            }
        } else if self.phase_timer <= 0.0 {
            let mut pwr = match self.phase {
                MatchPhase::PenaltyKick => self.rng.range(0.55, 0.85),
                MatchPhase::CornerKick => self.rng.range(0.62, 0.86),
                MatchPhase::FreeKick => self.rng.range(0.52, 0.82),
                MatchPhase::GoalKick => self.rng.range(0.55, 0.88),
                _ => 0.45,
            };
            if self.phase == MatchPhase::PenaltyKick {
                self.set_piece_aim = self.rng.range(-0.82, 0.82);
            } else if self.phase == MatchPhase::FreeKick {
                let gx = self.target_goal_x(team);
                let dist = (gx - self.ball.pos.x).abs();
                if dist < 30.0 {
                    let gz = self.rng.range(-GOAL_HALF_Z * 0.72, GOAL_HALF_Z * 0.72);
                    self.set_piece_aim = (gz - self.ball.pos.z).atan2(gx - self.ball.pos.x);
                } else {
                    self.set_piece_aim = self.rng.range(-0.5, 0.5) + if dir < 0.0 { PI } else { 0.0 };
                }
            } else if is_throw_in {
                if let Some(ti) = crate::ai::select_best_throw_in_target(self, team, taker, None) {
                    let to_t = self.players[ti].pos.sub(self.set_piece_pos);
                    let dist = to_t.xz_len();
                    if dist > 0.5 {
                        self.set_piece_aim = to_t.z.atan2(to_t.x);
                    }
                    pwr = ((dist - 5.0) / 18.0).clamp(0.24, 0.90);
                }
            }
            self.execute_set_piece(
                taker,
                pwr,
                self.phase == MatchPhase::PenaltyKick || (self.phase == MatchPhase::FreeKick && (self.target_goal_x(team) - self.ball.pos.x).abs() < 30.0),
                matches!(self.phase, MatchPhase::CornerKick | MatchPhase::GoalKick),
            );
            self.preview_pass_target = None;
            return;
        } else if is_throw_in {
            if let Some(ti) = crate::ai::select_best_throw_in_target(self, team, taker, None) {
                let to_t = self.players[ti].pos.sub(self.set_piece_pos);
                if to_t.xz_len() > 0.5 {
                    let desired = to_t.z.atan2(to_t.x);
                    self.set_piece_aim = lerp_angle(self.set_piece_aim, desired, (dt * 5.0).min(1.0));
                }
            }
            let fwd = Vec3::new(self.set_piece_aim.cos(), 0.0, self.set_piece_aim.sin());
            self.players[taker].facing = self.set_piece_aim;
            let tp = self.players[taker].pos;
            self.ball.pos = Vec3::new(tp.x + fwd.x * 0.14, 1.88, tp.z + fwd.z * 0.14);
        }
        // 自动超时防卡死
        if self.phase_timer < -6.0 {
            let mut pwr = 0.5;
            if is_throw_in {
                if let Some(ti) = crate::ai::select_best_throw_in_target(self, team, taker, None) {
                    let to_t = self.players[ti].pos.sub(self.set_piece_pos);
                    let dist = to_t.xz_len();
                    if dist > 0.5 {
                        self.set_piece_aim = to_t.z.atan2(to_t.x);
                    }
                    pwr = ((dist - 5.0) / 18.0).clamp(0.24, 0.90);
                }
            }
            self.execute_set_piece(taker, pwr, self.phase == MatchPhase::PenaltyKick, self.phase == MatchPhase::CornerKick);
            self.preview_pass_target = None;
        }
    }

    fn execute_set_piece(&mut self, taker: usize, power: f32, is_shot: bool, is_loft: bool) {
        let team = self.players[taker].team;
        let phase = self.phase;
        self.phase = MatchPhase::Playing;
        self.ball.owner = None;
        self.players[taker].has_ball = false;
        self.players[taker].action = PlayerAction::Kicking;
        self.players[taker].action_timer = 0.34;
        self.push_sfx(Sfx::WhistleShort);

        match phase {
            MatchPhase::PenaltyKick => {
                let gx = self.target_goal_x(team);
                let gz = self.set_piece_aim * (GOAL_HALF_Z - 0.32);
                let gy = (0.35 + power * 1.95).clamp(0.3, GOAL_HEIGHT + 0.5);
                let dx = gx - self.ball.pos.x;
                let dz = gz - self.ball.pos.z;
                let speed = 29.0 + power * 13.5;
                let dist = (dx * dx + dz * dz).sqrt().max(1.0);
                let vx = dx / dist * speed;
                let vz = dz / dist * speed;
                let t = dist / speed;
                let vy = (gy - self.ball.pos.y + 0.5 * GRAVITY * t * t) / t.max(0.15);
                self.kick_ball(taker, Vec3::new(vx, vy.clamp(0.5, 11.0), vz), Vec3::new(0.0, self.set_piece_aim * 5.0, 0.0), true, true);
                self.stats[team].shots += 1;
                // 守门员预判扑救
                let gk = (1 - team) * 11;
                let dive_side = if self.rng.f32() < 0.58 {
                    self.set_piece_aim.signum()
                } else {
                    -self.set_piece_aim.signum()
                };
                self.players[gk].action = PlayerAction::GkDiving;
                self.players[gk].action_timer = 0.68;
                self.players[gk].dive_dir = dive_side;
                self.players[gk].vel = Vec3::new(0.0, 2.2, dive_side * (5.2 + self.players[gk].gk * 2.4));
            }
            MatchPhase::FreeKick => {
                let fwd = Vec3::new(self.set_piece_aim.cos(), 0.0, self.set_piece_aim.sin());
                if is_shot {
                    let speed = 26.0 + power * 14.5;
                    let vy = 4.6 + power * 5.4;
                    let spin_y = if self.set_piece_pos.z >= 0.0 { 9.5 } else { -9.5 };
                    self.kick_ball(taker, fwd.scale(speed).add(Vec3::new(0.0, vy, 0.0)), Vec3::new(0.0, spin_y, 0.0), true, true);
                    self.stats[team].shots += 1;
                } else if is_loft {
                    let speed = 20.0 + power * 14.0;
                    self.kick_ball(taker, fwd.scale(speed).add(Vec3::new(0.0, 6.4 + power * 4.8, 0.0)), Vec3::ZERO, false, false);
                    self.ball.pass_team = Some(team);
                    self.assign_pass_receiver(team, taker, None);
                } else {
                    let speed = 16.5 + power * 11.0;
                    self.kick_ball(taker, fwd.scale(speed), Vec3::ZERO, false, false);
                    self.ball.pass_team = Some(team);
                    self.assign_pass_receiver(team, taker, None);
                }
            }
            MatchPhase::CornerKick => {
                // 弧线吊向点球点/小禁区前
                let gx = self.target_goal_x(team) - self.attack_dir(team) * 7.5;
                let gz = self.rng.range(-5.5, 5.5);
                let to_box = Vec3::new(gx - self.ball.pos.x, 0.0, gz - self.ball.pos.z).normalize_or_zero();
                let speed = 20.0 + power * 9.5;
                let spin_y = self.ball.pos.z.signum() * 7.0;
                self.kick_ball(taker, to_box.scale(speed).add(Vec3::new(0.0, 7.4 + power * 3.0, 0.0)), Vec3::new(0.0, spin_y, 0.0), false, false);
                self.ball.pass_team = Some(team);
                self.assign_pass_receiver(team, taker, None);
            }
            MatchPhase::GoalKick => {
                let atk = self.attack_dir(team);
                let pref = self.find_best_gk_target(team, true);
                let target_pos = pref
                    .map(|i| self.players[i].pos)
                    .unwrap_or_else(|| Vec3::new(self.ball.pos.x + atk * 36.0, 0.0, self.rng.range(-12.0, 12.0)));
                let to_t = target_pos.sub(self.ball.pos);
                let dist = to_t.xz_len().max(12.0);
                let dir = to_t.normalize_or(Vec3::new(atk, 0.0, 0.0));
                    let speed = (dist * 0.62 + 12.0).clamp(22.0, 34.0);
                    let vy = (6.8 + power * 3.8).clamp(6.2, 10.2);
                    self.kick_ball(taker, Vec3::new(dir.x * speed, vy, dir.z * speed), Vec3::ZERO, false, true);
                    self.players[taker].action_timer = 0.42;
                    self.players[taker].kick_cd = 0.70;
                    self.ball.pass_team = Some(team);
                    self.assign_pass_receiver(team, taker, pref);
            }
            MatchPhase::ThrowIn => {
                let is_human = team == 0 && !self.cfg.ai_home;
                let mode = if is_human { self.cfg.pass_mode } else { PassMode::Auto };
                let aim_fwd = Vec3::new(self.set_piece_aim.cos(), 0.0, self.set_piece_aim.sin());
                let inbound = if self.set_piece_pos.z >= 0.0 { -1.0 } else { 1.0 };
                let target = if mode == PassMode::Manual {
                    None
                } else {
                    crate::ai::select_best_throw_in_target(self, team, taker, Some(aim_fwd))
                };
                self.ball.pos.y = 1.85;
                let (dir, speed, vy) = if let Some(ti) = target {
                    let mut pred = self.players[ti].pos.add(self.players[ti].vel.scale(0.28));
                    pred.x = pred.x.clamp(-PITCH_HALF_X + 1.2, PITCH_HALF_X - 1.2);
                    pred.z = pred.z.clamp(-PITCH_HALF_Z + 1.2, PITCH_HALF_Z - 1.2);
                    let to_t = pred.sub(self.ball.pos);
                    let dist = to_t.xz_len().max(3.0);
                    let t_dir = to_t.normalize_or(aim_fwd);
                    let mut d = if mode == PassMode::SemiAuto {
                        t_dir.scale(0.78).add(aim_fwd.scale(0.22)).normalize_or(t_dir)
                    } else {
                        t_dir
                    };
                    if d.z * inbound < 0.12 {
                        d = Vec3::new(d.x, 0.0, inbound * 0.25).normalize_or(Vec3::new(0.0, 0.0, inbound));
                    }
                    let sp = (dist * 0.62 + 6.5 + power * 3.5).clamp(10.5, 20.5);
                    let v_y = (2.2 + dist * 0.14).clamp(2.4, 5.2);
                    (d, sp, v_y)
                } else {
                    let d = Vec3::new(
                        aim_fwd.x,
                        0.0,
                        if aim_fwd.z * inbound < 0.22 {
                            inbound * 0.45
                        } else {
                            aim_fwd.z
                        },
                    )
                    .normalize_or(Vec3::new(0.0, 0.0, inbound));
                    (d, 11.5 + power * 7.5, 3.0 + power * 2.0)
                };
                self.kick_ball(taker, Vec3::new(dir.x * speed, vy, dir.z * speed), Vec3::ZERO, false, false);
                self.players[taker].action = PlayerAction::ThrowInRelease;
                self.players[taker].action_timer = 0.36;
                self.players[taker].facing = dir.z.atan2(dir.x);
                self.ball.pass_team = Some(team);
                // FIFA 第 15 条：界外球无越位
                self.ball.offside_mask = 0;
                self.preview_pass_target = None;
                self.assign_pass_receiver(team, taker, target);
            }
            _ => {}
        }
    }

    fn step_shootout(&mut self, dt: f32, input: &FrameInput) {
        let Some(mut so) = self.shootout.take() else {
            return;
        };
        if so.wait_timer > 0.0 {
            so.wait_timer -= dt;
            self.step_ball_physics(dt, false);
            self.step_keeper_dive_anim(so.keeper_idx, dt);
            if so.wait_timer <= 0.0 {
                let scored = self.ball.in_goal.is_some();
                if so.active_team == 0 {
                    so.home_results.push(scored);
                    self.score[0] += scored as u32;
                } else {
                    so.away_results.push(scored);
                    self.score[1] += scored as u32;
                }
                if scored {
                    self.push_sfx(Sfx::CrowdCheer);
                    self.crowd_excitement = 0.95;
                } else {
                    self.push_sfx(Sfx::CrowdOoh);
                    self.crowd_excitement = 0.65;
                }
                so.result_banner = Some(scored);
                self.push_banner(
                    if scored { "GOAL!" } else { "MISS!" },
                    if scored { "罚进点球！" } else { "罚失点球！" },
                    if scored { [80, 255, 130] } else { [255, 90, 90] },
                    1.3,
                );
                // 检查胜负（标准 5 轮 + 突然死亡）
                let h_n = so.home_results.len() as u32;
                let a_n = so.away_results.len() as u32;
                let h_s = so.home_results.iter().filter(|&&x| x).count() as u32;
                let a_s = so.away_results.iter().filter(|&&x| x).count() as u32;
                let decided = if h_n <= 5 && a_n <= 5 {
                    let h_rem = 5 - h_n;
                    let a_rem = 5 - a_n;
                    h_s > a_s + a_rem || a_s > h_s + h_rem
                } else {
                    h_n == a_n && h_s != a_s
                };
                if decided {
                    self.winner = Some(if h_s > a_s { 0 } else { 1 });
                    self.phase = MatchPhase::FullTime;
                    self.push_sfx(Sfx::WhistleLong);
                    self.push_banner("比赛结束", format!("点球大战 {h_s} - {a_s}"), [255, 224, 96], 4.0);
                    self.shootout = Some(so);
                    return;
                }
                if so.active_team == 1 {
                    so.round += 1;
                }
                so.active_team = 1 - so.active_team;
                self.shootout = Some(so);
                self.setup_shootout_kick();
                return;
            }
            self.shootout = Some(so);
            return;
        }

        if so.active_team == 0 && !self.cfg.ai_home {
            // 玩家主罚
            so.aim_z = (so.aim_z + input.move_vec.y * dt * 2.1).clamp(-1.0, 1.0);
            self.aim_indicator_pos = Some(Vec3::new(PITCH_HALF_X, 0.9, so.aim_z * (GOAL_HALF_Z - 0.35)));
            if input.shoot.held {
                so.charge = (so.charge + dt * 1.4).clamp(0.0, 1.0);
            }
            if input.shoot.released && so.charge > 0.05 {
                let gx = PITCH_HALF_X;
                let gz = so.aim_z * (GOAL_HALF_Z - 0.25) + self.rng.range(-0.35, 0.35) * so.charge;
                let gy = (0.35 + so.charge * 2.05).clamp(0.3, 2.8);
                let speed = 29.0 + so.charge * 13.5;
                let dx = gx - self.ball.pos.x;
                let dz = gz - self.ball.pos.z;
                let dist = (dx * dx + dz * dz).sqrt().max(1.0);
                let t = dist / speed;
                let vy = (gy - self.ball.pos.y + 0.5 * GRAVITY * t * t) / t;
                self.kick_ball(so.kicker_idx, Vec3::new(dx / dist * speed, vy.clamp(0.6, 12.0), dz / dist * speed), Vec3::new(0.0, so.aim_z * 4.0, 0.0), true, true);
                let dive = if self.rng.f32() < 0.52 { so.aim_z.signum() } else { -so.aim_z.signum() };
                self.players[so.keeper_idx].action = PlayerAction::GkDiving;
                self.players[so.keeper_idx].action_timer = 0.68;
                self.players[so.keeper_idx].dive_dir = dive;
                self.players[so.keeper_idx].vel = Vec3::new(0.0, 1.8, dive * 6.2);
                so.wait_timer = 1.65;
                self.aim_indicator_pos = None;
            }
        } else {
            // AI 主罚，玩家可左右扑救
            so.charge += dt * 0.85;
            if so.charge >= 1.0 {
                let target_z = self.rng.range(-0.88, 0.88);
                let gx = PITCH_HALF_X;
                let gz = target_z * (GOAL_HALF_Z - 0.3);
                let gy = self.rng.range(0.35, 2.15);
                let speed = 27.0;
                let dx = gx - self.ball.pos.x;
                let dz = gz - self.ball.pos.z;
                let dist = (dx * dx + dz * dz).sqrt().max(1.0);
                let t = dist / speed;
                let vy = (gy - self.ball.pos.y + 0.5 * GRAVITY * t * t) / t;
                self.kick_ball(so.kicker_idx, Vec3::new(dx / dist * speed, vy, dz / dist * speed), Vec3::new(0.0, target_z * 3.0, 0.0), true, true);
                let dive = if self.rng.f32() < 0.48 {
                    target_z.signum()
                } else {
                    -target_z.signum()
                };
                self.players[so.keeper_idx].action = PlayerAction::GkDiving;
                self.players[so.keeper_idx].action_timer = 0.68;
                self.players[so.keeper_idx].dive_dir = dive;
                self.players[so.keeper_idx].vel = Vec3::new(0.0, 1.8, dive * 6.4);
                so.wait_timer = 1.65;
                self.aim_indicator_pos = None;
            }
        }
        self.shootout = Some(so);
    }

    fn step_keeper_dive_anim(&mut self, gk_idx: usize, dt: f32) {
        let p = &mut self.players[gk_idx];
        if p.action == PlayerAction::GkDiving {
            p.action_timer = (p.action_timer - dt).max(0.0);
            p.pos.z = (p.pos.z + p.vel.z * dt).clamp(-GOAL_HALF_Z - 0.5, GOAL_HALF_Z + 0.5);
            p.vel.z *= (-dt * 2.2).exp();
            // 检查扑救接触（按扑救方向的臂展胶囊体判定）
            let torso_a = Vec3::new(p.pos.x, p.pos.y + 0.25, p.pos.z);
            let torso_b = Vec3::new(p.pos.x, p.pos.y + 1.55, p.pos.z);
            let hi_a = Vec3::new(p.pos.x, p.pos.y + 1.25, p.pos.z);
            let hi_b = Vec3::new(p.pos.x, p.pos.y + 1.12, p.pos.z + p.dive_dir * 0.95);
            let lo_a = Vec3::new(p.pos.x, p.pos.y + 0.85, p.pos.z);
            let lo_b = Vec3::new(p.pos.x, p.pos.y + 0.42, p.pos.z + p.dive_dir * 0.95);
            let hit = closest_point_on_segment_3d(self.ball.pos, torso_a, torso_b).dist(self.ball.pos)
                < 0.28 + BALL_RADIUS
                || closest_point_on_segment_3d(self.ball.pos, hi_a, hi_b).dist(self.ball.pos)
                    < 0.26 + BALL_RADIUS
                || closest_point_on_segment_3d(self.ball.pos, lo_a, lo_b).dist(self.ball.pos)
                    < 0.26 + BALL_RADIUS;
            if hit && self.ball.vel.x > 0.0 && self.ball.in_goal.is_none() {
                self.ball.vel.x = -self.ball.vel.x * 0.45;
                self.ball.vel.z += p.dive_dir * 4.5;
                self.ball.vel.y = self.ball.vel.y.max(2.0);
                self.push_sfx(Sfx::KickSoft);
            }
        }
    }

    fn step_playing_with_hook<F>(&mut self, dt: f32, input: &FrameInput, mut hook: F)
    where
        F: FnMut(&mut MatchSim, f32),
    {
        if self.cfg.practice_mode {
            if self.practice_reset_timer > 0.0 {
                self.practice_reset_timer -= dt;
                if self.practice_reset_timer <= 0.0 {
                    self.setup_practice_drill(self.practice_drill);
                    return;
                }
            }
            if let Some(o) = self.ball.owner {
                if o == 11 {
                    if self.players[11].action == PlayerAction::GkPickup {
                        self.players[11].pos.y = lerp(self.players[11].pos.y, 0.0, (dt * 12.0).min(1.0));
                        self.players[11].vel = self.players[11].vel.scale((-8.0 * dt).exp());
                    } else if self.players[11].action == PlayerAction::GkDiveRecover {
                        // 扑救倒地缓冲与起身期间由 step_players 处理重力落地与草皮滑行减速
                    } else {
                        self.gk_hold_timer += dt;
                        self.players[11].action = PlayerAction::GkHolding;
                        if self.players[11].pos.y <= 0.02 {
                            self.players[11].pos.y = lerp(self.players[11].pos.y, 0.0, (dt * 12.0).min(1.0));
                        }
                        self.players[11].vel.x = 0.0;
                        self.players[11].vel.z = 0.0;
                        if self.gk_hold_timer > 0.75 && self.practice_reset_timer <= 0.0 {
                            self.practice_reset_timer = 0.45;
                            self.push_banner("门将扑住", "即将重置球位", [190, 220, 255], 0.7);
                        }
                    }
                } else {
                    self.gk_hold_timer = 0.0;
                }
            } else {
                self.gk_hold_timer = 0.0;
            }
            self.update_home_cursor(dt, input);
            self.apply_human_input(dt, input);
            self.step_practice_ai(dt);
            self.step_pending_shot(dt);
            self.step_players(dt);
            let prev_ball_pos = self.ball.pos;
            self.step_ball_physics(dt, false);
            self.resolve_ball_interactions(dt, prev_ball_pos);
            return;
        }

        // 推进虚拟比赛时钟
        let real_half_secs = (self.cfg.match_mins_real * 60.0 * 0.5).max(30.0);
        let clock_rate = (45.0 * 60.0) / real_half_secs;
        self.match_clock_secs += dt * clock_rate;

        let half_end = match self.half {
            1 => 45.0 * 60.0,
            2 => 90.0 * 60.0,
            3 => 105.0 * 60.0,
            _ => 120.0 * 60.0,
        };
        if self.match_clock_secs >= half_end {
            if self.stoppage_secs == 0.0 {
                self.stoppage_secs = 120.0; // +2 分钟伤停补时
            }
            if self.match_clock_secs >= half_end + self.stoppage_secs {
                self.handle_period_end();
                return;
            }
        }

        // 控球率统计
        if let Some(o) = self.ball.owner {
            self.stats[o / 11].possession_ticks += 1;
        } else {
            self.stats[self.ball.last_touch_team].possession_ticks += 1;
        }

        // 门将持球全自动抱球缓冲 + 分球/大脚开出（主客队均无需人工控制守门员）
        if let Some(o) = self.ball.owner {
            if self.players[o].role == PlayerRole::Gk {
                if self.players[o].action == PlayerAction::GkPickup {
                    let p = &mut self.players[o];
                    p.pos.y = lerp(p.pos.y, 0.0, (dt * 12.0).min(1.0));
                    p.vel = p.vel.scale((-8.0 * dt).exp());
                } else if self.players[o].action == PlayerAction::GkDiveRecover {
                    // 扑救倒地缓冲与起身期间由 step_players 处理重力落地与草皮滑行减速
                } else {
                    self.gk_hold_timer += dt;
                    let team = o / 11;
                    let atk = self.attack_dir(team);
                    let own_gx = self.own_goal_x(team);
                    let p = &mut self.players[o];
                    p.action = PlayerAction::GkHolding;
                    if p.pos.y <= 0.02 {
                        p.pos.y = lerp(p.pos.y, 0.0, (dt * 12.0).min(1.0));
                    }
                    let target_facing = if atk > 0.0 { 0.0 } else { PI };
                    p.facing = lerp_angle(p.facing, target_facing, (dt * 8.0).min(1.0));
                    // 抱球缓慢向前走到大禁区线附近准备手抛/大脚开球
                    if (p.pos.x - own_gx).abs() < PENALTY_BOX_X - 2.5 {
                        p.vel.x = atk * 1.25;
                        p.vel.z = 0.0;
                    } else {
                        p.vel.x = 0.0;
                        p.vel.z = 0.0;
                    }
                    // 对手必须快速退出禁区：若仍有人滞留/挡在门将面前，门将等其离开再发球
                    // （最多多等 1.75s，极端情况兜底出球，不会无限拖延比赛）。
                    let box_clear = !self.opponents_in_gk_box(team, 0.6)
                        && self.gk_release_lane_clear(o);
                    if self.gk_hold_timer > 1.45 && (box_clear || self.gk_hold_timer > 3.2) {
                        let long_kick = self.rng.f32() < 0.45;
                        let target = self.find_best_gk_target(team, long_kick);
                        self.ball.pos.y = if long_kick { 0.85 } else { 1.05 };
                        if let Some(ti) = target {
                            let to_t = self.players[ti].pos.sub(self.ball.pos);
                            let dir = to_t.normalize_or(Vec3::new(atk, 0.0, 0.0));
                            let dist = to_t.xz_len();
                            let (speed, vy) = if long_kick {
                                ((dist * 0.56 + 13.0).clamp(24.0, 33.0), 8.2)
                            } else {
                                ((dist * 0.65 + 11.0).clamp(18.0, 26.0), 0.4)
                            };
                            self.kick_ball(o, Vec3::new(dir.x * speed, vy, dir.z * speed), Vec3::ZERO, false, long_kick);
                        } else {
                            let kick_dir = Vec3::new(atk, 0.0, self.rng.range(-0.4, 0.4)).normalize_or_zero();
                            self.kick_ball(o, kick_dir.scale(29.0).add(Vec3::new(0.0, 8.8, 0.0)), Vec3::ZERO, false, true);
                        }
                        self.ball.pass_team = Some(team);
                        self.assign_pass_receiver(team, o, target);
                        if long_kick {
                            self.players[o].action = PlayerAction::Kicking;
                            self.players[o].action_timer = 0.42;
                        } else {
                            self.players[o].action = PlayerAction::GkThrowing;
                            self.players[o].action_timer = 0.46;
                        }
                        self.players[o].kick_cd = 0.70;
                        self.gk_hold_timer = 0.0;
                    }
                }
            } else {
                self.gk_hold_timer = 0.0;
            }
        }

        // 玩家自动/手动切人
        if !self.cfg.ai_home {
            self.update_home_cursor(dt, input);
        }

        // 人类主队控制
        if !self.cfg.ai_home {
            self.apply_human_input(dt, input);
        }

        // 外部控制器/语义动作子步回调（在 AI 更新前执行）
        hook(self, dt);

        // 其余球员 AI 驱动（包括整支客队，及 demo 模式的主队）
        crate::ai::update_team_ai(self, dt);

        // 推进射门蓄力引腿与下压击球计时（可被抢断物理打断）
        self.step_pending_shot(dt);

        // 球员运动积分、动作状态更新、碰撞分离与铲球犯规检测
        self.step_players(dt);

        // 球物理积分与门柱/球网/出界判定（记录步前位置用于连续碰撞检测 CCD）
        let prev_ball_pos = self.ball.pos;
        self.step_ball_physics(dt, false);

        // 球权争夺、停球、守门员扑救与越位判定
        self.resolve_ball_interactions(dt, prev_ball_pos);

        // 裁判跑位
        self.step_referee(dt);

        // 录制回放帧
        self.record_replay_frame();
    }

    fn handle_period_end(&mut self) {
        self.charge_kind = ChargeKind::None;
        self.charge_val = 0.0;
        self.charge_dir = Vec2::ZERO;
        self.action_queue.clear();
        self.pass_receiver = None;
        self.pass_lead_pos = None;
        self.pass_target_hint = None;
        self.pending_shot = None;
        match self.half {
            1 => {
                self.phase = MatchPhase::HalfTime;
                self.phase_timer = 3.0;
                self.push_sfx(Sfx::WhistleDouble);
                self.push_banner("中场休息", "HALF TIME · 按 ×/Start 继续", [255, 224, 96], 30.0);
            }
            2 => {
                if self.score[0] == self.score[1] && self.cfg.extra_time_enabled && !self.title_demo {
                    self.half = 3;
                    self.match_clock_secs = 90.0 * 60.0;
                    self.stoppage_secs = 0.0;
                    self.setup_kickoff(self.kickoff_team, true);
                    self.push_sfx(Sfx::WhistleDouble);
                    self.push_banner("加时赛", "EXTRA TIME", [255, 196, 64], 2.5);
                } else if self.score[0] == self.score[1] && self.cfg.penalties_enabled && !self.title_demo {
                    self.start_penalty_shootout();
                } else if self.title_demo {
                    // Demo 循环重启
                    self.score = [0, 0];
                    self.half = 1;
                    self.match_clock_secs = 0.0;
                    self.stoppage_secs = 0.0;
                    self.setup_kickoff(0, false);
                } else {
                    self.finish_match();
                }
            }
            3 => {
                self.phase = MatchPhase::ExtraTimeBreak;
                self.phase_timer = 2.0;
                self.push_sfx(Sfx::WhistleShort);
                self.push_banner("加时半场换边", "ET HALF TIME", [255, 212, 80], 10.0);
            }
            _ => {
                if self.score[0] == self.score[1] && self.cfg.penalties_enabled {
                    self.start_penalty_shootout();
                } else {
                    self.finish_match();
                }
            }
        }
    }

    fn finish_match(&mut self) {
        self.phase = MatchPhase::FullTime;
        self.push_sfx(Sfx::WhistleLong);
        self.crowd_excitement = 0.85;
        self.winner = if self.score[0] > self.score[1] {
            Some(0)
        } else if self.score[1] > self.score[0] {
            Some(1)
        } else {
            None
        };
        let sub = format!("{} - {}", self.score[0], self.score[1]);
        self.push_banner("全场结束 FULL TIME", sub, [255, 224, 96], 60.0);
    }

    fn update_home_cursor(&mut self, dt: f32, input: &FrameInput) {
        self.cursor_lock_timer = (self.cursor_lock_timer - dt).max(0.0);
        // 如果主队非门将球员控球，自动切换给持球者；守门员永远由 AI 自主控制
        if let Some(o) = self.ball.owner {
            if o > 0 && o < 11 {
                self.active_home = o;
                return;
            }
        }
        // 确保光标绝不停留在守门员身上
        if self.active_home == 0 {
            let mut nearest = 1;
            let mut nearest_d = f32::MAX;
            for i in 1..11 {
                if !self.players[i].is_available() {
                    continue;
                }
                let d = self.players[i].pos.dist_xz(self.ball.pos);
                if d < nearest_d {
                    nearest_d = d;
                    nearest = i;
                }
            }
            self.active_home = nearest;
        }
        // 如果刚才的传球仍在飞行，自动切到接球提示队友
        if let Some(hint) = self.pass_target_hint {
            if hint > 0 && hint < 11 && self.ball.last_touch_team == 0 && self.ball.owner.is_none() {
                if self.players[hint].pos.dist_xz(self.ball.pos) < 12.5 {
                    self.active_home = hint;
                    self.pass_target_hint = None;
                }
            }
        }
        if input.switch.pressed {
            let bp = self.ball.pos;
            let mut best = None;
            let mut best_d = f32::MAX;
            for i in 1..11 {
                if i == self.active_home || !self.players[i].is_available() {
                    continue;
                }
                let d = self.players[i].pos.dist_xz(bp);
                if d < best_d {
                    best_d = d;
                    best = Some(i);
                }
            }
            if let Some(b) = best {
                self.active_home = b;
            }
            self.cursor_lock_timer = 0.8;
        } else if self.ball.owner.is_none() {
            // 无主球（松球/二点球/扑出/中柱弹回）：半自动把光标交给离球最近的本方非门将球员，
            // 由他自动上前重新控球；带滞回避免光标在两人之间来回跳。
            if self.cursor_lock_timer <= 0.0 {
                let cur_d = self.players[self.active_home].pos.dist_xz(self.ball.pos);
                let mut nearest = self.active_home;
                let mut nearest_d = cur_d;
                for i in 1..11 {
                    if !self.players[i].is_available() {
                        continue;
                    }
                    let d = self.players[i].pos.dist_xz(self.ball.pos);
                    if d < nearest_d {
                        nearest_d = d;
                        nearest = i;
                    }
                }
                if nearest != self.active_home && (cur_d - nearest_d > 1.6 || cur_d > 9.5) {
                    self.active_home = nearest;
                }
            }
        } else if self.ball.owner.unwrap_or(0) >= 11 {
            // 对方持球时若当前球员离球太远，智能切换至最近后卫/中场
            let cur_d = self.players[self.active_home].pos.dist_xz(self.ball.pos);
            let mut nearest = self.active_home;
            let mut nearest_d = cur_d;
            for i in 1..11 {
                if !self.players[i].is_available() {
                    continue;
                }
                let d = self.players[i].pos.dist_xz(self.ball.pos);
                if d < nearest_d - 3.0 {
                    nearest_d = d;
                    nearest = i;
                }
            }
            if nearest != self.active_home && cur_d > 14.0 {
                self.active_home = nearest;
            }
        }
    }

    fn apply_human_input(&mut self, dt: f32, input: &FrameInput) {
        let idx = self.active_home;
        if idx == 0 || !self.players[idx].is_available() {
            return;
        }
        // 对方门将抱球时，光标球员若在禁区或挡在门将面前：本帧禁用玩家操控
        // （包括移动/抢断/射门输入），改由 update_team_ai 的强制退区分支接管，
        // 避免玩家输入与退区转向互相拉扯。
        if let Some(g) = self.gk_holding_ball() {
            if self.players[g].team != self.players[idx].team
                && crate::ai::gk_retreat_target(self, idx, g).is_some()
            {
                return;
            }
        }
        let has_ball = self.ball.owner == Some(idx);
        let mv = input.move_vec;
        let mv_len = mv.len();
        let sprinting = input.sprint.held;
        let finesse = input.finesse.held;

        // 假动作踏球（R2 点按）
        if has_ball && input.finesse.pressed && self.players[idx].action == PlayerAction::Normal {
            self.players[idx].action = PlayerAction::Feint;
            self.players[idx].action_timer = 0.24;
        }

        // 移动向量（接球阶段启用自动跑位接应，同时按住 R1+R2 可 Super Cancel 强行取消）
        let ball_d_xz = self.players[idx].pos.dist_xz(self.ball.pos);
        let chasing_loose_ball = !has_ball
            && self.ball.owner.is_none()
            && (self.cfg.practice_mode || {
                if ball_d_xz < 10.5 {
                    let mut nearest_opp_d = f32::MAX;
                    for oi in 11..22 {
                        if self.players[oi].is_available() {
                            let od = self.players[oi].pos.dist_xz(self.ball.pos);
                            if od < nearest_opp_d {
                                nearest_opp_d = od;
                            }
                        }
                    }
                    ball_d_xz <= nearest_opp_d + 1.2 || ball_d_xz < 3.0
                } else {
                    false
                }
            });
        let receiving_pass = !has_ball
            && self.ball.owner.is_none()
            && self.pass_receiver == Some(idx)
            && self.ball.pass_team == Some(0);
        let team_has_or_receiving = has_ball
            || (self.ball.owner.is_none()
                && ball_d_xz < 1.05
                && self.ball.pos.y > 0.65
                && self.ball.pos.y < 2.35)
            || receiving_pass
            || chasing_loose_ball
            || (self.ball.owner.is_none()
                && self.ball.pass_team == Some(0)
                && self.ball.last_touch_team == 0);
        let super_cancel = sprinting && finesse;

        let can_steer_windup = self.players[idx].action == PlayerAction::ShotWindup
            && self.pending_shot.is_none();
        let is_trapping = self.players[idx].action == PlayerAction::Trapping;
        let is_kicking = self.players[idx].action == PlayerAction::Kicking;
        if is_trapping && mv_len > 0.12 && self.ball.pos.y < 0.62 {
            // 停球缓冲中已给出转向/带球方向，且球不在该方向身前：提前收脚进入盘带，
            // 让「接球后立即转身加速」不会先拖完整个停球动画、球被落在身后。
            // 高球/长传只要已卸到腰部以下同样可提前落地转入盘带。
            let mv_dir = Vec3::new(mv.x, 0.0, mv.y).normalize_or_zero();
            let rel = self.ball.pos.sub(self.players[idx].pos);
            if rel.x * mv_dir.x + rel.z * mv_dir.z < 0.05 {
                self.players[idx].action = PlayerAction::Normal;
                self.players[idx].action_timer = 0.0;
            }
        }
        if matches!(
            self.players[idx].action,
            PlayerAction::Normal
                | PlayerAction::GkHolding
                | PlayerAction::Feint
                | PlayerAction::Trapping
                | PlayerAction::Kicking
        ) || can_steer_windup
        {
            // 半自动追球：接应飞行传球；或球无主时由离球最近的本方球员（光标）在无摇杆输入下
            // 自动上前重新盘球。玩家一推摇杆即完全接管方向；练习模式保持旧行为。
            let auto_loose_run = chasing_loose_ball
                && mv_len <= 0.12
                && (!self.cfg.practice_mode || !self.action_queue.is_empty());
            if (receiving_pass || auto_loose_run) && !super_cancel {
                let spr_spd = self.players[idx].move_speed_cap(true, false);
                let (intercept, _t) = if receiving_pass {
                    if let Some(lead) = self.pass_lead_pos {
                        self.predict_ball_intercept_lead(self.players[idx].pos, spr_spd, lead)
                    } else {
                        self.predict_ball_intercept(self.players[idx].pos, spr_spd)
                    }
                } else {
                    self.predict_ball_intercept(self.players[idx].pos, spr_spd)
                };
                let to_i = intercept.sub(self.players[idx].pos);
                let dist = to_i.xz_len();
                let auto_dir = to_i.normalize_or_zero();
                // 接传球在 0.7m 预停等球到脚；追松球必须贴进接球判定半径（0.48~0.62m）才停，
                // 否则会停在 0.7m 外永远够不到静止的球。
                let stop_dist = if receiving_pass { 0.7 } else { 0.30 };
                if dist <= stop_dist && mv_len <= 0.12 {
                    let look = self.ball.pos.sub(self.players[idx].pos);
                    let look_ang = if look.xz_len() > 0.2 {
                        Some(look.z.atan2(look.x))
                    } else {
                        None
                    };
                    self.players[idx].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_ang);
                } else {
                    let steer_dir = if mv_len > 0.12 {
                        // 接球微调：68% 自动追踪落点 + 32% 玩家摇杆修正
                        let manual = Vec3::new(mv.x, 0.0, mv.y).normalize_or_zero();
                        auto_dir.scale(0.68).add(manual.scale(0.32)).normalize_or(auto_dir)
                    } else {
                        auto_dir
                    };
                    let want_sprint = dist > 2.2 || sprinting;
                    let spd = self.players[idx].move_speed_cap(want_sprint, false);
                    self.players[idx].steer_with_inertia(steer_dir, spd, dt, None);
                }
            } else if mv_len > 0.08 {
                let speed_cap = self.players[idx].move_speed_cap(sprinting && !finesse, has_ball);
                let mut ctrl_cap = if finesse { speed_cap * 0.78 } else { speed_cap };
                if can_steer_windup {
                    ctrl_cap *= 0.90;
                } else if is_trapping {
                    ctrl_cap *= 0.68;
                } else if is_kicking {
                    ctrl_cap *= 0.92;
                }
                let desired_spd = mv_len.clamp(0.25, 1.0) * ctrl_cap;
                let mv_dir = Vec3::new(mv.x, 0.0, mv.y).normalize_or_zero();
                if has_ball && !is_trapping && !can_steer_windup && self.players[idx].knock_on_timer <= 0.0 {
                    let to_ball = self
                        .ball
                        .pos
                        .add(self.ball.vel.scale(0.08))
                        .sub(self.players[idx].pos);
                    let d_b = self.players[idx].pos.dist_xz(self.ball.pos);
                    if d_b > 1.05 && to_ball.normalize_or(mv_dir).dot(mv_dir) < 0.55 {
                        // 球被踢出较远时玩家突然大幅变向：先跨 1~2 步踩上球点，再一脚扣向新方向
                        let chase_dir = to_ball
                            .normalize_or(mv_dir)
                            .scale(0.78)
                            .add(mv_dir.scale(0.22))
                            .normalize_or(mv_dir);
                        self.players[idx].steer_with_inertia(
                            chase_dir,
                            desired_spd.max(ctrl_cap * 0.88),
                            dt,
                            None,
                        );
                        self.players[idx].dribble_intent = mv_dir;
                    } else {
                        let mv_right = Vec3::new(-mv_dir.z, 0.0, mv_dir.x);
                        let rel_b = self.ball.pos.sub(self.players[idx].pos);
                        let d_lat_mv = rel_b.dot(mv_right);
                        let d_ahead_mv = rel_b.dot(mv_dir);
                        if d_lat_mv.abs() > 0.24 && d_ahead_mv > -0.25 && d_b <= 2.10 {
                            // 球偏向侧方时微调步幅切回球后走廊，避免与球并排平行跑
                            let lat_corr = d_lat_mv.signum()
                                * ((d_lat_mv.abs() - 0.18) * 0.95).clamp(0.0, 0.65);
                            let align_dir = mv_dir.add(mv_right.scale(lat_corr)).normalize_or(mv_dir);
                            self.players[idx].steer_with_inertia(align_dir, desired_spd, dt, None);
                            self.players[idx].dribble_intent = mv_dir;
                        } else {
                            self.players[idx].steer_with_inertia(
                                Vec3::new(mv.x, 0.0, mv.y),
                                desired_spd,
                                dt,
                                None,
                            );
                        }
                    }
                } else if is_kicking {
                    let look = self.players[idx].facing;
                    self.players[idx].steer_with_inertia(Vec3::new(mv.x, 0.0, mv.y), desired_spd, dt, Some(look));
                } else {
                    self.players[idx].steer_with_inertia(Vec3::new(mv.x, 0.0, mv.y), desired_spd, dt, None);
                }
                if sprinting && !finesse {
                    self.players[idx].stamina = (self.players[idx].stamina - dt * 0.042).max(0.0);
                }
            } else if !has_ball && !team_has_or_receiving && input.pass.held {
                // 防守按住 × 自动上抢逼防持球人：全速扑向球的预测点
                let bp = self.ball.pos.add(self.ball.vel.scale(0.10));
                let dir = bp.sub(self.players[idx].pos).normalize_or_zero();
                let spd = self.players[idx].move_speed_cap(true, false);
                self.players[idx].steer_with_inertia(dir, spd, dt, None);
            } else if !is_kicking {
                self.players[idx].steer_with_inertia(Vec3::ZERO, 0.0, dt, None);
            }
        }

        // 按住 × 自动抢断：不论是否推摇杆追防，只要贴上持球对手就按球员防守水平自动伸脚。
        // 覆盖范围、出脚频率与成功率均随 defense 属性提升，低防守球员更难断下高盘带球员。
        if !has_ball
            && !team_has_or_receiving
            && input.pass.held
            && !super_cancel
            && self.players[idx].action == PlayerAction::Normal
            && self.players[idx].kick_cd <= 0.0
            && self.ball.pos.y < 1.15
        {
            if let Some(owner) = self.ball.owner {
                if owner / 11 != 0
                    && !matches!(
                        self.players[owner].action,
                        PlayerAction::GkHolding | PlayerAction::GkPickup | PlayerAction::GkDiveRecover
                    )
                {
                    let def = self.players[idx].defense;
                    let reach_ball = 0.86 + def * 0.42;
                    let reach_owner = 1.08 + def * 0.40;
                    let d_ball = self.players[idx].pos.dist_xz(self.ball.pos);
                    let d_owner = self.players[idx].pos.dist_xz(self.players[owner].pos);
                    if d_ball <= reach_ball && d_owner <= reach_owner {
                        self.attempt_standing_tackle(idx);
                    }
                }
            }
        }

        // 双击 R1 趟球加速（真实速度冲量踢出，绝不瞬移皮球位置）
        if has_ball && input.sprint.double_tap && self.players[idx].pos.dist_xz(self.ball.pos) < 0.95 {
            let fwd = self.players[idx].forward();
            let cur = self.players[idx].vel.xz_len();
            self.players[idx].vel = fwd.scale((cur + 2.2).min(7.8));
            self.ball.vel = fwd.scale((cur + 4.8).min(12.2));
            self.players[idx].dribble_touch_cd = 0.36;
            self.players[idx].knock_on_timer = 0.55;
            self.push_sfx(Sfx::KickSoft);
        }

        // 递减预输入队列计时，移除过期指令
        for act in &mut self.action_queue {
            act.ttl -= dt;
            act.min_delay = (act.min_delay - dt).max(0.0);
        }
        self.action_queue.retain(|act| act.ttl > 0.0);

        // 持球/准备接球/队友传球飞行中的进攻操作（支持最多 2 次连续「方向+动作」预输入）
        let near_air_ball = self.ball.owner.is_none()
            && self.ball.pos.dist_xz(self.players[idx].pos) < 1.05
            && self.ball.pos.y > 0.65
            && self.ball.pos.y < 2.35;

        // 失去球权、被对方抢断或按住 Super Cancel (R1+R2) 时立即清空队列
        if super_cancel
            || matches!(self.ball.owner, Some(o) if o / 11 == 1)
            || (self.ball.owner.is_none()
                && self.ball.last_touch_team == 1
                && !near_air_ball
                && !chasing_loose_ball)
        {
            self.action_queue.clear();
        }

        if team_has_or_receiving {
            // 实时更新半自动/自动传球目标预览光圈
            if has_ball && self.cfg.pass_mode != PassMode::Manual {
                let preview_pwr = if self.charge_kind != ChargeKind::None {
                    self.charge_val.max(0.25)
                } else {
                    0.32
                };
                self.preview_pass_target = self.find_pass_target_with_mode(
                    idx,
                    mv,
                    preview_pwr,
                    self.charge_kind == ChargeKind::Through,
                    self.charge_kind == ChargeKind::LongPass,
                    self.cfg.pass_mode,
                );
            } else {
                self.preview_pass_target = None;
            }

            let is_fake_shot = self.charge_kind == ChargeKind::Shoot
                && input.shoot.held
                && (input.pass.pressed || super_cancel);

            // 快速连招时若按键重叠：先将前一条蓄力指令入队，再开始第二条指令蓄力
            if !is_fake_shot && self.charge_kind != ChargeKind::None {
                let other_pressed = (input.pass.pressed && self.charge_kind != ChargeKind::Pass)
                    || (input.through.pressed && self.charge_kind != ChargeKind::Through)
                    || (input.long_pass.pressed && self.charge_kind != ChargeKind::LongPass)
                    || (input.shoot.pressed && self.charge_kind != ChargeKind::Shoot);
                if other_pressed {
                    self.flush_active_charge_to_queue(idx, mv);
                }
            }

            // 开始蓄力（记录起始摇杆方向）
            if input.pass.pressed && !is_fake_shot && self.charge_kind == ChargeKind::None {
                self.charge_kind = ChargeKind::Pass;
                self.charge_val = 0.14;
                self.charge_dir = if mv_len > 0.12 { mv } else { Vec2::ZERO };
                self.one_two_flag = input.switch.held;
            }
            if input.through.pressed && self.charge_kind == ChargeKind::None {
                self.charge_kind = ChargeKind::Through;
                self.charge_val = 0.18;
                self.charge_dir = if mv_len > 0.12 { mv } else { Vec2::ZERO };
                self.charge_loft = input.switch.held;
            }
            if input.long_pass.pressed && self.charge_kind == ChargeKind::None {
                self.charge_kind = ChargeKind::LongPass;
                self.charge_val = 0.18;
                self.charge_dir = if mv_len > 0.12 { mv } else { Vec2::ZERO };
                self.charge_loft = !input.long_pass.double_tap;
            }
            if input.shoot.pressed && self.charge_kind == ChargeKind::None {
                self.charge_kind = ChargeKind::Shoot;
                self.charge_val = 0.15;
                self.charge_dir = if mv_len > 0.12 { mv } else { Vec2::ZERO };
                self.charge_chip = input.switch.held;
                self.charge_finesse = finesse;
            }

            if self.charge_kind != ChargeKind::None && mv_len > 0.12 {
                self.charge_dir = mv;
            }

            match self.charge_kind {
                ChargeKind::Pass if input.pass.held => {
                    self.charge_val = (self.charge_val + dt * 1.65).min(1.0);
                }
                ChargeKind::Through if input.through.held => {
                    self.charge_val = (self.charge_val + dt * 1.55).min(1.0);
                }
                ChargeKind::LongPass if input.long_pass.held => {
                    self.charge_val = (self.charge_val + dt * 1.50).min(1.0);
                }
                ChargeKind::Shoot if input.shoot.held => {
                    if is_fake_shot {
                        // 假射 / 取消蓄力与预输入队列
                        self.charge_kind = ChargeKind::None;
                        self.charge_val = 0.0;
                        self.charge_dir = Vec2::ZERO;
                        self.action_queue.clear();
                        if self.players[idx].action == PlayerAction::ShotWindup {
                            self.players[idx].action = PlayerAction::Normal;
                            self.players[idx].shot_windup_frac = 0.0;
                        }
                    } else {
                        self.charge_val = (self.charge_val + dt * 1.35).min(1.0);
                        if has_ball && self.pending_shot.is_none() && ball_d_xz <= 1.08 {
                            self.players[idx].action = PlayerAction::ShotWindup;
                            self.players[idx].action_timer = 0.10;
                            self.players[idx].shot_windup_frac = (self.charge_val * 0.78).clamp(0.14, 0.78);
                        }
                    }
                }
                _ => {}
            }

            // 释放按键时压入队列，并立即尝试执行（就绪时零延迟当帧触发，忙碌时自动缓冲）
            let rel_match = (self.charge_kind == ChargeKind::Pass && input.pass.released)
                || (self.charge_kind == ChargeKind::Through && input.through.released)
                || (self.charge_kind == ChargeKind::LongPass && input.long_pass.released)
                || (self.charge_kind == ChargeKind::Shoot && input.shoot.released);
            if rel_match {
                self.flush_active_charge_to_queue(idx, mv);
            }

            self.try_execute_queued_action(idx, has_ball, near_air_ball);
        } else {
            // 无球防守操作
            self.charge_kind = ChargeKind::None;
            self.charge_val = 0.0;
            self.charge_dir = Vec2::ZERO;
            self.action_queue.clear();
            self.preview_pass_target = None;
            if self.players[idx].action == PlayerAction::ShotWindup
                && self.pending_shot.map(|p| p.shooter != idx).unwrap_or(true)
            {
                self.players[idx].action = PlayerAction::Normal;
                self.players[idx].shot_windup_frac = 0.0;
            }

            // ○ 铲球
            if input.long_pass.pressed && self.players[idx].action == PlayerAction::Normal && self.players[idx].kick_cd <= 0.0 {
                let dir = if mv_len > 0.1 {
                    Vec3::new(mv.x, 0.0, mv.y).normalize_or_zero()
                } else {
                    self.players[idx].forward()
                };
                self.attempt_slide_tackle(idx, dir);
            }

            // 按住 □ 第二协防球员
            if input.shoot.held {
                let bp = self.ball.pos;
                let mut best = None;
                let mut best_d = f32::MAX;
                for i in 1..11 {
                    if i == idx || !self.players[i].is_available() {
                        continue;
                    }
                    let d = self.players[i].pos.dist_xz(bp);
                    if d < best_d {
                        best_d = d;
                        best = Some(i);
                    }
                }
                self.second_press_idx = best;
            } else {
                self.second_press_idx = None;
            }
        }
    }

    fn enqueue_action(&mut self, act: QueuedAction) {
        if act.kind == ChargeKind::None {
            return;
        }
        if self.action_queue.len() >= 2 {
            if let Some(back) = self.action_queue.back_mut() {
                *back = act;
            }
        } else {
            self.action_queue.push_back(act);
        }
    }

    fn flush_active_charge_to_queue(&mut self, idx: usize, mv: Vec2) {
        if self.charge_kind == ChargeKind::None {
            return;
        }
        let dir = if mv.len() > 0.12 {
            mv
        } else if self.charge_dir.len() > 0.12 {
            self.charge_dir
        } else {
            Vec2::new(self.players[idx].facing.cos(), self.players[idx].facing.sin())
        };
        let min_pwr = match self.charge_kind {
            ChargeKind::Pass => 0.24,
            ChargeKind::Through | ChargeKind::LongPass => 0.28,
            ChargeKind::Shoot => 0.25,
            ChargeKind::None => 0.0,
        };
        let has_ball = self.ball.owner == Some(idx);
        let pre_touch = !has_ball || self.players[idx].pos.dist_xz(self.ball.pos) > 1.08;
        self.enqueue_action(QueuedAction {
            kind: self.charge_kind,
            dir,
            power: self.charge_val.max(min_pwr),
            loft: self.charge_loft,
            chip: self.charge_chip,
            finesse: self.charge_finesse,
            one_two: self.one_two_flag,
            ttl: if pre_touch { 1.85 } else { 1.40 },
            min_delay: 0.0,
            from_player: None,
            pre_touch,
        });
        self.charge_kind = ChargeKind::None;
        self.charge_val = 0.0;
        self.charge_dir = Vec2::ZERO;
        self.one_two_flag = false;
        self.preview_pass_target = None;
    }

    fn try_execute_queued_action(&mut self, idx: usize, has_ball: bool, near_air_ball: bool) {
        if self.action_queue.is_empty() || self.pending_shot.is_some() {
            return;
        }
        let act = *self.action_queue.front().unwrap();
        if act.min_delay > 0.0 {
            return;
        }
        let p_act = self.players[idx].action;
        if act.from_player == Some(idx) && p_act == PlayerAction::Kicking {
            return;
        }

        let rel = self.ball.pos.sub(self.players[idx].pos);
        let d_xz = rel.xz_len();
        let ball_y = self.ball.pos.y;
        let p_fwd = self.players[idx].forward();
        let in_strike_arc = d_xz <= 0.62 || rel.normalize_or(p_fwd).dot(p_fwd) >= -0.35;
        let would_be_offside = self.cfg.offside_enabled
            && self.ball.pass_team == Some(0)
            && (self.ball.offside_mask & (1u32 << idx)) != 0;
        let near_ground_free_ball = !has_ball
            && self.ball.owner.is_none()
            && !would_be_offside
            && ball_y <= 0.65
            && d_xz <= 0.90
            && in_strike_arc;
        let near_free_air_ball = near_air_ball && !has_ball && !would_be_offside;
        let shoot_ok = act.kind != ChargeKind::Shoot
            || self.cfg.practice_mode
            || (self.target_goal_x(0) - self.players[idx].pos.x).abs() < 68.0;

        let ready = if near_free_air_ball || near_ground_free_ball {
            matches!(
                act.kind,
                ChargeKind::Shoot | ChargeKind::Pass | ChargeKind::Through | ChargeKind::LongPass
            ) && !matches!(
                p_act,
                PlayerAction::Sliding
                    | PlayerAction::Stumbled
                    | PlayerAction::Kicking
                    | PlayerAction::ShotWindup
                    | PlayerAction::GkHolding
                    | PlayerAction::GkPickup
                    | PlayerAction::GkDiveRecover
            ) && self.players[idx].kick_cd <= 0.0
                && shoot_ok
        } else if has_ball && d_xz <= 1.08 {
            if matches!(
                p_act,
                PlayerAction::Feint
                    | PlayerAction::Kicking
                    | PlayerAction::Sliding
                    | PlayerAction::Stumbled
                    | PlayerAction::ShotWindup
                    | PlayerAction::GkHolding
                    | PlayerAction::GkPickup
                    | PlayerAction::GkDiveRecover
            ) {
                false
            } else {
                let (trap_ok, cd_ok) = if act.pre_touch && p_act == PlayerAction::Trapping {
                    (true, true)
                } else {
                    let trap_ok = if p_act == PlayerAction::Trapping {
                        let threshold = if act.from_player == Some(idx) {
                            0.08
                        } else {
                            0.14
                        };
                        self.players[idx].action_timer <= threshold
                    } else {
                        true
                    };
                    let one_touch_ok = p_act == PlayerAction::Trapping && self.players[idx].action_timer <= 0.14;
                    let cd_ok = self.players[idx].kick_cd <= 0.0 || one_touch_ok;
                    (trap_ok, cd_ok)
                };
                trap_ok && cd_ok && shoot_ok
            }
        } else {
            false
        };

        if !ready {
            return;
        }

        if !has_ball {
            if self.ball.pass_team == Some(0) && self.ball.last_touch_player != Some(idx) {
                self.stats[0].passes_completed += 1;
            }
            self.ball.pass_team = None;
            self.ball.offside_mask = 0;
            self.pass_receiver = None;
            self.pass_lead_pos = None;
            self.pass_target_hint = None;
        }

        let act = self.action_queue.pop_front().unwrap();
        match act.kind {
            ChargeKind::Pass => {
                self.perform_pass(idx, act.dir, act.power, false, false);
                if act.one_two {
                    self.players[idx].one_two_sprint = 2.6;
                }
            }
            ChargeKind::Through => {
                self.perform_pass(idx, act.dir, act.power, true, act.loft);
            }
            ChargeKind::LongPass => {
                self.perform_long_pass(idx, act.dir, act.power, act.loft);
            }
            ChargeKind::Shoot => {
                if near_free_air_ball || near_ground_free_ball || act.pre_touch {
                    self.perform_shot(
                        idx,
                        act.dir,
                        act.power,
                        act.chip,
                        act.finesse,
                        near_free_air_ball && ball_y > 1.35,
                    );
                } else {
                    self.begin_shot_windup(idx, act.dir, act.power, act.chip, act.finesse, true);
                }
            }
            ChargeKind::None => {}
        }

        // 若队列仍有第 2 条指令，留出短暂过渡并标记发起球员，避免同帧误触发
        if let Some(next) = self.action_queue.front_mut() {
            next.min_delay = next.min_delay.max(0.08);
            next.from_player = Some(idx);
        }
    }

    /// 半自动传球的方向混合：摇杆与目标方向越一致越保留手感修正；
    /// 摇杆指向边线/无人处（与目标夹角大）时退化为纯目标方向，保证球仍传向选定队友。
    #[inline]
    fn semi_auto_blend(target_dir: Vec3, raw_dir: Vec3, raw_weight: f32) -> Vec3 {
        let align = target_dir.dot(raw_dir).clamp(0.0, 1.0);
        let w = raw_weight * align;
        target_dir
            .scale(1.0 - w)
            .add(raw_dir.scale(w))
            .normalize_or(target_dir)
    }

    pub fn perform_pass(&mut self, passer: usize, input_dir: Vec2, power: f32, is_through: bool, lofted: bool) {
        let tuning = self.ball_tuning;
        self.pass_lead_pos = None;
        let team = self.players[passer].team;
        let is_human = team == 0 && !self.cfg.ai_home;
        let mode = if is_human { self.cfg.pass_mode } else { PassMode::Auto };
        let raw_dir = if input_dir.len() > 0.1 {
            Vec3::new(input_dir.x, 0.0, input_dir.y).normalize_or_zero()
        } else {
            self.players[passer].forward()
        };
        let target = self.find_pass_target_with_mode(passer, input_dir, power, is_through, false, mode);
        let acc = self.players[passer].pass;
        let atk = self.attack_dir(team);
        let (ang, speed, vy) = if is_through {
            if let Some(ti) = target {
                // 1) 计算时间同步拦截点（lead_pos）：沿进攻方向+跑动方向+摇杆微调
                let recv_pos = self.players[ti].pos;
                let recv_vel = self.players[ti].vel;
                let run_dir = if recv_vel.xz_len() > 1.2 {
                    Vec3::new(recv_vel.x, 0.0, recv_vel.z).normalize_or(Vec3::new(atk, 0.0, 0.0))
                } else {
                    Vec3::new(atk, 0.0, 0.0)
                };
                // 提前量方向：接球人正在向前跑时顺着他的前插方向多送一段（斜插/边路内切
                // 直塞才真正打到身后空当），回撤/横移时不往侧后方带，仍以进攻方向为准。
                let recv_spd = recv_vel.xz_len();
                let fwd_dir = if recv_spd > 1.8 {
                    let along = (run_dir.x * atk).clamp(0.0, 1.0);
                    if along > 0.25 {
                        Vec3::new(atk, 0.0, 0.0)
                            .scale(0.55)
                            .add(run_dir.scale(0.45 + 0.25 * along))
                            .normalize_or(Vec3::new(atk, 0.0, 0.0))
                    } else {
                        Vec3::new(atk, 0.0, 0.0)
                    }
                } else {
                    Vec3::new(atk, 0.0, 0.0)
                };
                // 侵略性提前量：旧版 2.2+10p（轻点仅 4m，几乎送到脚下）→ 3.2+13p
                // 并按接球人前插速度再多送 0~2.2m，形成真正打防线身后的直塞。
                let lead_dist = 3.2 + power * 13.0 + recv_spd.min(7.5) * 0.30;
                let steer_z = input_dir.y * 2.2;
                let mut lead_pos = recv_pos
                    .add(fwd_dir.scale(lead_dist))
                    .add(Vec3::new(0.0, 0.0, steer_z));

                // 2) 安全场界钳位：避免直塞直接滚出底线/边线；若已贴近底线被钳回，
                //    至少保证落点仍在接球人进攻方向身前
                lead_pos.x = lead_pos.x.clamp(-PITCH_HALF_X + 2.0, PITCH_HALF_X - 2.0);
                lead_pos.z = lead_pos.z.clamp(-PITCH_HALF_Z + 2.0, PITCH_HALF_Z - 2.0);
                if (lead_pos.x - recv_pos.x) * atk < 1.4 {
                    lead_pos.x = (recv_pos.x + atk * 1.6)
                        .clamp(-PITCH_HALF_X + 1.0, PITCH_HALF_X - 1.0);
                }

                // 3) 轻量绕人微调：若中点附近有防守球员拦截线路，向空当侧偏转 2.2m
                let mid = self.ball.pos.add(lead_pos).scale(0.5);
                let opp = 1 - team;
                for os in 1..11 {
                    let oi = opp * 11 + os;
                    if self.players[oi].is_available() && self.players[oi].pos.dist_xz(mid) < 1.8 {
                        let away_z = if self.players[oi].pos.z >= mid.z { -2.2 } else { 2.2 };
                        lead_pos.z = (lead_pos.z + away_z).clamp(-PITCH_HALF_Z + 2.0, PITCH_HALF_Z - 2.0);
                        break;
                    }
                }

                // 3.5) 线路避脚：若提前落点正好与接球人当前位置、球心共线，球会先撞到
                // 接球人脚下被原地停住（就是“直塞总传到脚下”）。把落点向侧方偏移，使
                // 传球线在接球人处横向让开 ≥1.08m；接球人斜向前插追球，球从身侧滚进空当。
                {
                    let ab = lead_pos.sub(self.ball.pos);
                    let ab_len = ab.xz_len();
                    if ab_len > 1.5 {
                        let dirx = ab.x / ab_len;
                        let dirz = ab.z / ab_len;
                        let (nx, nz) = (-dirz, dirx);
                        let rel = recv_pos.sub(self.ball.pos);
                        let along = rel.x * dirx + rel.z * dirz;
                        if along > 0.8 && along < ab_len {
                            let side = rel.x * nx + rel.z * nz;
                            let clearance = 1.08f32;
                            if side.abs() < clearance {
                                let sign = if side.abs() > 0.15 {
                                    side.signum()
                                } else {
                                    let mut nearest_d = 99.0f32;
                                    let mut near_z = 0.0f32;
                                    for os in 1..11 {
                                        let oi = opp * 11 + os;
                                        if !self.players[oi].is_available() {
                                            continue;
                                        }
                                        let d = self.players[oi].pos.dist_xz(recv_pos);
                                        if d < nearest_d {
                                            nearest_d = d;
                                            near_z = self.players[oi].pos.z;
                                        }
                                    }
                                    if nearest_d < 8.0 && (near_z - recv_pos.z).abs() > 0.35 {
                                        -(near_z - recv_pos.z).signum()
                                    } else if recv_pos.z > 0.5 {
                                        -1.0
                                    } else if recv_pos.z < -0.5 {
                                        1.0
                                    } else if ((recv_pos.x + recv_pos.z) as i32).rem_euclid(2) == 0 {
                                        1.0
                                    } else {
                                        -1.0
                                    }
                                };
                                let need = sign * clearance - side;
                                let delta = need * ab_len / along;
                                lead_pos.x = (lead_pos.x + nx * delta)
                                    .clamp(-PITCH_HALF_X + 2.0, PITCH_HALF_X - 2.0);
                                lead_pos.z = (lead_pos.z + nz * delta)
                                    .clamp(-PITCH_HALF_Z + 2.0, PITCH_HALF_Z - 2.0);
                            }
                        }
                    }
                }

                // 4) 按提前落点与真实球物理阻尼反推直塞初速
                let to_lead = lead_pos.sub(self.ball.pos);
                let d_ball = to_lead.xz_len().max(2.0);
                let lead_dir = to_lead.normalize_or(raw_dir);
                let final_dir = if mode == PassMode::SemiAuto {
                    Self::semi_auto_blend(lead_dir, raw_dir, 0.08)
                } else {
                    lead_dir
                };
                // 记住真实落点：接球人前插跑向该点迎球，而不是回身/原地在脚下等球
                self.pass_lead_pos = Some(lead_pos);
                let err = (1.0 - acc) * 0.04;
                let a = final_dir.z.atan2(final_dir.x) + self.rng.range(-err, err);

                if lofted {
                    // 挑传直塞：按提前量与弧线飞行时间设定竖直初速，再反推带空气阻力的
                    // 水平初速，让球落在提前点附近（旧公式越远越飞过头）
                    let flight_t = ((d_ball / 17.0) + 0.42).clamp(0.62, 1.55);
                    let v_y = (0.5 * GRAVITY * flight_t).clamp(6.0, 11.0);
                    let v_h = physics::air_pass_vh_for((d_ball - 1.0).max(1.5), v_y, &tuning);
                    (a, v_h, v_y)
                } else {
                    // 地滚直塞带速度穿透防线：到提前点仍保持 4.8~9.5m/s（旧版仅 2.8~6.2，
                    // 球到点就软下来像“传到脚下”），接球人前插可顺势带走。
                    let arrive_v =
                        (4.8 + d_ball * 0.085 + power * 2.2 + recv_spd * 0.25).clamp(4.8, 9.5);
                    let v0 = physics::ground_pass_v0_for(d_ball.max(1.5), arrive_v, &tuning).clamp(6.0, 56.0);
                    (a, v0, 0.30)
                }
            } else {
                let err = (1.0 - acc) * 0.08;
                let a = raw_dir.z.atan2(raw_dir.x) + self.rng.range(-err, err);
                let v0 = 18.5 + power * 19.5;
                let v_y = if lofted { 6.2 + power * 4.4 } else { 0.32 };
                (a, v0, v_y)
            }
        } else {
            let dir = if let Some(ti) = target {
                let target_dir = self.players[ti].pos.sub(self.ball.pos).normalize_or(raw_dir);
                if mode == PassMode::SemiAuto {
                    Self::semi_auto_blend(target_dir, raw_dir, 0.28)
                } else {
                    target_dir
                }
            } else {
                raw_dir
            };
            let target_dist = target.map(|ti| self.players[ti].pos.dist_xz(self.ball.pos));
            let dist = target_dist.unwrap_or(14.0 + power * 24.0);
            let err = (1.0 - acc) * match mode {
                PassMode::Manual => 0.08,
                PassMode::SemiAuto => 0.10,
                PassMode::Auto => 0.13,
            };
            let a = dir.z.atan2(dir.x) + self.rng.range(-err, err);
            let v0 = if mode == PassMode::Manual {
                14.5 + power * 15.0
            } else if let Some(d_t) = target_dist {
                // 短传力度按「目标距离 + 期望到达速度」反推草皮/空气阻尼：近距离卸力柔和，
                // 远距离提高初速仍能带速度送到脚下（不再被 26 m/s 旧上限卡死在 26m 内）。
                let arrive_v = (5.0 + d_t * 0.075 + power * 2.5).clamp(5.0, 12.0);
                physics::ground_pass_v0_for(d_t.max(1.2), arrive_v, &tuning).clamp(7.0, 48.0)
            } else {
                // 方向锥内无人（空当传球）：按蓄力想送出的距离把球滚到落点附近自然停住
                physics::ground_pass_v0_for((dist + 2.0).max(4.0), 1.2, &tuning).clamp(7.0, 48.0)
            };
            let v_y = if lofted { 6.2 + power * 4.4 } else { 0.35 };
            (a, v0, v_y)
        };
        let fdir = Vec3::new(ang.cos(), 0.0, ang.sin());
        self.record_offside_snapshot(team, passer);
        self.kick_ball(passer, Vec3::new(fdir.x * speed, vy, fdir.z * speed), Vec3::ZERO, false, speed > 27.0);
        self.players[passer].action = PlayerAction::Kicking;
        self.players[passer].action_timer = 0.28;
        self.players[passer].facing = ang;
        self.stats[team].passes += 1;
        if is_through {
            self.stats[team].through_passes += 1;
        }
        if self.players[passer].pos.x * atk > 0.0 && raw_dir.x * atk < -0.25 {
            self.stats[team].back_passes += 1;
        }
        if self.cfg.practice_mode && team == 0 {
            if is_through {
                self.practice_through_passes += 1;
            } else {
                self.practice_short_passes += 1;
            }
        }
        let preferred = target.or_else(|| {
            if mode == PassMode::Manual {
                None
            } else {
                self.find_best_pass_target(passer, input_dir, is_through)
            }
        });
        self.assign_pass_receiver(team, passer, preferred);
    }

    pub fn perform_long_pass(&mut self, passer: usize, input_dir: Vec2, power: f32, lofted: bool) {
        let tuning = self.ball_tuning;
        self.pass_lead_pos = None;
        let team = self.players[passer].team;
        let is_human = team == 0 && !self.cfg.ai_home;
        let mode = if is_human { self.cfg.pass_mode } else { PassMode::Auto };
        let atk = self.attack_dir(team);
        let in_wing = self.ball.pos.z.abs() > 14.0 && (self.target_goal_x(team) - self.ball.pos.x).abs() < 32.0;
        let raw_dir = if input_dir.len() > 0.1 {
            Vec3::new(input_dir.x, 0.0, input_dir.y).normalize_or_zero()
        } else {
            self.players[passer].forward()
        };

        let mut target_hint = None;
        let dir = if in_wing && mode != PassMode::Manual {
            // 边路自动/半自动向禁区传中
            let box_x = self.target_goal_x(team) - atk * (7.5 + self.rng.range(-2.0, 3.0));
            let box_z = self.rng.range(-4.5, 4.5);
            let cross_dir = Vec3::new(box_x - self.ball.pos.x, 0.0, box_z - self.ball.pos.z).normalize_or(raw_dir);
            if mode == PassMode::SemiAuto {
                Self::semi_auto_blend(cross_dir, raw_dir, 0.25)
            } else {
                cross_dir
            }
        } else if let Some(ti) = self.find_pass_target_with_mode(passer, input_dir, power, false, true, mode) {
            target_hint = Some(ti);
            let td = self.players[ti].pos.sub(self.ball.pos).normalize_or(raw_dir);
            if mode == PassMode::SemiAuto {
                Self::semi_auto_blend(td, raw_dir, 0.28)
            } else {
                td
            }
        } else {
            raw_dir
        };

        // 高球长传：按真实出球仰角（约 32°~37°）反推带空气阻力的初速，弧顶随距离自然抬高
        // （18m≈3.3m、36m≈7.7m、49m≈11.8m、54m≈14m），落点与蓄力预期距离一致；
        // 低平长传保持原力度。
        let desired_long = 18.0 + power * 36.0;
        let spin_y = if in_wing { self.ball.pos.z.signum() * 6.2 } else { 0.0 };
        // 高球长传带少量回旋（弧线更"吊"、落地不前窜），反推初速时已把旋转计入弹道
        let spin_z = if lofted { 2.5 + power * 1.5 } else { 0.0 };
        let spin = Vec3::new(0.0, spin_y, spin_z);
        let (speed, vy) = if lofted {
            let angle_deg = 32.0 + power * 5.0;
            physics::lofted_pass_velocity_for(desired_long, angle_deg, spin, &tuning)
        } else {
            (25.5 + power * 13.5, 1.8 + power * 1.6)
        };
        self.record_offside_snapshot(team, passer);
        self.kick_ball(passer, Vec3::new(dir.x * speed, vy, dir.z * speed), spin, false, true);
        self.players[passer].action = PlayerAction::Kicking;
        self.players[passer].action_timer = 0.34;
        self.players[passer].facing = dir.z.atan2(dir.x);
        self.stats[team].passes += 1;
        self.stats[team].long_passes += 1;
        if self.ball.pos.x * atk > 0.0 && dir.x * atk < -0.25 {
            self.stats[team].back_passes += 1;
        }
        if self.cfg.practice_mode && team == 0 {
            self.practice_long_passes += 1;
        }
        self.assign_pass_receiver(team, passer, target_hint);
    }

    pub fn perform_shot(&mut self, shooter: usize, input_dir: Vec2, power: f32, chip: bool, finesse: bool, is_header: bool) {
        self.pass_lead_pos = None;
        let team = self.players[shooter].team;
        let gx = self.target_goal_x(team);
        let aim_z = if input_dir.y.abs() > 0.12 {
            input_dir.y * (GOAL_HALF_Z * 0.92)
        } else {
            self.rng.range(-GOAL_HALF_Z * 0.65, GOAL_HALF_Z * 0.65)
        };
        let acc = self.players[shooter].shoot_acc;
        let pwr_stat = self.players[shooter].shoot_power;
        // 射门精度：旧版横向误差仅 ±(1-acc)·1.8（场均 ~0.5m，小于门柱余量 0.63m），
        // 纵向几乎无误差，求解器又精确命中，结果射门像制导导弹。现在按
        // 射术(acc) × 距离 × 贴身压迫 × 高速跑动 放大横向/纵向散布：
        //  - 顶级射术(0.95+) 近距离仍可靠，但 25m+ 也有 0.3~0.5m 偏差；
        //  - 普通球员(0.7 左右) 远射常偏出立柱或被压迫时打飞；
        //  - 被贴身逼抢(<2.8m) 或高速带球中起脚，散布再额外加 0.4~1.8m。
        let shot_dist = ((gx - self.ball.pos.x).powi(2) + self.ball.pos.z.powi(2)).sqrt();
        let mut nearest_opp = 99.0f32;
        for os in 1..11 {
            let oi = (1 - team) * 11 + os;
            let op = &self.players[oi];
            if !op.is_available() {
                continue;
            }
            let d = op.pos.dist_xz(self.players[shooter].pos);
            if d < nearest_opp {
                nearest_opp = d;
            }
        }
        let pressure = ((2.8 - nearest_opp).max(0.0) * 0.42).min(1.15);
        let mover_err = ((self.players[shooter].vel.xz_len() - 3.5).max(0.0) * 0.16).min(0.85);
        let dist_scale = (shot_dist / 22.0).clamp(0.60, 1.65);
        let red = ((power - 0.82) / 0.18).clamp(0.0, 1.0);
        let overcharge = (power - 0.84).max(0.0) * 4.5;
        // 即使顶级射术(acc≈0.95)也保留 0.8m 级基准散布（随距离缩放），避免"指哪打哪"
        let err_z = ((0.85 + (1.0 - acc) * 5.0) * dist_scale
            + pressure
            + mover_err
            + red * 0.55 * dist_scale)
            * if finesse { 0.82 } else { 1.0 }
            * if is_header { 1.25 } else { 1.0 };
        let target_z = aim_z + self.rng.range(-err_z, err_z);

        // 射高：红色力量条（HUD >=0.82 变红）=0 未进红区、1 红条蓄满。
        //  - <=0.82（绿/黄）：目标贴地~半高 + 射术/压迫/跑动纵向误差，稳定在门框内；
        //  - 0.88 左右：刚进红区略升高，基本仍在门内；
        //  - 0.95+ / 满红：目标点升到横梁上方并叠加明显纵向误差，大概率/几乎必踢飞。
        let err_y = ((1.0 - acc) * 1.6 * dist_scale + pressure * 0.45 + mover_err * 0.35 + red * 0.55)
            .clamp(0.0, 1.6);
        let target_y = if chip {
            (2.10 + power * 0.95).clamp(0.28, 4.4)
        } else if is_header {
            // 头球多以向下/半高球顶向球门：目标高度压低，不再像凌空抽射一样高飞
            (0.22 + power * 1.05).clamp(0.28, 4.4)
        } else {
            let base_y = 0.15 + power * 1.35 + red.powf(1.25) * 1.3;
            (base_y + self.rng.range(-err_y * 0.35, err_y)).clamp(0.20, 5.2)
        };

        let dx = gx - self.ball.pos.x;
        let dz = target_z - self.ball.pos.z;
        let base_speed = if chip {
            18.5 + power * 9.5
        } else if is_header {
            // 头球力量：真实头球出球速度约 8~17m/s（旧公式最高 39m/s，比正脚背抽射还快）。
            // 按 header 属性小幅加成，上限约 19m/s。
            (8.0 + power * 8.0) * (0.85 + self.players[shooter].header * 0.28)
        } else if finesse {
            (23.5 + power * 15.5) * (0.86 + pwr_stat * 0.28)
        } else {
            (25.5 + power * 19.5) * (0.86 + pwr_stat * 0.30)
        };
        let spin_y = if finesse {
            -aim_z.signum() * (11.0 + power * 6.5)
        } else {
            self.rng.range(-2.2, 2.2)
        };
        // 击球点纵向偏移 → 上/下旋（本项目坐标：+x 为进攻方向，故 spin.z>0 为回旋/上飘、
        // spin.z<0 为上旋/下坠，与 Magnus `ω×v` 一致）：
        // - 挑射：明显回旋，球飘着越过门将后落地减速不前窜；
        // - 过蓄力（>84%）：附加少量上旋，球更"电梯"地下坠（配合更高目标点与横向误差 = 容易踢飞）；
        let spin_z = if chip {
            4.0 + power * 3.0
        } else if is_header {
            0.0
        } else {
            -(overcharge * 5.0)
        };
        let spin = Vec3::new(0.0, spin_y, spin_z);
        // 带旋/阻力危机的瞄准求解：初值仍为旧闭式弹道（保证力度手感不变），
        // 再用真实积分内核迭代修正 3 轮，让搓射/挑射/上旋的旋转真正被"算进去"
        let target = Vec3::new(gx, target_y, target_z);
        let vel = physics::solve_shot_velocity(self.ball.pos, target, base_speed, spin, &self.ball_tuning);

        self.kick_ball(shooter, vel, spin, true, !is_header && power > 0.35);
        self.players[shooter].action = if is_header { PlayerAction::Jumping } else { PlayerAction::Kicking };
        self.players[shooter].action_timer = 0.38;
        self.players[shooter].facing = dz.atan2(dx);
        self.stats[team].shots += 1;
        if self.cfg.practice_mode && team == 0 {
            self.practice_shots += 1;
        }
        if target_z.abs() < GOAL_HALF_Z && target_y < GOAL_HEIGHT + 0.3 {
            self.stats[team].shots_on_target += 1;
        }
        self.crowd_excitement = (self.crowd_excitement + 0.35).min(1.0);
    }

    /// 进入射门蓄力引腿阶段（人类释放射门键后的最后踏步下压，或 AI 完整后摆蓄力）。
    pub fn begin_shot_windup(
        &mut self,
        shooter: usize,
        input_dir: Vec2,
        power: f32,
        chip: bool,
        finesse: bool,
        already_charged: bool,
    ) {
        if self.ball.owner != Some(shooter) || !self.players[shooter].is_available() {
            return;
        }
        let total = if already_charged {
            (0.14 + power * 0.14).clamp(0.14, 0.28)
        } else {
            (0.24 + power * 0.18).clamp(0.24, 0.40)
        };
        self.players[shooter].action = PlayerAction::ShotWindup;
        self.players[shooter].action_timer = total + 0.05;
        if !already_charged {
            self.players[shooter].shot_windup_frac = 0.08;
        }
        self.pending_shot = Some(PendingShot {
            shooter,
            input_dir,
            power,
            chip,
            finesse,
            timer: total,
            total,
        });
    }

    fn step_pending_shot(&mut self, dt: f32) {
        let Some(mut ps) = self.pending_shot else {
            return;
        };
        if self.ball.owner != Some(ps.shooter)
            || !self.players[ps.shooter].is_available()
            || self.players[ps.shooter].action != PlayerAction::ShotWindup
        {
            self.pending_shot = None;
            self.players[ps.shooter].shot_windup_frac = 0.0;
            return;
        }
        ps.timer -= dt;
        let prog = (1.0 - (ps.timer / ps.total).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        self.players[ps.shooter].shot_windup_frac =
            self.players[ps.shooter].shot_windup_frac.max(prog);

        let team = self.players[ps.shooter].team;
        let gx = self.target_goal_x(team);
        let aim_z = if ps.input_dir.y.abs() > 0.12 {
            ps.input_dir.y * (GOAL_HALF_Z * 0.85)
        } else {
            0.0
        };
        let to_goal_ang = (aim_z - self.players[ps.shooter].pos.z)
            .atan2(gx - self.players[ps.shooter].pos.x);
        self.players[ps.shooter].facing =
            lerp_angle(self.players[ps.shooter].facing, to_goal_ang, (dt * 8.5).min(1.0));
        self.players[ps.shooter].vel = self.players[ps.shooter].vel.scale((-dt * 0.85).exp());
        self.players[ps.shooter].action_timer = ps.timer.max(0.04) + 0.04;

        if ps.timer <= 0.0 {
            self.pending_shot = None;
            self.players[ps.shooter].shot_windup_frac = 0.0;
            self.perform_shot(ps.shooter, ps.input_dir, ps.power, ps.chip, ps.finesse, false);
        } else {
            self.pending_shot = Some(ps);
        }
    }

    pub fn kick_ball(&mut self, kicker: usize, vel: Vec3, spin: Vec3, is_shot: bool, hard: bool) {
        let team = self.players[kicker].team;
        if let Some(old) = self.ball.owner {
            self.players[old].has_ball = false;
        }
        self.ball.owner = None;
        self.ball.vel = vel;
        self.ball.spin = spin;
        // 无旋球扰动状态随每次触球重置：种子只由上一颗种子与踢球者派生，不消耗主 RNG 流
        self.ball.knuckle_seed = self
            .ball
            .knuckle_seed
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223)
            ^ (kicker as u32).wrapping_mul(0x9E37_79B9);
        self.ball.knuckle_timer = 0.0;
        self.ball.knuckle_accel = Vec3::ZERO;
        self.ball.last_touch_team = team;
        self.ball.last_touch_player = Some(kicker);
        self.ball.was_shot = is_shot;
        self.ball.shot_team = team;
        self.players[kicker].kick_cd = 0.32;
        if hard {
            self.push_sfx(Sfx::KickHard);
        } else if self.players[kicker].action == PlayerAction::Jumping {
            self.push_sfx(Sfx::Header);
        } else {
            self.push_sfx(Sfx::KickSoft);
        }
    }

    fn record_offside_snapshot(&mut self, team: usize, passer: usize) {
        self.ball.pass_team = Some(team);
        self.ball.pass_release_pos = self.ball.pos;
        let mask = compute_offside_mask(&self.players, team, passer, self.ball.pos.x, self.attack_dir(team));
        self.ball.offside_mask = mask;
    }

    pub fn find_best_pass_target(&self, passer: usize, input_dir: Vec2, forward_bias: bool) -> Option<usize> {
        self.find_pass_target_with_mode(passer, input_dir, 0.45, forward_bias, false, PassMode::Auto)
    }

    /// 轻量预测足球未来 2.2s 内的可拦截点与到达时间（用于高球落点与直塞提前量跑位）。
    pub fn predict_ball_intercept(&self, player_pos: Vec3, player_speed: f32) -> (Vec3, f32) {
        let mut b = physics::free_ball_at(self.ball.pos, self.ball.vel, self.ball.spin);
        let step_dt = 0.06f32;
        let mut best_p = b.pos;
        let mut best_t = 0.0f32;
        let mut best_gap = f32::MAX;
        let spd = player_speed.max(4.5);
        // 预测不打开无旋扰动（确定性），但保留旋转/阻力危机/子步，让接应与门将预判"看得见弧线"
        let mut tuning = self.ball_tuning;
        tuning.knuckle_accel = 0.0;

        for k in 1..=64 {
            let t = k as f32 * step_dt;
            physics::step_ball_free(&mut b, step_dt, &tuning);
            let p = Vec3::new(
                b.pos.x.clamp(-PITCH_HALF_X + 0.5, PITCH_HALF_X - 0.5),
                b.pos.y,
                b.pos.z.clamp(-PITCH_HALF_Z + 0.5, PITCH_HALF_Z - 0.5),
            );

            if p.y <= 1.75 {
                let d = player_pos.dist_xz(p);
                let gap = d - spd * t;
                if gap <= 0.42 {
                    return (Vec3::new(p.x, 0.0, p.z), t);
                }
                if gap < best_gap {
                    best_gap = gap;
                    best_p = Vec3::new(p.x, 0.0, p.z);
                    best_t = t;
                }
            }
        }
        (best_p, best_t)
    }

    /// 带提前量的接球跑位（直塞/提前量传球专用）：与普通 `predict_ball_intercept`
    /// 取“最早能碰到的点”不同，这里要求拦截点位于接球人当前身前沿传球方向
    /// 至少 1.3m，迫使接球人前插迎球跑进空当，而不是回身/原地在脚下等球；
    /// 若球被折射/减速停回原地（前方无可行拦截点），退回普通拦截预测。
    pub fn predict_ball_intercept_lead(&self, player_pos: Vec3, player_speed: f32, lead: Vec3) -> (Vec3, f32) {
        let dir_v = lead.sub(player_pos);
        let d_len = dir_v.xz_len();
        if d_len < 0.6 {
            return self.predict_ball_intercept(player_pos, player_speed);
        }
        let dir = Vec3::new(dir_v.x / d_len, 0.0, dir_v.z / d_len);
        // 至少向落点方向前插 70% 剩余距离（旧 1.3m 只能算“迎前一步”，球从身边一过
        // 仍像传到脚下）；上限 8m，避免落点过远时跑过头。
        let min_ahead = (d_len * 0.72).clamp(1.5, 8.0);
        let mut b = physics::free_ball_at(self.ball.pos, self.ball.vel, self.ball.spin);
        let step_dt = 0.06f32;
        let mut best_p = b.pos;
        let mut best_t = 0.0f32;
        let mut best_gap = f32::MAX;
        let spd = player_speed.max(4.5);
        let mut tuning = self.ball_tuning;
        tuning.knuckle_accel = 0.0;

        for k in 1..=64 {
            let t = k as f32 * step_dt;
            physics::step_ball_free(&mut b, step_dt, &tuning);
            let p = Vec3::new(
                b.pos.x.clamp(-PITCH_HALF_X + 0.5, PITCH_HALF_X - 0.5),
                b.pos.y,
                b.pos.z.clamp(-PITCH_HALF_Z + 0.5, PITCH_HALF_Z - 0.5),
            );
            if p.y <= 1.75 {
                let flat = Vec3::new(p.x, 0.0, p.z);
                let ahead = flat.sub(player_pos).dot(dir);
                let d = player_pos.dist_xz(p);
                let gap = d - spd * t;
                if ahead >= min_ahead && gap <= 0.42 {
                    return (flat, t);
                }
                if gap < best_gap {
                    best_gap = gap;
                    best_p = flat;
                    best_t = t;
                }
            }
        }
        if (best_p.sub(player_pos)).dot(dir) >= 0.4 {
            (best_p, best_t)
        } else {
            self.predict_ball_intercept(player_pos, player_speed)
        }
    }

    /// 传球/长传/定位球出手时指定接球队友，并平滑将玩家操控光标切至该接球人。
    pub fn assign_pass_receiver(&mut self, team: usize, passer: usize, preferred: Option<usize>) {
        let valid_pref = preferred.filter(|&i| i / 11 == team && i != passer && self.players[i].is_available());
        let chosen = valid_pref.or_else(|| {
            let mut best = None;
            let mut best_score = f32::MAX;
            for slot in 0..11 {
                let i = team * 11 + slot;
                if i == passer || !self.players[i].is_available() || (slot == 0 && self.players[i].pos.dist_xz(self.ball.pos) > 14.0) {
                    continue;
                }
                let spd = self.players[i].move_speed_cap(true, false);
                let (ip, t) = self.predict_ball_intercept(self.players[i].pos, spd);
                let score = t + self.players[i].pos.dist_xz(ip) * 0.08;
                if score < best_score {
                    best_score = score;
                    best = Some(i);
                }
            }
            best
        });

        self.pass_receiver = chosen;
        if team == 0 && !self.cfg.ai_home {
            self.pass_target_hint = chosen;
            if let Some(rc) = chosen {
                if rc < 11 && rc % 11 != 0 {
                    self.active_home = rc;
                }
            }
        }
    }

    pub fn find_pass_target_with_mode(
        &self,
        passer: usize,
        input_dir: Vec2,
        power: f32,
        is_through: bool,
        is_long: bool,
        mode: PassMode,
    ) -> Option<usize> {
        if mode == PassMode::Manual {
            return None;
        }
        let team = self.players[passer].team;
        let start = self.players[passer].pos;
        let dir = if input_dir.len() > 0.1 {
            Vec3::new(input_dir.x, 0.0, input_dir.y).normalize_or_zero()
        } else {
            self.players[passer].forward()
        };
        let atk = self.attack_dir(team);
        let min_align = match mode {
            PassMode::SemiAuto if is_through || is_long => 0.72,
            PassMode::SemiAuto => 0.78,
            PassMode::Auto => -0.15,
            PassMode::Manual => 2.0,
        };
        let desired_dist = if is_long {
            18.0 + power * 36.0
        } else if is_through {
            12.0 + power * 32.0
        } else {
            8.0 + power * 28.0
        };
        let max_dist = if is_long { 68.0 } else { 52.0 };
        let offside_mask = if is_through && self.cfg.offside_enabled {
            compute_offside_mask(&self.players, team, passer, self.ball.pos.x, atk)
        } else {
            0
        };
        let mut best = None;
        let mut best_score = -1e9f32;
        // 半自动兜底：方向锥内没人（如摇杆对着边线）时仍传给最近队友，
        // 而不是任凭方向把球直接传出边线/空当；越位目标加惩罚优先选不越位的。
        let mut nearest_fallback: Option<(usize, f32)> = None;
        for slot in 0..11 {
            let i = team * 11 + slot;
            if i == passer || !self.players[i].is_available() || (is_through && slot == 0) {
                continue;
            }
            let delta = self.players[i].pos.sub(start);
            let dist = delta.xz_len();
            if dist < 2.2 || dist > max_dist {
                continue;
            }
            if is_through && delta.x * atk < -4.0 {
                continue;
            }
            if mode == PassMode::SemiAuto {
                let offside_pen = if (offside_mask & (1u32 << i)) != 0 { 40.0 } else { 0.0 };
                let key = dist + offside_pen;
                if nearest_fallback.map_or(true, |(_, bk)| key < bk) {
                    nearest_fallback = Some((i, key));
                }
            }
            let nd = delta.scale(1.0 / dist);
            let align = nd.dot(dir);
            if align < min_align {
                continue;
            }
            let mut sc = if mode == PassMode::SemiAuto {
                align * 3.2 - (dist - desired_dist).abs() * 0.065
            } else {
                align * 2.2 - dist * 0.022
            };
            if is_through {
                sc += (delta.x * atk / dist) * 0.85;
                if (offside_mask & (1u32 << i)) != 0 {
                    sc -= 2.5;
                }
            }
            if sc > best_score {
                best_score = sc;
                best = Some(i);
            }
        }
        if best.is_none() && mode == PassMode::SemiAuto {
            best = nearest_fallback.map(|(i, _)| i);
        }
        best
    }

    pub fn attempt_standing_tackle(&mut self, tackler: usize) {
        let team = self.players[tackler].team;
        let def = self.players[tackler].defense;
        let lunge = self.ball.pos.sub(self.players[tackler].pos).normalize_or(self.players[tackler].forward());
        self.players[tackler].vel = self.players[tackler].vel.scale(0.55).add(lunge.scale(2.8));
        // 出脚后的收脚冷却随防守水平缩短（0.20~0.29s），贴住对手可连续尝试
        self.players[tackler].kick_cd = (0.34 - def * 0.12).clamp(0.20, 0.30);
        self.players[tackler].action = PlayerAction::Kicking;
        self.players[tackler].action_timer = 0.2;
        let Some(owner) = self.ball.owner else {
            return;
        };
        if owner / 11 == team
            || matches!(
                self.players[owner].action,
                PlayerAction::GkHolding | PlayerAction::GkPickup | PlayerAction::GkDiveRecover
            )
        {
            return;
        }
        let d_ball = self.players[tackler].pos.dist_xz(self.ball.pos);
        let d_owner = self.players[tackler].pos.dist_xz(self.players[owner].pos);
        // 抢断覆盖范围随防守水平增加：防守型球员伸脚更远（球 ~1.04~1.34m，人 ~1.25~1.54m）
        if d_ball > 0.86 + def * 0.42 || d_owner > 1.08 + def * 0.40 {
            return;
        }
        // 成功率由防守水平对位盘带水平决定；同等能力约五成，强防守对弱盘带可达九成
        let owner_dribble = self.players[owner].dribble;
        let win_prob = 0.46 + (def * 1.08 - owner_dribble) * 0.85;
        if self.rng.f32() < win_prob.clamp(0.16, 0.92) {
            self.players[owner].has_ball = false;
            self.players[owner].action = PlayerAction::Stumbled;
            self.players[owner].action_timer = 0.42;
            self.ball.owner = Some(tackler);
            self.players[tackler].has_ball = true;
            self.players[tackler].possession_time = 0.0;
            self.players[tackler].dribble_touch_cd = 0.26;
            self.ball.last_touch_team = team;
            self.ball.last_touch_player = Some(tackler);
            self.stats[team].tackles += 1;
            self.push_sfx(Sfx::KickSoft);
        } else if self.rng.f32() < (0.11 - def * 0.08).clamp(0.02, 0.08) && !self.cfg.practice_mode {
            // 抢断未果的犯规率随防守水平降低；练习模式不吹罚犯规，避免打断训练节奏
            self.call_foul(tackler, owner, false);
        }
    }

    pub fn attempt_slide_tackle(&mut self, tackler: usize, dir: Vec3) {
        if self.players[tackler].action != PlayerAction::Normal || self.players[tackler].kick_cd > 0.0 {
            return;
        }
        // 门将已把球抱在手中：对方不得再铲球抢球（须退出禁区、不得干扰门将发球）
        if let Some(o) = self.ball.owner {
            if self.players[o].role == PlayerRole::Gk
                && matches!(
                    self.players[o].action,
                    PlayerAction::GkHolding | PlayerAction::GkPickup | PlayerAction::GkDiveRecover
                )
            {
                return;
            }
        }
        let d = dir.normalize_or(self.players[tackler].forward());
        let team = self.players[tackler].team;
        self.players[tackler].action = PlayerAction::Sliding;
        self.players[tackler].action_timer = 0.48;
        self.players[tackler].kick_cd = 0.72;
        self.players[tackler].vel = d.scale(8.6);
        self.players[tackler].facing = d.z.atan2(d.x);
        self.push_sfx(Sfx::SlideTackle);
        self.stats[team].tackles += 1;
    }

    fn call_foul(&mut self, offender: usize, victim: usize, severe: bool) {
        let off_team = offender / 11;
        let vic_team = victim / 11;
        let pos = self.players[victim].pos;
        self.stats[off_team].fouls += 1;
        self.players[victim].action = PlayerAction::Stumbled;
        self.players[victim].action_timer = 0.85;
        self.push_sfx(Sfx::WhistleShort);
        self.push_sfx(Sfx::CrowdBoo);

        // 红黄牌判定
        if severe && self.rng.f32() < 0.42 {
            self.players[offender].yellow_cards += 1;
            self.stats[off_team].yellow_cards += 1;
            if self.players[offender].yellow_cards >= 2 {
                self.players[offender].red_card = true;
                self.stats[off_team].red_cards += 1;
                self.push_banner("红牌 RED CARD", self.players[offender].name, [255, 64, 64], 2.2);
            } else {
                self.push_banner("黄牌 YELLOW CARD", self.players[offender].name, [255, 224, 48], 1.8);
            }
        } else {
            self.push_banner("犯规 FOUL", if vic_team == 0 { "主队任意球" } else { "客队任意球" }, [255, 190, 64], 1.5);
        }

        // 判定是否在禁区内犯规 -> 点球！
        let own_gx = self.own_goal_x(off_team);
        let in_box = (pos.x - own_gx).abs() < PENALTY_BOX_X && pos.z.abs() < PENALTY_BOX_HALF_Z;
        if in_box {
            self.start_penalty_kick(vic_team);
        } else {
            self.start_free_kick(vic_team, pos);
        }
    }

    pub fn start_penalty_kick(&mut self, team: usize) {
        self.phase = MatchPhase::PenaltyKick;
        self.phase_timer = 1.6;
        self.set_piece_team = team;
        self.pass_receiver = None;
        self.pass_lead_pos = None;
        self.pass_target_hint = None;
        self.pending_shot = None;
        self.last_set_piece = SetPieceKind::PenaltyKick;
        self.set_piece_aim = 0.0;
        let atk = self.attack_dir(team);
        let spot = Vec3::new(atk * PENALTY_SPOT_X, BALL_RADIUS, 0.0);
        self.set_piece_pos = spot;
        self.ball = Ball::default();
        self.ball.pos = spot;
        self.ball.last_touch_team = team;
        let taker = team * 11 + 10;
        let keeper = (1 - team) * 11;
        self.set_piece_taker = taker;
        for i in 0..22 {
            let p = &mut self.players[i];
            p.vel = Vec3::ZERO;
            p.has_ball = false;
            p.action = PlayerAction::Normal;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.ai_cached_target = Vec3::ZERO;
            if !p.is_available() {
                continue;
            }
            if i == taker {
                p.pos = Vec3::new(spot.x - atk * 3.2, 0.0, 0.0);
                p.facing = if atk > 0.0 { 0.0 } else { PI };
                p.action = PlayerAction::SetPiece;
            } else if i == keeper {
                p.pos = Vec3::new(atk * (PITCH_HALF_X - 0.35), 0.0, 0.0);
                p.facing = if atk > 0.0 { PI } else { 0.0 };
            } else {
                let off_z = ((i as f32 - 11.0) * 1.6).clamp(-16.0, 16.0);
                p.pos = Vec3::new(spot.x - atk * (PENALTY_BOX_X - 2.0), 0.0, off_z);
                p.facing = if atk > 0.0 { 0.0 } else { PI };
            }
        }
        self.push_banner("点球 PENALTY!", "罚球点对决", [255, 86, 86], 2.0);
        self.push_sfx(Sfx::CrowdCheer);
    }

    pub fn start_free_kick(&mut self, team: usize, pos: Vec3) {
        self.phase = MatchPhase::FreeKick;
        self.phase_timer = 1.5;
        self.set_piece_team = team;
        self.pass_receiver = None;
        self.pass_lead_pos = None;
        self.pass_target_hint = None;
        self.pending_shot = None;
        self.last_set_piece = SetPieceKind::FreeKick;
        let clamped = Vec3::new(
            pos.x.clamp(-PITCH_HALF_X + 3.0, PITCH_HALF_X - 3.0),
            BALL_RADIUS,
            pos.z.clamp(-PITCH_HALF_Z + 2.0, PITCH_HALF_Z - 2.0),
        );
        self.set_piece_pos = clamped;
        self.ball = Ball::default();
        self.ball.pos = clamped;
        self.ball.last_touch_team = team;

        let atk = self.attack_dir(team);
        let gx = self.target_goal_x(team);
        self.set_piece_aim = (0.0 - clamped.z).atan2(gx - clamped.x);
        let taker = self.nearest_field_player(team, clamped);
        self.set_piece_taker = taker;
        for i in 0..22 {
            let p = &mut self.players[i];
            p.vel = Vec3::ZERO;
            p.has_ball = false;
            p.action = PlayerAction::Normal;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.ai_cached_target = Vec3::ZERO;
        }
        self.players[taker].pos = clamped.sub(Vec3::new(self.set_piece_aim.cos(), 0.0, self.set_piece_aim.sin()).scale(1.2));
        self.players[taker].facing = self.set_piece_aim;
        self.players[taker].action = PlayerAction::SetPiece;
        if team == 0 {
            self.active_home = taker;
        }

        // 排布 3 人防守人墙（若距球门 36 米内）
        let opp = 1 - team;
        let to_goal = Vec3::new(gx - clamped.x, 0.0, -clamped.z).normalize_or_zero();
        let perp = Vec3::new(-to_goal.z, 0.0, to_goal.x);
        if (gx - clamped.x).abs() < 36.0 {
            for w in 0..3 {
                let wi = opp * 11 + 2 + w;
                if self.players[wi].is_available() {
                    let wp = clamped.add(to_goal.scale(9.2)).add(perp.scale((w as f32 - 1.0) * 0.95));
                    self.players[wi].pos = Vec3::new(wp.x, 0.0, wp.z);
                    self.players[wi].facing = (-to_goal.z).atan2(-to_goal.x);
                }
            }
        }
        // 其他对手拉出 9.15m 外
        for i in 0..22 {
            if i / 11 == opp && i != opp * 11 && self.players[i].pos.dist_xz(clamped) < 8.5 {
                let away = self.players[i].pos.sub(clamped).normalize_or(Vec3::new(-atk, 0.0, 0.0));
                self.players[i].pos = clamped.add(away.scale(9.5));
                self.players[i].pos.y = 0.0;
            }
        }
    }

    pub fn start_throw_in(&mut self, team: usize, x: f32, side_z: f32) {
        self.phase = MatchPhase::ThrowIn;
        self.phase_timer = 1.65;
        self.set_piece_team = team;
        self.pass_receiver = None;
        self.pass_lead_pos = None;
        self.pass_target_hint = None;
        self.preview_pass_target = None;
        self.pending_shot = None;
        self.last_set_piece = SetPieceKind::ThrowIn;
        let side_sign = if side_z >= 0.0 { 1.0 } else { -1.0 };
        let inbound = -side_sign;
        let atk = self.attack_dir(team);
        let opp = 1 - team;
        let z = side_sign * (PITCH_HALF_Z - 0.15);
        let pos = Vec3::new(x.clamp(-PITCH_HALF_X + 2.0, PITCH_HALF_X - 2.0), 1.7, z);
        self.set_piece_pos = pos;
        self.ball = Ball::default();
        self.ball.last_touch_team = team;
        let taker = self.nearest_field_player(team, pos);
        self.set_piece_taker = taker;
        self.set_piece_aim = inbound.atan2(atk * 0.35);
        for p in &mut self.players {
            p.vel = Vec3::ZERO;
            p.has_ball = false;
            p.action = PlayerAction::Normal;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.ai_cached_target = Vec3::ZERO;
        }
        let taker_pos = Vec3::new(pos.x, 0.0, side_sign * (PITCH_HALF_Z + 0.45));
        self.players[taker].pos = taker_pos;
        self.players[taker].facing = self.set_piece_aim;
        self.players[taker].action = PlayerAction::ThrowInHold;
        self.players[taker].action_timer = 0.0;
        let fwd = self.players[taker].forward();
        self.ball.pos = Vec3::new(taker_pos.x + fwd.x * 0.14, 1.88, taker_pos.z + fwd.z * 0.14);

        // 预聚拢过度远离界外球点的球员（留出 14~20m 跑位空间，使接应与盯防跑动肉眼清晰可见）
        let mut near_mates = [None; 3];
        let mut mate_dists = [f32::MAX; 3];
        for s in 1..11 {
            let i = team * 11 + s;
            if i == taker || !self.players[i].is_available() {
                continue;
            }
            let d = self.players[i].pos.dist_xz(pos);
            for k in 0..3 {
                if d < mate_dists[k] {
                    for m in (k + 1..3).rev() {
                        mate_dists[m] = mate_dists[m - 1];
                        near_mates[m] = near_mates[m - 1];
                    }
                    mate_dists[k] = d;
                    near_mates[k] = Some(i);
                    break;
                }
            }
        }
        let mate_x_off = [3.5f32, 13.0, -4.5];
        let mate_z_off = [14.5f32, 11.5, 16.5];
        for k in 0..3 {
            if let Some(idx) = near_mates[k] {
                if self.players[idx].pos.dist_xz(pos) > 20.0 {
                    self.players[idx].pos = Vec3::new(
                        (pos.x + mate_x_off[k] * atk).clamp(-PITCH_HALF_X + 3.0, PITCH_HALF_X - 3.0),
                        0.0,
                        (pos.z + mate_z_off[k] * inbound).clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5),
                    );
                }
            }
        }

        let mut near_defs = [None; 3];
        let mut def_dists = [f32::MAX; 3];
        for s in 1..11 {
            let j = opp * 11 + s;
            if !self.players[j].is_available() {
                continue;
            }
            let d = self.players[j].pos.dist_xz(pos);
            for k in 0..3 {
                if d < def_dists[k] {
                    for m in (k + 1..3).rev() {
                        def_dists[m] = def_dists[m - 1];
                        near_defs[m] = near_defs[m - 1];
                    }
                    def_dists[k] = d;
                    near_defs[k] = Some(j);
                    break;
                }
            }
        }
        let def_x_off = [2.0f32, 11.0, -3.0];
        let def_z_off = [16.5f32, 13.5, 18.5];
        for k in 0..3 {
            if let Some(idx) = near_defs[k] {
                if self.players[idx].pos.dist_xz(pos) > 22.0 {
                    self.players[idx].pos = Vec3::new(
                        (pos.x + def_x_off[k] * atk).clamp(-PITCH_HALF_X + 3.0, PITCH_HALF_X - 3.0),
                        0.0,
                        (pos.z + def_z_off[k] * inbound).clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5),
                    );
                }
            }
        }

        // 其余距离过远的场外球员向发球侧整体横移 30%
        let target_side_z = pos.z + inbound * 18.0;
        for i in 0..22 {
            if i == taker || i % 11 == 0 || !self.players[i].is_available() {
                continue;
            }
            if self.players[i].pos.dist_xz(pos) > 38.0 {
                self.players[i].pos.z = lerp(self.players[i].pos.z, target_side_z, 0.30)
                    .clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5);
            }
        }

        // FIFA 第 15 条：开球前任何对手不得站在距发球点 2m 内
        for s in 0..11 {
            let j = opp * 11 + s;
            if !self.players[j].is_available() {
                continue;
            }
            if self.players[j].pos.dist_xz(pos) < 2.6 {
                let away = self.players[j]
                    .pos
                    .sub(pos)
                    .normalize_or(Vec3::new(0.0, 0.0, inbound));
                let mut p = pos.add(away.scale(3.1));
                p.x = p.x.clamp(-PITCH_HALF_X + 1.5, PITCH_HALF_X - 1.5);
                p.z = p.z.clamp(-PITCH_HALF_Z + 1.5, PITCH_HALF_Z - 1.5);
                p.y = 0.0;
                self.players[j].pos = p;
            }
        }

        if team == 0 {
            self.active_home = taker;
        }
        self.push_banner("界外球", "THROW IN", [220, 238, 255], 1.2);
    }

    pub fn start_corner_kick(&mut self, team: usize, side_z: f32) {
        self.phase = MatchPhase::CornerKick;
        self.phase_timer = 1.3;
        self.set_piece_team = team;
        self.pass_receiver = None;
        self.pass_lead_pos = None;
        self.pass_target_hint = None;
        self.pending_shot = None;
        self.last_set_piece = SetPieceKind::CornerKick;
        self.stats[team].corners += 1;
        let atk = self.attack_dir(team);
        let pos = Vec3::new(atk * (PITCH_HALF_X - 0.6), BALL_RADIUS, side_z.signum() * (PITCH_HALF_Z - 0.6));
        self.set_piece_pos = pos;
        self.ball = Ball::default();
        self.ball.pos = pos;
        self.ball.last_touch_team = team;
        let taker = self.nearest_field_player(team, pos);
        self.set_piece_taker = taker;
        self.set_piece_aim = (-side_z.signum()).atan2(-atk * 0.45);
        for i in 0..22 {
            let p = &mut self.players[i];
            p.vel = Vec3::ZERO;
            p.has_ball = false;
            p.action = PlayerAction::Normal;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.ai_cached_target = Vec3::ZERO;
            if !p.is_available() {
                continue;
            }
            if i == taker {
                p.pos = Vec3::new(pos.x + atk * 0.8, 0.0, pos.z + side_z.signum() * 0.8);
                p.facing = self.set_piece_aim;
                p.action = PlayerAction::SetPiece;
            } else if i % 11 >= 7 && i / 11 == team {
                // 进攻球员包抄禁区
                let slot_off = (i % 11 - 7) as f32;
                p.pos = Vec3::new(atk * (PITCH_HALF_X - 10.0 - slot_off * 2.2), 0.0, (slot_off - 1.5) * 3.4);
            } else if i % 11 >= 1 && i % 11 <= 4 && i / 11 != team {
                // 防守方禁区盯人
                let slot_off = (i % 11 - 1) as f32;
                p.pos = Vec3::new(atk * (PITCH_HALF_X - 7.5 - slot_off * 1.6), 0.0, (slot_off - 1.5) * 3.0);
            }
        }
        if team == 0 {
            self.active_home = taker;
        }
        self.push_banner("角球 CORNER", if team == 0 { "主队角球" } else { "客队角球" }, [255, 224, 96], 1.4);
    }

    pub fn start_goal_kick(&mut self, team: usize) {
        self.phase = MatchPhase::GoalKick;
        self.phase_timer = 0.95;
        self.set_piece_team = team;
        self.pass_receiver = None;
        self.pass_lead_pos = None;
        self.pass_target_hint = None;
        self.pending_shot = None;
        self.last_set_piece = SetPieceKind::GoalKick;
        let atk = self.attack_dir(team);
        let pos = Vec3::new(-atk * (PITCH_HALF_X - GOAL_BOX_X), BALL_RADIUS, 0.0);
        self.set_piece_pos = pos;
        self.ball = Ball::default();
        self.ball.pos = pos;
        self.ball.last_touch_team = team;
        let taker = team * 11;
        self.set_piece_taker = taker;
        self.set_piece_aim = if atk > 0.0 { 0.0 } else { PI };
        for p in &mut self.players {
            p.vel = Vec3::ZERO;
            p.has_ball = false;
            p.action = PlayerAction::Normal;
            p.lean_pitch = 0.0;
            p.lean_roll = 0.0;
            p.shot_windup_frac = 0.0;
            p.trap_high = false;
            p.dribble_touch_cd = 0.0;
            p.possession_time = 0.0;
            p.ai_cached_target = Vec3::ZERO;
        }
        self.players[taker].pos = Vec3::new(pos.x - atk * 1.3, 0.0, 0.0);
        self.players[taker].facing = self.set_piece_aim;
        self.players[taker].action = PlayerAction::SetPiece;
        if team == 0 {
            // 守门员由 AI 自主开球，玩家光标留在最近场内球员
            self.active_home = self.nearest_field_player(0, pos);
        }
        self.push_banner("球门球", "GOAL KICK", [220, 238, 255], 1.2);
    }

    /// 门将自主分球目标选择（短传找空位边卫/后腰，大脚找中前场队员）。
    pub fn find_best_gk_target(&self, team: usize, long_kick: bool) -> Option<usize> {
        let gk_pos = self.players[team * 11].pos;
        let opp = 1 - team;
        let mut best = None;
        let mut best_score = -1e9f32;
        for slot in 1..11 {
            let i = team * 11 + slot;
            if !self.players[i].is_available() {
                continue;
            }
            let p = self.players[i].pos;
            let dist = p.dist_xz(gk_pos);
            if long_kick {
                if dist < 24.0 || dist > 58.0 {
                    continue;
                }
            } else if dist < 9.0 || dist > 30.0 {
                continue;
            }
            // 避开被对方紧逼的队友
            let mut min_opp = f32::MAX;
            for os in 1..11 {
                let oi = opp * 11 + os;
                if self.players[oi].is_available() {
                    min_opp = min_opp.min(self.players[oi].pos.dist_xz(p));
                }
            }
            let sc = min_opp.min(10.0) * 1.5 - if long_kick { (dist - 38.0).abs() * 0.1 } else { (dist - 16.0).abs() * 0.15 };
            if sc > best_score {
                best_score = sc;
                best = Some(i);
            }
        }
        best
    }

    fn nearest_field_player(&self, team: usize, pos: Vec3) -> usize {
        let mut best = team * 11 + 10;
        let mut best_d = f32::MAX;
        for slot in 1..11 {
            let i = team * 11 + slot;
            if !self.players[i].is_available() {
                continue;
            }
            let d = self.players[i].pos.dist_xz(pos);
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        best
    }

    pub fn step_players(&mut self, dt: f32) {
        let bp = self.ball.pos;
        for i in 0..22 {
            let p = &mut self.players[i];
            if !p.is_available() {
                continue;
            }
            p.kick_cd = (p.kick_cd - dt).max(0.0);
            p.one_two_sprint = (p.one_two_sprint - dt).max(0.0);
            p.dribble_touch_cd = (p.dribble_touch_cd - dt).max(0.0);
            p.knock_on_timer = (p.knock_on_timer - dt).max(0.0);
            p.dribble_kick_timer = (p.dribble_kick_timer - dt).max(0.0);
            p.bump_cd = (p.bump_cd - dt).max(0.0);
            p.ai_react_timer = (p.ai_react_timer - dt).max(0.0);
            if p.has_ball {
                p.possession_time += dt;
            } else {
                p.possession_time = 0.0;
            }
            if p.action_timer > 0.0 {
                p.action_timer = (p.action_timer - dt).max(0.0);
                if p.action_timer <= 0.0 && p.action != PlayerAction::GkHolding {
                    if matches!(p.action, PlayerAction::GkPickup | PlayerAction::GkDiveRecover) {
                        p.pos.y = 0.0;
                        p.vel.y = 0.0;
                        p.action = if p.has_ball {
                            PlayerAction::GkHolding
                        } else {
                            PlayerAction::Normal
                        };
                    } else if p.action == PlayerAction::GkDiving {
                        // 扑空或扑出底线后平滑进入倒地起身恢复，不瞬间变直立
                        p.action = PlayerAction::GkDiveRecover;
                        p.action_timer = GK_DIVE_RECOVER_DUR * 0.62;
                        p.pos.y = p.pos.y.max(0.0);
                        p.vel.y = p.vel.y.min(0.0);
                    } else {
                        if p.action == PlayerAction::Jumping {
                            p.pos.y = 0.0;
                            p.vel.y = 0.0;
                        }
                        if p.action == PlayerAction::ShotWindup {
                            p.shot_windup_frac = 0.0;
                        }
                        if p.action == PlayerAction::Trapping {
                            p.trap_high = false;
                        }
                        p.action = PlayerAction::Normal;
                    }
                }
            }
            match p.action {
                PlayerAction::GkDiveRecover => {
                    // 扑救落地缓冲与草皮滑行减速，保持真实重力下落
                    p.vel.x *= (-5.5 * dt).exp();
                    p.vel.z *= (-4.6 * dt).exp();
                    if p.pos.y > 0.0 || p.vel.y != 0.0 {
                        p.pos.y = (p.pos.y + p.vel.y * dt).max(0.0);
                        p.vel.y -= GRAVITY * dt * 0.85;
                        if p.pos.y == 0.0 {
                            p.vel.y = 0.0;
                        }
                    }
                    let relax = (-dt * 8.0).exp();
                    p.lean_pitch *= relax;
                    p.lean_roll *= relax;
                }
                PlayerAction::GkHolding => {
                    if p.pos.y > 0.0 || p.vel.y != 0.0 {
                        p.pos.y = (p.pos.y + p.vel.y * dt).max(0.0);
                        p.vel.y -= GRAVITY * dt * 0.85;
                        if p.pos.y == 0.0 {
                            p.vel.y = 0.0;
                        }
                    }
                    if p.vel.xz_len() < 5.5 {
                        p.stamina = (p.stamina + dt * 0.014 * p.max_stamina).min(1.0);
                    }
                }
                PlayerAction::GkPickup => {
                    // 门将蹲地捡球阶段稳住重心不滑行
                    p.vel = p.vel.scale((-8.0 * dt).exp());
                    let relax = (-dt * 8.0).exp();
                    p.lean_pitch *= relax;
                    p.lean_roll *= relax;
                }
                PlayerAction::Trapping => {
                    // 停球缓冲阶段轻度降速稳住重心
                    p.vel = p.vel.scale((-2.8 * dt).exp());
                }
                PlayerAction::ShotWindup => {
                    let relax = (-dt * 8.0).exp();
                    p.lean_pitch *= relax;
                    p.lean_roll *= relax;
                }
                PlayerAction::Sliding => {
                    p.vel = p.vel.scale((-3.2 * dt).exp());
                    let relax = (-dt * 8.0).exp();
                    p.lean_pitch *= relax;
                    p.lean_roll *= relax;
                }
                PlayerAction::Stumbled => {
                    p.vel = p.vel.scale((-6.0 * dt).exp());
                    let relax = (-dt * 8.0).exp();
                    p.lean_pitch *= relax;
                    p.lean_roll *= relax;
                }
                PlayerAction::Kicking => {
                    // 踢球随摆保持跑动惯性（仅轻微阻尼减速，不停步）
                    p.vel = p.vel.scale((-0.95 * dt).exp());
                    let relax = (-dt * 6.0).exp();
                    p.lean_pitch *= relax;
                    p.lean_roll *= relax;
                }
                PlayerAction::GkThrowing | PlayerAction::ThrowInRelease => {
                    // 手抛球/掷界外球随摆撑地减速惯性
                    p.vel = p.vel.scale((-4.2 * dt).exp());
                    let relax = (-dt * 8.0).exp();
                    p.lean_pitch *= relax;
                    p.lean_roll *= relax;
                }
                PlayerAction::Feint => {
                    p.vel = p.vel.scale((-2.2 * dt).exp());
                }
                PlayerAction::GkDiving => {
                    p.vel.z *= (-2.0 * dt).exp();
                    p.pos.y = (p.pos.y + p.vel.y * dt).max(0.0);
                    p.vel.y -= GRAVITY * dt * 0.7;
                    if p.pos.y == 0.0 {
                        p.vel.y = 0.0;
                    }
                }
                PlayerAction::Jumping => {
                    p.vel.x *= (-2.5 * dt).exp();
                    p.vel.z *= (-2.5 * dt).exp();
                    p.pos.y = (p.pos.y + p.vel.y * dt).max(0.0);
                    p.vel.y -= GRAVITY * dt * 0.85;
                    if p.pos.y == 0.0 {
                        p.vel.y = 0.0;
                    }
                }
                _ => {
                    // 非冲刺时缓慢恢复体力
                    if p.vel.xz_len() < 5.5 {
                        p.stamina = (p.stamina + dt * 0.014 * p.max_stamina).min(1.0);
                    }
                }
            }
            p.pos.x += p.vel.x * dt;
            p.pos.z += p.vel.z * dt;
            // 界外缓冲范围限制
            p.pos.x = p.pos.x.clamp(-PITCH_HALF_X - 3.5, PITCH_HALF_X + 3.5);
            p.pos.z = p.pos.z.clamp(-PITCH_HALF_Z - 3.5, PITCH_HALF_Z + 3.5);
            let spd = p.vel.xz_len();
            p.anim_speed = lerp(p.anim_speed, spd, (dt * 9.0).min(1.0));
            if p.role == PlayerRole::Gk {
                if spd > 0.15 {
                    p.anim_phase += dt * (3.2 + spd * 1.45);
                } else {
                    p.anim_phase += dt * 3.4; // 门将待机重心弹性微跳节奏
                }
            } else if spd > 0.25 {
                // 脚步相位速度匹配（治滑步）+ 三档步态（走路 swing 0.30 / 慢跑 0.64 / 冲刺 1.12）。
                // 角速度 ω = 4.2 + 0.58·v rad/s 用新步态的支撑相鞋底 FK 标定：0.8~7.8 m/s
                // 平均滑移 ~0.019m/帧（最大 ~0.029）；旧式 2.2+0.72v 在走路/慢跑段步频过慢。
                p.anim_phase += dt * (4.2 + 0.58 * spd);
            } else {
                p.anim_phase += dt * 1.6;
            }
        }

        // 球员间柔和分离 + 铲球犯规检查
        for i in 0..22 {
            if !self.players[i].is_available() {
                continue;
            }
            for j in (i + 1)..22 {
                if !self.players[j].is_available() {
                    continue;
                }
                let dx = self.players[j].pos.x - self.players[i].pos.x;
                let dz = self.players[j].pos.z - self.players[i].pos.z;
                let d2 = dx * dx + dz * dz;
                let min_d = PLAYER_RADIUS * 2.0;
                if d2 < min_d * min_d && d2 > 1e-6 {
                    let d = d2.sqrt();
                    let nx = dx / d;
                    let nz = dz / d;
                    let push = (min_d - d) * 0.5;
                    self.players[i].pos.x -= nx * push;
                    self.players[i].pos.z -= nz * push;
                    self.players[j].pos.x += nx * push;
                    self.players[j].pos.z += nz * push;

                    // 铲球命中判定（门将抱球受规则保护不可抢断）
                    if self.players[i].team != self.players[j].team {
                        if self.players[i].action == PlayerAction::Sliding
                            && self.players[j].action == PlayerAction::Normal
                        {
                            if self.players[j].has_ball && self.players[i].pos.dist_xz(bp) > 0.98 {
                                self.call_foul(i, j, true);
                                return;
                            } else if self.players[j].has_ball {
                                self.players[j].has_ball = false;
                                self.players[j].action = PlayerAction::Stumbled;
                                self.players[j].action_timer = 0.55;
                                self.ball.owner = None;
                                self.ball.vel = Vec3::new(nx * 6.5, 1.0, nz * 6.5);
                                self.ball.last_touch_team = self.players[i].team;
                                self.push_sfx(Sfx::KickSoft);
                            }
                        } else if self.players[j].action == PlayerAction::Sliding && self.players[i].action == PlayerAction::Normal {
                            if self.players[i].has_ball && self.players[j].pos.dist_xz(bp) > 0.98 {
                                self.call_foul(j, i, true);
                                return;
                            } else if self.players[i].has_ball {
                                self.players[i].has_ball = false;
                                self.players[i].action = PlayerAction::Stumbled;
                                self.players[i].action_timer = 0.55;
                                self.ball.owner = None;
                                self.ball.vel = Vec3::new(-nx * 6.5, 1.0, -nz * 6.5);
                                self.ball.last_touch_team = self.players[j].team;
                                self.push_sfx(Sfx::KickSoft);
                            }
                        } else if self.players[i].action == PlayerAction::Normal
                            && self.players[j].action == PlayerAction::Normal
                            && !self.players[i].has_ball
                            && !self.players[j].has_ball
                            && self.players[i].bump_cd <= 0.0
                            && self.players[j].bump_cd <= 0.0
                            && self.players[i].role != PlayerRole::Gk
                            && self.players[j].role != PlayerRole::Gk
                        {
                            // 阶段 3.3 无球贴身对抗动量交换：非铲球、双方正常跑动且迎面接近时，
                            // 按质量指数（防守/头球/速度派生）做一维冲量碰撞（e=0.10），
                            // 轻的一方被顶开更远且可能踉跄；**不改变球权**。
                            // 持球人/上抢者的贴身碰撞仍走既有抢断、护球与概率判定（避免破坏自动逼抢手感）。
                            let (vix, viz) = (self.players[i].vel.x, self.players[i].vel.z);
                            let (vjx, vjz) = (self.players[j].vel.x, self.players[j].vel.z);
                            let closing = (vix - vjx) * nx + (viz - vjz) * nz;
                            if closing > 2.4 {
                                let mi = self.players[i].mass_index();
                                let mj = self.players[j].mass_index();
                                let jimp = (1.0 + 0.10) * closing / (1.0 / mi + 1.0 / mj);
                                let di = jimp / mi;
                                let dj = jimp / mj;
                                self.players[i].vel.x -= nx * di;
                                self.players[i].vel.z -= nz * di;
                                self.players[j].vel.x += nx * dj;
                                self.players[j].vel.z += nz * dj;
                                self.players[i].bump_cd = 0.85;
                                self.players[j].bump_cd = 0.85;
                                if di > 1.0 && mi < mj {
                                    self.players[i].action = PlayerAction::Stumbled;
                                    self.players[i].action_timer = 0.40;
                                }
                                if dj > 1.0 && mj <= mi {
                                    self.players[j].action = PlayerAction::Stumbled;
                                    self.players[j].action_timer = 0.40;
                                }
                                if di > 1.0 || dj > 1.0 {
                                    self.push_sfx(Sfx::KickSoft);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn step_ball_physics(&mut self, dt: f32, ignore_out_of_bounds: bool) {
        if let Some(owner) = self.ball.owner {
            let p_pos = self.players[owner].pos;
            let p_vel = self.players[owner].vel;
            let p_fwd = self.players[owner].forward();
            let p_action = self.players[owner].action;
            let p_action_timer = self.players[owner].action_timer;
            let p_dribble = self.players[owner].dribble;
            let p_touch_cd = self.players[owner].dribble_touch_cd;
            let p_intent = self.players[owner].dribble_intent;
            let p_knock_on = self.players[owner].knock_on_timer > 0.0;
            let p_dive_dir = self.players[owner].dive_dir;

            if p_action == PlayerAction::GkDiveRecover {
                // 扑救倒地缓冲→滚膝起身→站立抱胸：球全程紧贴门将手套并随起身平滑升至胸前
                let u = (1.0 - (p_action_timer / GK_DIVE_RECOVER_DUR).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                let smooth = |x: f32| {
                    let t = x.clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                let (z_off, fwd_off, y_off) = if u < 0.34 {
                    let s = smooth(u / 0.34);
                    (p_dive_dir * lerp(0.84, 0.36, s), lerp(0.24, 0.34, s), lerp(0.58, 0.36, s))
                } else if u < 0.68 {
                    let s = smooth((u - 0.34) / 0.34);
                    (p_dive_dir * lerp(0.36, 0.10, s), lerp(0.34, 0.44, s), lerp(0.36, 0.72, s))
                } else {
                    let s = smooth((u - 0.68) / 0.32);
                    (p_dive_dir * lerp(0.10, 0.0, s), lerp(0.44, 0.34, s), lerp(0.72, 1.18, s))
                };
                let target = Vec3::new(
                    p_pos.x + p_fwd.x * fwd_off,
                    (p_pos.y + y_off).max(BALL_RADIUS),
                    p_pos.z + p_fwd.z * fwd_off + z_off,
                );
                self.ball.pos = self.ball.pos.lerp(target, (dt * 24.0).min(1.0));
                self.ball.vel = p_vel;
                return;
            }
            if p_action == PlayerAction::GkPickup {
                // 门将蹲地捡球：先贴草皮双手兜起，再随起身平滑抱至胸前
                let u = (1.0 - (p_action_timer / 0.58).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                let (ball_y, fwd_off) = if u < 0.44 {
                    let scoop_t = u / 0.44;
                    (BALL_RADIUS + scoop_t * 0.08, 0.46 - scoop_t * 0.04)
                } else {
                    let r = ((u - 0.44) / 0.56).clamp(0.0, 1.0);
                    let s = r * r * (3.0 - 2.0 * r);
                    (lerp(0.30, 1.18, s), lerp(0.42, 0.34, s))
                };
                let target = Vec3::new(p_pos.x + p_fwd.x * fwd_off, p_pos.y + ball_y, p_pos.z + p_fwd.z * fwd_off);
                self.ball.pos = self.ball.pos.lerp(target, (dt * 24.0).min(1.0));
                self.ball.vel = p_vel;
                return;
            }
            if p_action == PlayerAction::GkHolding {
                // 守门员抱球稳稳举在胸前双手之间，停止地面滚动（高空跃起落地时平滑收至胸前）
                let y_lift = if p_pos.y > 0.05 { (p_pos.y * 0.25).min(0.28) } else { 0.0 };
                let target = Vec3::new(p_pos.x + p_fwd.x * 0.34, p_pos.y + 1.18 + y_lift, p_pos.z + p_fwd.z * 0.34);
                self.ball.pos = self.ball.pos.lerp(target, (dt * 26.0).min(1.0));
                self.ball.vel = p_vel;
                return;
            }

            if p_action == PlayerAction::Trapping {
                // 真实停球缓冲与高空回落过程（重力落体 + 草皮摩擦缓冲，不强制瞬移夹持）
                self.ball.vel.y -= GRAVITY * dt;
                // 脚部缓冲吸能：球的水平速度跟随球员重心同步减速（相对速度快速衰减），
                // 球员收脚刹停时球也同步停住，不再带着惯性从脚边弹开。
                let rel_x = self.ball.vel.x - p_vel.x;
                let rel_z = self.ball.vel.z - p_vel.z;
                let absorb = (-dt * 22.0).exp();
                self.ball.vel.x = p_vel.x + rel_x * absorb;
                self.ball.vel.z = p_vel.z + rel_z * absorb;
                let fric = (-dt * 3.5).exp();
                self.ball.vel.x *= fric;
                self.ball.vel.z *= fric;
                self.ball.pos = self.ball.pos.add(self.ball.vel.scale(dt));
                if self.ball.pos.y < BALL_RADIUS {
                    self.ball.pos.y = BALL_RADIUS;
                    if self.ball.vel.y < -0.9 {
                        self.ball.vel.y = -self.ball.vel.y * 0.34;
                    } else {
                        self.ball.vel.y = 0.0;
                    }
                }
                let rel = self.ball.pos.sub(p_pos);
                let d = rel.xz_len();
                if d > 2.25 {
                    self.players[owner].has_ball = false;
                    self.ball.owner = None;
                }
            } else if p_action == PlayerAction::ShotWindup {
                // 射门蓄力引腿期间球随跑动惯性保持在击球脚前，避免高速跑射时球被甩在身后
                let p_spd = p_vel.xz_len();
                let stride_dir = if p_spd > 0.6 {
                    Vec3::new(p_vel.x, 0.0, p_vel.z).scale(1.0 / p_spd)
                } else {
                    p_fwd
                };
                let lead_dir = stride_dir.scale(0.65).add(p_fwd.scale(0.35)).normalize_or(p_fwd);
                let lead_dist = (0.50 + p_spd * 0.05).clamp(0.50, 0.85);
                let target = Vec3::new(
                    p_pos.x + lead_dir.x * lead_dist,
                    BALL_RADIUS,
                    p_pos.z + lead_dir.z * lead_dist,
                );
                let fric = (-dt * 1.6).exp();
                self.ball.vel.x *= fric;
                self.ball.vel.z *= fric;
                self.ball.pos = self.ball.pos.add(self.ball.vel.scale(dt));
                if self.ball.pos.y < BALL_RADIUS {
                    self.ball.pos.y = BALL_RADIUS;
                    self.ball.vel.y = 0.0;
                }
                let d_to_ball = p_pos.dist_xz(self.ball.pos);
                if d_to_ball <= 1.65 {
                    self.ball.pos = self.ball.pos.lerp(target, (dt * 10.0).min(1.0));
                    self.ball.vel.x = lerp(self.ball.vel.x, p_vel.x, (dt * 8.0).min(1.0));
                    self.ball.vel.z = lerp(self.ball.vel.z, p_vel.z, (dt * 8.0).min(1.0));
                }
            } else {
                // 离散式踢球推进盘带（WE2002 手感）：踢出 → 草皮自由滚动 → 追上再踢 / 变向一脚扣球
                if self.ball.pos.y > BALL_RADIUS || self.ball.vel.y > 0.01 {
                    self.ball.vel.y -= GRAVITY * dt;
                }
                let fric = (-dt * 1.45).exp();
                self.ball.vel.x *= fric;
                self.ball.vel.z *= fric;
                let hs = self.ball.vel.xz_len();
                if hs > 0.01 {
                    let decel = (hs - 0.45 * dt).max(0.0) / hs;
                    self.ball.vel.x *= decel;
                    self.ball.vel.z *= decel;
                }
                self.ball.pos = self.ball.pos.add(self.ball.vel.scale(dt));
                if self.ball.pos.y < BALL_RADIUS {
                    self.ball.pos.y = BALL_RADIUS;
                    if self.ball.vel.y < -0.9 {
                        self.ball.vel.y = -self.ball.vel.y * 0.35;
                    } else {
                        self.ball.vel.y = 0.0;
                    }
                }

                let p_spd = p_vel.xz_len();
                if p_spd > 0.45 || p_intent.xz_len() > 0.1 {
                    let move_dir = if p_spd > 0.45 {
                        Vec3::new(p_vel.x, 0.0, p_vel.z).scale(1.0 / p_spd)
                    } else if p_intent.xz_len() > 0.1 {
                        p_intent
                    } else {
                        p_fwd
                    };
                    let intent_dir = if p_intent.xz_len() > 0.1 {
                        p_intent
                    } else {
                        move_dir
                    };
                    let turn_align = move_dir.dot(intent_dir).clamp(-1.0, 1.0);
                    let ctrl_dir = intent_dir;
                    let right_dir = Vec3::new(-ctrl_dir.z, 0.0, ctrl_dir.x);
                    let mut rel = Vec3::new(self.ball.pos.x - p_pos.x, 0.0, self.ball.pos.z - p_pos.z);
                    let mut d_to_ball = rel.xz_len();
                    let mut d_ahead = rel.dot(ctrl_dir);
                    let mut d_lat = rel.dot(right_dir);

                    // 极小刚体防穿模（单帧最大推出 <= 0.08m，绝不穿越身体直径瞬移）
                    if d_to_ball < 0.34 {
                        let out_dir = if d_to_ball > 0.02 {
                            rel.scale(1.0 / d_to_ball)
                        } else {
                            right_dir
                        };
                        let push = (0.34 - d_to_ball).min(0.08);
                        self.ball.pos.x += out_dir.x * push;
                        self.ball.pos.z += out_dir.z * push;
                        rel = Vec3::new(self.ball.pos.x - p_pos.x, 0.0, self.ball.pos.z - p_pos.z);
                        d_to_ball = rel.xz_len();
                        d_ahead = rel.dot(ctrl_dir);
                        d_lat = rel.dot(right_dir);
                    }

                    if !p_knock_on {
                        let ball_spd = self.ball.vel.xz_len();
                        let ball_dir = if ball_spd > 0.35 {
                            Vec3::new(self.ball.vel.x, 0.0, self.ball.vel.z).scale(1.0 / ball_spd)
                        } else {
                            ctrl_dir
                        };
                        let ball_align = ball_dir.dot(ctrl_dir);

                        // 有效草皮阻尼常数（对应 exp(-1.45*dt) + 0.45*dt 滚阻）
                        let k_eff = 1.54f32;
                        let off_line = d_lat.abs() > 0.26;
                        // A) 变向/折返/回正离散弹道扣球：精准踢向未来脚前中轴线 (d_lat = 0)，绝不平行跑偏
                        let need_turn_kick = turn_align < 0.82
                            || ball_align < 0.82
                            || off_line
                            || d_ahead < 0.48;
                        let turn_cd_ready = if turn_align < 0.65 || ball_align < 0.65 {
                            p_touch_cd <= 0.24
                        } else if d_lat.abs() > 0.42 {
                            p_touch_cd <= 0.14
                        } else {
                            p_touch_cd <= 0.0
                        };
                        let catch_d = if p_spd < 4.0 {
                            0.62
                        } else if p_spd <= 5.8 {
                            0.66
                        } else {
                            0.70
                        };

                        let reach_turn = if turn_align < 0.72 || ball_align < 0.65 {
                            1.38
                        } else if off_line {
                            1.28
                        } else {
                            1.12
                        };
                        if d_to_ball <= reach_turn && need_turn_kick && turn_cd_ready {
                            let t_cut = if p_spd < 4.0 {
                                0.44
                            } else if p_spd <= 5.8 {
                                0.50
                            } else {
                                0.54
                            };
                            let l_catch = if p_spd < 4.0 {
                                0.58
                            } else if p_spd <= 5.8 {
                                0.64
                            } else {
                                0.70
                            };
                            let v_along = p_vel.dot(ctrl_dir);
                            let v_perp = p_vel.dot(right_dir);
                            // 低速（刚接球停稳/刚转身）且球在身后或侧后：按冲刺加速预估 t_cut 内前移，
                            // 把球拨到新方向身前；否则球会被踢在身后，随后被加速的身体追上顶在身后。
                            let low_speed_turn = p_spd < 4.0 && (d_ahead < 0.10 || d_lat.abs() > 0.30);
                            let p_spd_est = if low_speed_turn {
                                let cap = self.players[owner].move_speed_cap(true, false);
                                let reach = (p_spd + 13.0 * t_cut).min(cap);
                                0.5 * (p_spd + reach)
                            } else {
                                (v_along * 0.65 + p_spd * 0.35 * turn_align.max(0.0)).max(0.0)
                            };
                            // 计入玩家惯性制动期间的侧向滑移，避免 90° 转直后球落在弯道内侧形成平行滚偏
                            let lat_drift = (v_perp * 0.12).clamp(-0.40, 0.40);
                            let mut future_pt = Vec3::new(
                                p_pos.x
                                    + ctrl_dir.x * (p_spd_est * t_cut + l_catch)
                                    + right_dir.x * lat_drift,
                                BALL_RADIUS,
                                p_pos.z
                                    + ctrl_dir.z * (p_spd_est * t_cut + l_catch)
                                    + right_dir.z * lat_drift,
                            );
                            if d_ahead < 0.16 && d_lat.abs() < 0.28 {
                                let side = if d_lat >= 0.0 { 1.0 } else { -1.0 };
                                // 球在正后方且刚转身：给一点体侧偏移绕开身体碰撞半径，不再被顶在身后
                                let side_off = if low_speed_turn { 0.90 } else { 0.22 };
                                future_pt.x += right_dir.x * side * side_off;
                                future_pt.z += right_dir.z * side * side_off;
                            }
                            let disp = Vec3::new(
                                future_pt.x - self.ball.pos.x,
                                0.0,
                                future_pt.z - self.ball.pos.z,
                            );
                            let drag_fac = k_eff / (1.0 - (-k_eff * t_cut).exp());
                            let mut kv = disp.scale(drag_fac);
                            let fwd_floor = if turn_align < 0.50 { 2.4 } else { 4.0 };
                            let kv_fwd = kv.dot(ctrl_dir);
                            if kv_fwd < fwd_floor {
                                kv = kv.add(ctrl_dir.scale(fwd_floor - kv_fwd));
                            }
                            let spd = kv.xz_len();
                            let min_s = if low_speed_turn {
                                5.0
                            } else if turn_align < 0.50 {
                                2.8
                            } else if p_spd < 4.0 {
                                4.2
                            } else {
                                5.4
                            };
                            let max_s = if low_speed_turn {
                                9.6
                            } else if turn_align < 0.25 {
                                5.6
                            } else if p_spd < 4.0 {
                                6.6
                            } else if p_spd <= 5.8 {
                                9.2
                            } else {
                                10.6
                            };
                            if spd > 1e-4 {
                                kv = kv.scale(spd.clamp(min_s, max_s) / spd);
                            }
                            self.ball.vel = Vec3::new(kv.x, self.ball.vel.y.max(0.0), kv.z);
                            self.players[owner].dribble_kick_timer = 0.16;
                            self.players[owner].dribble_touch_cd =
                                (0.24 + (p_spd / 8.0) * 0.08 - p_dribble * 0.04).clamp(0.18, 0.30);
                        } else if d_to_ball <= 1.05 && d_ahead <= catch_d && p_touch_cd <= 0.0 {
                            // B) 直线离散前踢推进（踢出 1.0..1.4m 后自由滚动减速，横向残余偏差按弹道收敛回中轴）
                            let delta_v = if p_spd < 4.0 {
                                2.15 + (1.0 - p_dribble) * 0.25
                            } else if p_spd <= 5.8 {
                                3.05 + (p_spd - 4.0) * 0.32
                            } else {
                                3.85 + (p_spd - 5.8) * 0.42
                            };
                            let v_fwd = p_spd + delta_v;
                            let lat_fac = k_eff / (1.0 - (-k_eff * 0.62).exp());
                            let v_lat = (-d_lat * lat_fac).clamp(-2.8, 2.8);
                            self.ball.vel = Vec3::new(
                                ctrl_dir.x * v_fwd + right_dir.x * v_lat,
                                self.ball.vel.y.max(0.0),
                                ctrl_dir.z * v_fwd + right_dir.z * v_lat,
                            );
                            self.players[owner].dribble_kick_timer = 0.16;
                            self.players[owner].dribble_touch_cd =
                                (0.28 + (p_spd / 8.0) * 0.10 - p_dribble * 0.04).clamp(0.22, 0.38);
                        } else if d_to_ball > reach_turn
                            && d_to_ball <= 1.75
                            && (turn_align < 0.55 || d_lat.abs() > 0.45)
                            && p_touch_cd <= 0.0
                        {
                            // AI/急转/平行球过渡缓冲：轻微制动球速便于跨步踩上再一脚扣回身前中轴
                            let brake = (-dt * 4.5).exp();
                            self.ball.vel.x *= brake;
                            self.ball.vel.z *= brake;
                        }

                        // 前进走廊横向物理约束：转直跑后仅收拢横向分量至中轴线，保留离散前踢滚出节奏
                        if turn_align >= 0.72 && d_to_ball <= 1.65 {
                            let vb_fwd = self.ball.vel.dot(ctrl_dir);
                            let vb_lat = self.ball.vel.dot(right_dir);
                            if d_lat.abs() > 0.20 || (d_lat.abs() > 0.12 && d_lat * vb_lat > 0.0) {
                                let want_lat = (-d_lat * 4.8).clamp(-3.8, 3.8);
                                let new_lat = lerp(vb_lat, want_lat, (dt * 10.0).min(1.0));
                                self.ball.vel.x = ctrl_dir.x * vb_fwd + right_dir.x * new_lat;
                                self.ball.vel.z = ctrl_dir.z * vb_fwd + right_dir.z * new_lat;
                            }
                        }
                    }

                    // C) 仅当严重脱脚（如重趟球后超过 2.65m）时释放球权
                    if d_to_ball > 2.65 {
                        self.players[owner].has_ball = false;
                        self.ball.owner = None;
                    }
                } else {
                    let rel = Vec3::new(self.ball.pos.x - p_pos.x, 0.0, self.ball.pos.z - p_pos.z);
                    let mut d_to_ball = rel.xz_len();
                    if d_to_ball < 0.34 {
                        let out_dir = if d_to_ball > 0.02 {
                            rel.scale(1.0 / d_to_ball)
                        } else {
                            p_fwd
                        };
                        let push = (0.34 - d_to_ball).min(0.08);
                        self.ball.pos.x += out_dir.x * push;
                        self.ball.pos.z += out_dir.z * push;
                        d_to_ball = Vec3::new(self.ball.pos.x - p_pos.x, 0.0, self.ball.pos.z - p_pos.z).xz_len();
                    }
                    if d_to_ball <= 0.90 {
                        // 原地停稳踩球刹车（零反向磁吸）
                        let damp = (-11.0 * dt).exp();
                        self.ball.vel.x *= damp;
                        self.ball.vel.z *= damp;
                    } else if d_to_ball > 2.65 {
                        self.players[owner].has_ball = false;
                        self.ball.owner = None;
                    }
                }
            }

            let roll_speed = self.ball.vel.xz_len();
            if roll_speed > 0.1 {
                let axis = Vec3::new(self.ball.vel.z, 0.0, -self.ball.vel.x).normalize_or(Vec3::X);
                self.ball.rot = Quat::axis_angle(axis, roll_speed * dt / BALL_RADIUS)
                    .mul(self.ball.rot)
                    .normalize();
            }
            return;
        }

        // 自由球飞行/弹跳/滚动：统一走 physics.rs 内核（二次阻力 + 阻力危机 + Magnus +
        // 旋减 + 无旋扰动 + 高速子步 + 草皮弹跳滚动），与传球/射门求解、落点预测同源。
        let prev_bp = self.ball.pos;
        let prev_x = prev_bp.x;
        physics::step_ball_free(&mut self.ball, dt, &self.ball_tuning);

        // 球门柱与横梁碰撞（两端球门）：连续扫掠 + 迭代求解，详见 `resolve_goal_frame`。
        // 早期实现把命中点直接放在碰撞半径边界（二分值略偏内侧），下一帧起点因此被
        // 判成「已在柱体内」而返回起点，球位被逐帧钉回原地卡在门柱/横梁上；这里统一
        // 求解三根胶囊、沿法线推出皮肤层、贴柱只消去法向分量不再反复弹跳。
        for side in [-1.0f32, 1.0f32] {
            let (np, nv, hit_post) = resolve_goal_frame(prev_bp, self.ball.pos, self.ball.vel, dt, side);
            self.ball.pos = np;
            self.ball.vel = nv;
            if hit_post && self.post_hit_cd <= 0.0 {
                self.push_sfx(Sfx::PostHit);
                self.push_sfx(Sfx::CrowdOoh);
                self.post_hit_cd = 0.25;
            }

            // 球门网（侧网/顶网/后网）连续扫掠碰撞：内外两侧都拦截，高速球不穿网
            if let Some((np, nv)) = sweep_goal_net(prev_bp, self.ball.pos, self.ball.vel, side) {
                self.ball.pos = np;
                self.ball.vel = nv;
                if self.net_ripple_amp < 0.2 {
                    self.net_ripple_team = Some(if side > 0.0 { 1 } else { 0 });
                    self.net_ripple_pos = np;
                    self.net_ripple_amp = 0.65;
                    self.net_ripple_time = 0.0;
                    self.push_sfx(Sfx::NetSwish);
                }
            }

            // 球门网内部阻尼与波纹（兜底：处理已嵌在网内的静止/低速球）
            let in_goal_mouth = self.ball.pos.z.abs() < GOAL_HALF_Z - BALL_RADIUS * 0.4
                && self.ball.pos.y < GOAL_HEIGHT - BALL_RADIUS * 0.3;
            let past_line = if side > 0.0 {
                self.ball.pos.x > PITCH_HALF_X + BALL_RADIUS * 0.5
            } else {
                self.ball.pos.x < -PITCH_HALF_X - BALL_RADIUS * 0.5
            };
            if in_goal_mouth && past_line {
                // 碰后网 / 侧网 / 顶网
                let back_x = side * (PITCH_HALF_X + GOAL_DEPTH - BALL_RADIUS);
                let mut hit_net = false;
                if (side > 0.0 && self.ball.pos.x > back_x) || (side < 0.0 && self.ball.pos.x < back_x) {
                    self.ball.pos.x = back_x;
                    self.ball.vel.x = -self.ball.vel.x * 0.18;
                    self.ball.vel.z *= 0.45;
                    hit_net = true;
                }
                if self.ball.pos.z.abs() > GOAL_HALF_Z - BALL_RADIUS {
                    self.ball.pos.z = self.ball.pos.z.signum() * (GOAL_HALF_Z - BALL_RADIUS);
                    self.ball.vel.z *= -0.2;
                    hit_net = true;
                }
                if self.ball.pos.y > GOAL_HEIGHT - BALL_RADIUS {
                    self.ball.pos.y = GOAL_HEIGHT - BALL_RADIUS;
                    self.ball.vel.y *= -0.2;
                    hit_net = true;
                }
                if hit_net && self.net_ripple_amp < 0.2 {
                    self.net_ripple_team = Some(if side > 0.0 { 1 } else { 0 });
                    self.net_ripple_pos = self.ball.pos;
                    self.net_ripple_amp = 0.65;
                    self.net_ripple_time = 0.0;
                    self.push_sfx(Sfx::NetSwish);
                }
            }
        }

        if ignore_out_of_bounds {
            return;
        }

        // 进球判定（整球越过门线）
        if self.phase == MatchPhase::Playing || self.phase == MatchPhase::PenaltyShootout {
            for side in [-1.0f32, 1.0f32] {
                let crossed = if side > 0.0 {
                    prev_x <= PITCH_HALF_X + BALL_RADIUS * 0.3 && self.ball.pos.x > PITCH_HALF_X + BALL_RADIUS * 0.3
                } else {
                    prev_x >= -PITCH_HALF_X - BALL_RADIUS * 0.3 && self.ball.pos.x < -PITCH_HALF_X - BALL_RADIUS * 0.3
                };
                if crossed
                    && self.ball.pos.z.abs() < GOAL_HALF_Z - BALL_RADIUS * 0.25
                    && self.ball.pos.y < GOAL_HEIGHT - BALL_RADIUS * 0.2
                {
                    let scoring_team = if side * self.home_attack_dir > 0.0 { 0 } else { 1 };
                    self.ball.in_goal = Some(scoring_team);
                    if self.cfg.practice_mode {
                        if scoring_team == 0 && self.practice_reset_timer <= 0.0 {
                            self.practice_goals += 1;
                            self.push_sfx(Sfx::CrowdCheer);
                            self.push_sfx(Sfx::NetSwish);
                            self.push_banner("GOAL!", "精彩破门！即将重置", [255, 224, 56], 1.4);
                            self.practice_reset_timer = 1.35;
                        }
                    } else if self.phase == MatchPhase::Playing {
                        self.trigger_goal(scoring_team);
                    }
                    return;
                }
            }
        }

        // 出界判定：练习模式自动重置球位；正式比赛触发界外球/角球/球门球
        if self.phase == MatchPhase::Playing {
            if self.cfg.practice_mode {
                if (self.ball.pos.z.abs() > PITCH_HALF_Z + 0.5 || self.ball.pos.x.abs() > PITCH_HALF_X + 0.8)
                    && self.practice_reset_timer <= 0.0
                {
                    self.practice_reset_timer = 0.65;
                    self.push_banner("球出界", "即将重置球位", [190, 220, 255], 0.7);
                }
            } else if self.ball.pos.z.abs() > PITCH_HALF_Z + BALL_RADIUS {
                let side_z = self.ball.pos.z;
                let bx = self.ball.pos.x;
                let team = 1 - self.ball.last_touch_team;
                self.push_sfx(Sfx::WhistleShort);
                self.start_throw_in(team, bx, side_z);
            } else if self.ball.pos.x.abs() > PITCH_HALF_X + BALL_RADIUS * 1.1 {
                let side = self.ball.pos.x.signum();
                let side_z = self.ball.pos.z;
                // 判断哪支队伍防守此底线
                let defending_team = if side * self.home_attack_dir > 0.0 { 1 } else { 0 };
                self.push_sfx(Sfx::WhistleShort);
                if self.ball.last_touch_team == defending_team {
                    self.start_corner_kick(1 - defending_team, side_z);
                } else {
                    self.start_goal_kick(defending_team);
                }
            }
        }
    }

    fn trigger_goal(&mut self, scoring_team: usize) {
        self.score[scoring_team] += 1;
        self.replay_goal_team = scoring_team;
        let scorer = self
            .ball
            .last_touch_player
            .filter(|&i| i / 11 == scoring_team)
            .unwrap_or(scoring_team * 11 + 10);
        self.last_scorer = Some(scorer);
        let minute = ((self.match_clock_secs / 60.0).floor() as u32 + 1).min(120);
        let s_name = self.players[scorer].name;
        let s_num = self.players[scorer].number;
        self.goals.push(GoalEvent {
            team: scoring_team,
            scorer_name: s_name,
            scorer_num: s_num,
            minute,
            is_penalty: self.last_set_piece == SetPieceKind::PenaltyKick,
        });
        self.phase = MatchPhase::GoalScored;
        self.phase_timer = 2.6;
        self.pending_shot = None;
        self.crowd_excitement = 1.0;
        self.push_sfx(Sfx::CrowdCheer);
        self.push_sfx(Sfx::WhistleShort);
        let tname = if scoring_team == 0 {
            self.home_def().name_zh
        } else {
            self.away_def().name_zh
        };
        self.push_banner(
            "GOAL!",
            format!("{tname}  #{s_num} {s_name}  {minute}'"),
            [255, 224, 56],
            2.8,
        );
    }

    pub fn resolve_ball_interactions(&mut self, _dt: f32, prev_bp: Vec3) {
        if let Some(owner) = self.ball.owner {
            self.pass_receiver = None;
            self.pass_lead_pos = None;
            // 单刀突入禁区：守门员出击正面扑抱抢下皮球
            let o_team = owner / 11;
            if self.players[owner].role != PlayerRole::Gk && self.players[owner].action != PlayerAction::GkHolding {
                let def_team = 1 - o_team;
                let gk_idx = def_team * 11;
                let own_gx = self.own_goal_x(def_team);
                let bp = self.ball.pos;
                let in_box = (bp.x - own_gx).abs() < PENALTY_BOX_X && bp.z.abs() < PENALTY_BOX_HALF_Z;
                if in_box && self.players[gk_idx].kick_cd <= 0.0 && self.players[gk_idx].pos.dist_xz(bp) < 0.86 {
                    let smother_p = (0.55 + self.players[gk_idx].gk * 0.35 - self.players[owner].dribble * 0.25).clamp(0.35, 0.88);
                    if self.rng.f32() < smother_p {
                        let push_dir = self.players[owner].pos.sub(self.players[gk_idx].pos).normalize_or(Vec3::new(self.attack_dir(def_team), 0.0, 0.0));
                        self.players[owner].has_ball = false;
                        self.players[owner].action = PlayerAction::Stumbled;
                        self.players[owner].action_timer = 0.45;
                        self.players[owner].pos = self.players[owner].pos.add(push_dir.scale(0.65));
                        self.ball.owner = Some(gk_idx);
                        self.ball.pass_team = None;
                        self.ball.offside_mask = 0;
                        self.ball.was_shot = false;
                        self.ball.last_touch_team = def_team;
                        self.ball.last_touch_player = Some(gk_idx);
                        let to_ball = bp.sub(self.players[gk_idx].pos);
                        if to_ball.xz_len() > 0.15 {
                            self.players[gk_idx].facing = to_ball.z.atan2(to_ball.x);
                        }
                        self.players[gk_idx].has_ball = true;
                        if self.players[gk_idx].action == PlayerAction::GkDiving {
                            self.players[gk_idx].action = PlayerAction::GkDiveRecover;
                            self.players[gk_idx].action_timer = GK_DIVE_RECOVER_DUR;
                            self.players[gk_idx].vel = self.players[gk_idx].vel.scale(0.5);
                            self.ball.pos = Vec3::new(bp.x, BALL_RADIUS.max(bp.y), bp.z);
                        } else if bp.y < 0.72 {
                            self.players[gk_idx].action = PlayerAction::GkPickup;
                            self.players[gk_idx].action_timer = 0.58;
                            self.players[gk_idx].pos.y = 0.0;
                            self.players[gk_idx].vel = Vec3::ZERO;
                            self.ball.pos = Vec3::new(bp.x, BALL_RADIUS.max(bp.y), bp.z);
                        } else {
                            self.players[gk_idx].action = PlayerAction::GkHolding;
                            self.players[gk_idx].action_timer = 0.36;
                            self.players[gk_idx].pos.y = 0.0;
                            self.players[gk_idx].vel = Vec3::ZERO;
                        }
                        self.players[gk_idx].kick_cd = 0.14;
                        self.gk_hold_timer = 0.0;
                        self.push_sfx(Sfx::KickSoft);
                    } else {
                        self.players[gk_idx].kick_cd = 0.35;
                    }
                }
            }
            return;
        }
        if self.ball.pass_team.is_none() || (self.ball.vel.xz_len() < 1.0 && self.ball.pos.y < 0.35) {
            self.pass_receiver = None;
            self.pass_lead_pos = None;
        }
        let bp = self.ball.pos;
        for i in 0..22 {
            let p_red = !self.players[i].is_available();
            let p_kick_cd = self.players[i].kick_cd;
            let p_action = self.players[i].action;
            if p_red || p_kick_cd > 0.0 || matches!(p_action, PlayerAction::Stumbled | PlayerAction::GkDiveRecover) {
                continue;
            }
            let p_team = self.players[i].team;
            let p_pos = self.players[i].pos;
            let p_fwd = self.players[i].forward();
            let p_dive_dir = self.players[i].dive_dir;
            let p_gk = self.players[i].gk;
            let is_gk = self.players[i].role == PlayerRole::Gk;
            let is_friendly_pass = self.ball.pass_team == Some(p_team);

            let hit_pos = if is_gk && p_action == PlayerAction::GkDiving {
                // 扑救守门员：躯干竖直胶囊（覆盖贴身高/低球）+ 沿扑救方向的手臂胶囊连续碰撞检测，
                // 让侧扑既能封住远角地面球，也能摸到球门上角（旧版斜向细胶囊贴身处只到 1.1m 高）。
                let torso_a = Vec3::new(p_pos.x, p_pos.y + 0.25, p_pos.z);
                let torso_b = Vec3::new(p_pos.x, p_pos.y + 1.55, p_pos.z);
                let hi_a = Vec3::new(p_pos.x, p_pos.y + 1.25, p_pos.z);
                let hi_b = Vec3::new(p_pos.x, p_pos.y + 1.12, p_pos.z + p_dive_dir * 0.95);
                let lo_a = Vec3::new(p_pos.x, p_pos.y + 0.85, p_pos.z);
                let lo_b = Vec3::new(p_pos.x, p_pos.y + 0.42, p_pos.z + p_dive_dir * 0.95);
                swept_ball_hits_capsule(prev_bp, bp, torso_a, torso_b, 0.28 + BALL_RADIUS)
                    .or_else(|| {
                        swept_ball_hits_capsule(prev_bp, bp, hi_a, hi_b, 0.26 + BALL_RADIUS)
                    })
                    .or_else(|| {
                        swept_ball_hits_capsule(prev_bp, bp, lo_a, lo_b, 0.26 + BALL_RADIUS)
                    })
            } else if !is_gk && p_action == PlayerAction::Sliding {
                // 滑铲球员：沿伸直脚尖方向胶囊体检测
                let cap_a = Vec3::new(p_pos.x, 0.24, p_pos.z);
                let cap_b = Vec3::new(p_pos.x + p_fwd.x * 0.82, 0.26, p_pos.z + p_fwd.z * 0.82);
                swept_ball_hits_capsule(prev_bp, bp, cap_a, cap_b, 0.18 + BALL_RADIUS)
            } else if is_gk {
                let contact_bp = closest_ball_xz_on_segment(p_pos, prev_bp, bp);
                let max_y = if p_action == PlayerAction::Jumping {
                    p_pos.y + 2.38
                } else {
                    2.12
                };
                let fwd_dot = contact_bp.sub(p_pos).normalize_or_zero().dot(p_fwd);
                let reach = if fwd_dot > 0.25 { 0.82 } else { 0.64 };
                if contact_bp.y <= max_y && p_pos.dist_xz(contact_bp) < reach {
                    Some(contact_bp)
                } else {
                    None
                }
            } else {
                let contact_bp = closest_ball_xz_on_segment(p_pos, prev_bp, bp);
                let max_y = if p_action == PlayerAction::Jumping {
                    p_pos.y + 2.08
                } else {
                    1.88
                };
                let reach = if contact_bp.y > 0.72 {
                    0.28 + BALL_RADIUS
                } else {
                    let fwd_dot = contact_bp.sub(p_pos).normalize_or_zero().dot(p_fwd);
                    if is_friendly_pass {
                        if fwd_dot > 0.30 { 0.68 } else { 0.54 }
                    } else if fwd_dot > 0.30 {
                        0.62
                    } else {
                        0.48
                    }
                };
                if contact_bp.y <= max_y && p_pos.dist_xz(contact_bp) < reach {
                    Some(contact_bp)
                } else {
                    None
                }
            };

            if let Some(hit_pos) = hit_pos {
                // 越位判定（仅对传球方接球生效）
                if self.cfg.offside_enabled
                    && self.ball.pass_team == Some(p_team)
                    && (self.ball.offside_mask & (1u32 << i)) != 0
                {
                    self.stats[p_team].offsides += 1;
                    self.set_piece_team = p_team;
                    self.set_piece_pos = p_pos;
                    self.phase = MatchPhase::Offside;
                    self.phase_timer = 1.4;
                    self.push_sfx(Sfx::WhistleShort);
                    let p_name = self.players[i].name;
                    self.push_banner("越位 OFFSIDE", p_name, [255, 196, 64], 1.6);
                    self.ball.pass_team = None;
                    self.ball.offside_mask = 0;
                    return;
                }

                // 将球定位到真实物理碰撞点
                self.ball.pos = hit_pos;

                // 记录成功传球
                if self.ball.pass_team == Some(p_team) && self.ball.last_touch_player != Some(i) {
                    self.stats[p_team].passes_completed += 1;
                }

                // 场内球员面对高速来球或滑铲封堵：物理折射反弹，绝不磁吸粘脚
                if !is_gk
                    && ((!is_friendly_pass && self.ball.vel.len() > 19.0)
                        || (p_action == PlayerAction::Sliding && self.ball.vel.len() > 8.0))
                {
                    let away = hit_pos.sub(p_pos).normalize_or(p_fwd);
                    let incoming_spd = self.ball.vel.len();
                    let rebound_spd = (incoming_spd * 0.34).clamp(4.0, 11.5);
                    let defl_dir = away
                        .scale(0.72)
                        .add(self.ball.vel.normalize_or_zero().scale(-0.28))
                        .normalize_or(away);
                    self.ball.vel = Vec3::new(
                        defl_dir.x * rebound_spd,
                        (1.2 + incoming_spd * 0.08).clamp(1.2, 4.2),
                        defl_dir.z * rebound_spd,
                    );
                    self.ball.was_shot = false;
                    self.ball.pass_team = None;
                    self.ball.offside_mask = 0;
                    self.ball.last_touch_team = p_team;
                    self.ball.last_touch_player = Some(i);
                    self.players[i].kick_cd = 0.24;
                    self.push_sfx(Sfx::KickSoft);
                    return;
                }

                // 守门员大力射门脱手/扑出或稳稳抱球
                if is_gk && self.ball.was_shot && self.ball.vel.len() > 14.0 {
                    // 门将扑救成功率随 gk 属性增强（旧版上限 0.94，强门将也容易从手边漏球）
                    let save_chance = (0.56 + p_gk * 0.42).clamp(0.50, 0.96);
                    if self.rng.f32() < save_chance {
                        let ball_spd = self.ball.vel.len();
                        let catch_chance = if p_action == PlayerAction::GkDiving {
                            (0.54 + p_gk * 0.34).clamp(0.50, 0.88)
                        } else {
                            (0.76 + p_gk * 0.24).clamp(0.70, 0.96)
                        };
                        let must_parry = ball_spd > 37.0;
                        if must_parry || self.rng.f32() > catch_chance {
                            // 极端爆射或脱手：扑出底线/边线
                            let side = self.attack_dir(p_team);
                            let side_z = hit_pos.z - p_pos.z;
                            if self.players[i].action != PlayerAction::GkDiving {
                                self.players[i].action = PlayerAction::GkDiving;
                                self.players[i].action_timer = 0.48;
                                self.players[i].dive_dir = if side_z.abs() > 0.08 {
                                    side_z.signum()
                                } else {
                                    1.0
                                };
                            }
                            self.ball.vel = Vec3::new(side * 6.5, 4.2, self.rng.range(-8.5, 8.5));
                            self.ball.last_touch_team = p_team;
                            self.ball.last_touch_player = Some(i);
                            self.ball.was_shot = false;
                            self.players[i].kick_cd = 0.4;
                            self.push_sfx(Sfx::KickSoft);
                            self.push_sfx(Sfx::CrowdOoh);
                            return;
                        }
                    } else {
                        // 漏球
                        continue;
                    }
                }

                // 成功接球进入停球缓冲（场内球员）/ 门将抱球
                let incoming_spd = self.ball.vel.len();
                let incoming_y = hit_pos.y;
                let was_shot_in = self.ball.was_shot;
                let p_dribble = self.players[i].dribble;
                let p_vel = self.players[i].vel;

                self.ball.owner = Some(i);
                self.ball.pass_team = None;
                self.ball.offside_mask = 0;
                self.ball.was_shot = false;
                self.pass_receiver = None;
                self.pass_lead_pos = None;
                self.pass_target_hint = None;
                self.ball.last_touch_team = p_team;
                self.ball.last_touch_player = Some(i);
                self.players[i].has_ball = true;
                self.players[i].possession_time = 0.0;
                self.players[i].dribble_touch_cd = 0.28;

                if is_gk {
                    self.players[i].kick_cd = 0.14;
                    self.players[i].trap_high = false;
                    self.gk_hold_timer = 0.0;
                    let side_z = hit_pos.z - p_pos.z;
                    let lunge_save = was_shot_in && incoming_spd > 11.0 && side_z.abs() > 0.36;
                    if p_action == PlayerAction::GkDiving || lunge_save {
                        // 飞身扑住或侧身扑救后先落地缓冲、抱球护胸再滚膝起身，不瞬间变直立
                        self.players[i].action = PlayerAction::GkDiveRecover;
                        self.players[i].action_timer = GK_DIVE_RECOVER_DUR;
                        if p_action == PlayerAction::GkDiving {
                            self.players[i].vel = Vec3::new(p_vel.x * 0.35, p_vel.y.min(0.6), p_vel.z * 0.58);
                        } else {
                            let dive_side = if side_z.abs() > 0.05 { side_z.signum() } else { 1.0 };
                            self.players[i].dive_dir = dive_side;
                            self.players[i].vel = Vec3::new(p_vel.x * 0.30, 0.25, dive_side * 2.4);
                        }
                        self.ball.pos = Vec3::new(hit_pos.x, BALL_RADIUS.max(incoming_y), hit_pos.z);
                    } else if p_action == PlayerAction::Jumping || p_pos.y > 0.08 {
                        // 高空摘球保留高度，由重力自然落地缓冲
                        self.players[i].action = PlayerAction::GkHolding;
                        self.players[i].action_timer = 0.50;
                        self.players[i].vel = Vec3::new(p_vel.x * 0.4, p_vel.y.min(0.6), p_vel.z * 0.4);
                    } else if incoming_y < 0.72 {
                        let to_ball = hit_pos.sub(p_pos);
                        if to_ball.xz_len() > 0.15 {
                            self.players[i].facing = to_ball.z.atan2(to_ball.x);
                        }
                        self.players[i].action = PlayerAction::GkPickup;
                        self.players[i].action_timer = 0.58;
                        self.players[i].pos.y = 0.0;
                        self.players[i].vel = self.players[i].vel.scale(0.25);
                        self.ball.pos = Vec3::new(hit_pos.x, BALL_RADIUS.max(incoming_y), hit_pos.z);
                    } else {
                        self.players[i].action = PlayerAction::GkHolding;
                        self.players[i].action_timer = 0.36;
                        self.players[i].pos.y = 0.0;
                        self.players[i].vel = Vec3::ZERO;
                    }
                } else if !self.cfg.ai_home
                    && i == self.active_home
                    && self
                        .action_queue
                        .front()
                        .map(|a| a.pre_touch && a.min_delay <= 0.0)
                        .unwrap_or(false)
                {
                    // 触球前已预输入动作：到达触球位置立即一脚出球/凌空抽射，零停球延迟
                    self.players[i].action = PlayerAction::Normal;
                    self.players[i].action_timer = 0.0;
                    self.players[i].kick_cd = 0.0;
                    self.players[i].trap_high = false;
                    self.try_execute_queued_action(i, true, false);
                    if self.ball.owner != Some(i) {
                        return;
                    }
                    if incoming_spd > 4.0 || incoming_y > 0.45 {
                        let trap_dur = (0.18
                            + incoming_spd * 0.010
                            + (incoming_y - 0.22).max(0.0) * 0.14
                            - p_dribble * 0.08)
                            .clamp(0.18, 0.44);
                        self.players[i].action = PlayerAction::Trapping;
                        self.players[i].action_timer = trap_dur;
                        self.players[i].trap_high = incoming_y > 0.90;
                        self.players[i].kick_cd = (trap_dur * 0.85).clamp(0.18, 0.34);
                        // 停球缓冲结束后留出收脚站稳时间，避免刚停下脚就被推进盘带再踢飞
                        self.players[i].dribble_touch_cd = (trap_dur + 0.10).clamp(0.30, 0.52);

                        let touch_dir = if p_vel.xz_len() > 0.8 {
                            p_vel.normalize_or(p_fwd)
                        } else {
                            p_fwd
                        };
                        // 第一脚触球缓冲：只保留很小的相对前推（不再叠加球员全速冲量），
                        // 配合 Trapping 阶段随脚减速，接球后球稳在脚前而不会弹开。
                        let cushion_spd = (incoming_spd * (0.09 - p_dribble * 0.03)).clamp(0.12, 0.85);
                        let base_v = p_vel.xz_len();
                        let vy = if incoming_y > 0.65 { -0.8 } else { 0.18 };
                        self.ball.vel = Vec3::new(
                            touch_dir.x * (base_v + cushion_spd),
                            vy,
                            touch_dir.z * (base_v + cushion_spd),
                        );
                        self.ball.pos = hit_pos;
                        if incoming_spd > 9.0 {
                            self.push_sfx(Sfx::KickSoft);
                        }
                    } else {
                        self.players[i].kick_cd = 0.14;
                        self.players[i].trap_high = false;
                    }
                } else if incoming_spd > 4.0 || incoming_y > 0.45 {
                    let trap_dur = (0.18
                        + incoming_spd * 0.010
                        + (incoming_y - 0.22).max(0.0) * 0.14
                        - p_dribble * 0.08)
                        .clamp(0.18, 0.44);
                    self.players[i].action = PlayerAction::Trapping;
                    self.players[i].action_timer = trap_dur;
                    self.players[i].trap_high = incoming_y > 0.90;
                    self.players[i].kick_cd = (trap_dur * 0.85).clamp(0.18, 0.34);
                    // 停球缓冲结束后留出收脚站稳时间，避免刚停下脚就被推进盘带再踢飞
                    self.players[i].dribble_touch_cd = (trap_dur + 0.10).clamp(0.30, 0.52);

                    let touch_dir = if p_vel.xz_len() > 0.8 {
                        p_vel.normalize_or(p_fwd)
                    } else {
                        p_fwd
                    };
                    // 第一脚触球缓冲：只保留很小的相对前推（不再叠加球员全速冲量），
                    // 配合 Trapping 阶段随脚减速，接球后球稳在脚前而不会弹开。
                    let cushion_spd = (incoming_spd * (0.09 - p_dribble * 0.03)).clamp(0.12, 0.85);
                    let base_v = p_vel.xz_len();
                    let vy = if incoming_y > 0.65 { -0.8 } else { 0.18 };
                    self.ball.vel = Vec3::new(
                        touch_dir.x * (base_v + cushion_spd),
                        vy,
                        touch_dir.z * (base_v + cushion_spd),
                    );
                    self.ball.pos = hit_pos;
                    if incoming_spd > 9.0 {
                        self.push_sfx(Sfx::KickSoft);
                    }
                } else {
                    self.players[i].kick_cd = 0.14;
                    self.players[i].trap_high = false;
                }
                if i > 0 && i < 11 && !self.cfg.ai_home {
                    self.active_home = i;
                }
                return;
            }
        }
    }

    fn step_referee(&mut self, dt: f32) {
        let target = Vec3::new(self.ball.pos.x * 0.72, 0.0, self.ball.pos.z * 0.62 + 8.5);
        let d = target.sub(self.ref_pos);
        let dist = d.xz_len();
        if dist > 1.5 {
            let v = d.scale(1.0 / dist * (dist * 1.4).min(6.2));
            let spd = v.xz_len();
            self.ref_pos.x += v.x * dt;
            self.ref_pos.z += v.z * dt;
            self.ref_pos.x = self.ref_pos.x.clamp(-PITCH_HALF_X + 3.0, PITCH_HALF_X - 3.0);
            self.ref_pos.z = self.ref_pos.z.clamp(-PITCH_HALF_Z + 2.0, PITCH_HALF_Z - 2.0);
            self.ref_speed = lerp(self.ref_speed, spd, (dt * 10.0).min(1.0));
            self.ref_anim += dt * (2.6 + spd * 1.38);
        } else {
            self.ref_speed = lerp(self.ref_speed, 0.0, (dt * 10.0).min(1.0));
            self.ref_anim += dt * 1.5;
        }
        let to_ball = self.ball.pos.sub(self.ref_pos);
        if to_ball.xz_len() > 0.2 {
            self.ref_facing = lerp_angle(self.ref_facing, to_ball.z.atan2(to_ball.x), dt * 6.0);
        }
    }

    pub fn update_camera(&mut self, dt: f32) {
        let bp = self.ball.pos;
        if self.title_demo {
            self.camera.orbit_angle += dt * 0.14;
            let a = self.camera.orbit_angle;
            let desired_eye = Vec3::new(a.cos() * 42.0 + bp.x * 0.35, 19.0 + (a * 1.7).sin() * 3.0, a.sin() * 40.0);
            let desired_tgt = Vec3::new(bp.x * 0.55, 1.5, bp.z * 0.45);
            self.camera.eye = self.camera.eye.lerp(desired_eye, (dt * 2.5).min(1.0));
            self.camera.target = self.camera.target.lerp(desired_tgt, (dt * 2.5).min(1.0));
            self.camera.fov_deg = lerp(self.camera.fov_deg, 46.0, dt * 2.0);
            return;
        }

        let (desired_eye, desired_tgt, desired_fov) = match self.phase {
            MatchPhase::PenaltyKick | MatchPhase::PenaltyShootout => {
                let atk = if self.phase == MatchPhase::PenaltyShootout {
                    1.0
                } else {
                    self.attack_dir(self.set_piece_team)
                };
                let spot_x = if self.phase == MatchPhase::PenaltyShootout {
                    PENALTY_SPOT_X
                } else {
                    self.set_piece_pos.x
                };
                (
                    Vec3::new(spot_x - atk * 10.5, 4.2, 1.8),
                    Vec3::new(atk * PITCH_HALF_X, 1.2, 0.0),
                    42.0,
                )
            }
            MatchPhase::GoalScored => {
                let scorer = self.last_scorer.unwrap_or(10);
                let sp = self.players[scorer].pos;
                (sp.add(Vec3::new(9.5, 4.5, 11.5)), sp.add(Vec3::new(0.0, 1.3, 0.0)), 40.0)
            }
            MatchPhase::Replay => {
                let side = if bp.z >= 0.0 { 1.0 } else { -1.0 };
                (
                    Vec3::new(bp.x - 14.0 * bp.x.signum().max(0.0), 8.2, bp.z + side * 16.0),
                    bp.add(Vec3::new(0.0, 0.9, 0.0)),
                    38.0,
                )
            }
            _ => {
                let lead = Vec3::new(self.ball.vel.x * 0.20, 0.0, self.ball.vel.z * 0.12);
                let focus = bp.add(lead);
                // 相机纵向参考限制在靠近边线范围内，避免出界/练习模式时视角飞出场外
                let fz = focus.z.clamp(-34.0, 36.0);
                // 高球（长传/挑传）升空时视线中心适当抬高，球在弧顶仍留在画面上部而不出框；
                // 地滚球（y≈0.22）与低平球 lift=0，不改变原有地面构图。
                let lift = ((bp.y + self.ball.vel.y.max(0.0) * 0.30 - 4.2).max(0.0)) * 0.55;
                match self.camera.mode {
                    CameraMode::WeWide => {
                        // 高机位远拉广角：球场在画面中更开阔（横向可见约 72m，旧版仅 ~54m），
                        // 球员比例更接近实况转播的全局感。球靠近近侧（+Z）边线时相机同步后撤
                        // 拉远、视线中心前移：屏幕下方始终能看到近侧边线，球仍在画面中部。
                        let ez = (46.0 + if fz > 0.0 { fz * 0.90 } else { fz * 0.24 }).min(54.0);
                        (
                            Vec3::new(focus.x.clamp(-36.0, 36.0) * 0.88, 26.0, ez),
                            Vec3::new(focus.x.clamp(-42.0, 42.0), lift, fz * 0.85),
                            42.0,
                        )
                    }
                    CameraMode::Normal => {
                        let ez = (38.0 + if fz > 0.0 { fz * 0.90 } else { fz * 0.30 }).min(52.0);
                        (
                            Vec3::new(focus.x.clamp(-38.0, 38.0) * 0.92, 21.0, ez),
                            Vec3::new(focus.x.clamp(-44.0, 44.0), 0.4 + lift, fz * 0.85),
                            42.0,
                        )
                    }
                    CameraMode::Broadcast => {
                        let ez = (46.0 + fz.max(0.0) * 0.80).min(54.0);
                        (
                            Vec3::new(focus.x.clamp(-24.0, 24.0) * 0.65, 25.0, ez),
                            Vec3::new(focus.x.clamp(-46.0, 46.0), lift, fz * 0.85),
                            38.0,
                        )
                    }
                    CameraMode::Vertical => (
                        Vec3::new(focus.x - self.home_attack_dir * 26.0, 17.0, fz * 0.55),
                        Vec3::new(focus.x + self.home_attack_dir * 14.0, 0.2 + lift, fz * 0.72),
                        48.0,
                    ),
                }
            }
        };

        let k = (dt * 3.8).min(1.0);
        self.camera.eye = self.camera.eye.lerp(desired_eye, k);
        self.camera.target = self.camera.target.lerp(desired_tgt, k);
        self.camera.fov_deg = lerp(self.camera.fov_deg, desired_fov, (dt * 4.0).min(1.0));
    }

    pub fn possession_pct(&self) -> (u32, u32) {
        let h = self.stats[0].possession_ticks;
        let a = self.stats[1].possession_ticks;
        let total = h + a;
        if total == 0 {
            (50, 50)
        } else {
            let hp = ((h * 100) / total) as u32;
            (hp, 100 - hp)
        }
    }

    pub fn formatted_clock(&self) -> String {
        let total_sec = self.match_clock_secs as u32;
        let m = total_sec / 60;
        let s = total_sec % 60;
        let cap = match self.half {
            1 => 45,
            2 => 90,
            3 => 105,
            _ => 120,
        };
        if m >= cap && self.stoppage_secs > 0.0 {
            format!("{cap:02}:00 +{:02}:{s:02}", m - cap)
        } else {
            format!("{m:02}:{s:02}")
        }
    }
}

/// 3D 点到线段 [a, b] 的最近点。
#[inline]
fn closest_point_on_segment_3d(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b.sub(a);
    let len2 = ab.dot(ab);
    if len2 < 1e-6 {
        return a;
    }
    let t = (p.sub(a).dot(ab) / len2).clamp(0.0, 1.0);
    a.add(ab.scale(t))
}

/// 连续扫掠球轨迹 `[prev_bp, bp]` 与静态胶囊体 `[axis_a, axis_b, radius]` 的首次碰撞，
/// 返回 `(碰撞点, 单位法线)`。沿球心轨迹取 16 段采样并二分细化进入点，
/// 用于门柱/横梁的高速防穿透（球每帧位移可超过柱半径 + 球半径）。
/// 扫掠球（`prev → cur`）与球门网（侧网 `z=±GOAL_HALF_Z`、顶网 `y=GOAL_HEIGHT`、
/// 后网 `x=±(PITCH_HALF_X+GOAL_DEPTH)`）的碰撞检测，返回修正后的 `(位置, 速度)`。
///
/// 旧实现只在“帧末球仍在门内（in_goal_mouth）”时做位置钳制：高速球一帧跨出侧网/顶网后
/// 条件立刻失效，球直接穿网而出；从门侧外飞向球门的球也能反向穿透侧网进网。
/// 这里对 `prev → cur` 线段与四面网片求交（内外两侧都拦截），并把球放回网面内侧/外侧后
/// 衰减反弹，保证边网/顶网/后网都能兜住球。
fn sweep_goal_net(prev: Vec3, cur: Vec3, vel: Vec3, side: f32) -> Option<(Vec3, Vec3)> {
    let gx = side * PITCH_HALF_X;
    let back_plane = side * (PITCH_HALF_X + GOAL_DEPTH);
    let (xmin, xmax) = (gx.min(back_plane), gx.max(back_plane));
    let d = cur.sub(prev);
    let mut best: Option<(f32, usize, f32, Vec3)> = None;
    {
        let mut try_face = |axis: usize, plane: f32, kind: usize| {
            let da = match axis {
                0 => d.x,
                1 => d.y,
                _ => d.z,
            };
            if da.abs() < 1e-6 {
                return;
            }
            let pa = match axis {
                0 => prev.x,
                1 => prev.y,
                _ => prev.z,
            };
            let t = (plane - pa) / da;
            if !(0.0..=1.0).contains(&t) {
                return;
            }
            let q = prev.add(d.scale(t));
            let inside = match kind {
                0 => {
                    q.x >= xmin - 0.02
                        && q.x <= xmax + 0.02
                        && q.y >= -0.02
                        && q.y <= GOAL_HEIGHT + 0.02
                }
                1 => {
                    q.x >= xmin - 0.02
                        && q.x <= xmax + 0.02
                        && q.z.abs() <= GOAL_HALF_Z + 0.02
                }
                _ => {
                    q.y >= -0.02
                        && q.y <= GOAL_HEIGHT + 0.02
                        && q.z.abs() <= GOAL_HALF_Z + 0.02
                }
            };
            if !inside {
                return;
            }
            if best.map_or(true, |(bt, _, _, _)| t < bt) {
                best = Some((t, axis, plane, q));
            }
        };
        // 两侧边网、顶网、后网
        try_face(2, GOAL_HALF_Z, 0);
        try_face(2, -GOAL_HALF_Z, 0);
        try_face(1, GOAL_HEIGHT, 1);
        try_face(0, back_plane, 2);
    }
    let (_, axis, plane, q) = best?;
    let mut p = q;
    let mut v = vel;
    let pa = match axis {
        0 => prev.x,
        1 => prev.y,
        _ => prev.z,
    };
    let vc = match axis {
        0 => vel.x,
        1 => vel.y,
        _ => vel.z,
    };
    // 球原本在网面的哪一侧（+1 = 坐标更大的一侧，-1 = 更小的一侧）
    let side_sign = if (pa - plane).abs() > 1e-4 {
        (pa - plane).signum()
    } else if vc.abs() > 1e-5 {
        -vc.signum()
    } else {
        -1.0
    };
    match axis {
        2 => {
            p.z = plane + side_sign * BALL_RADIUS;
            if v.z * side_sign < 0.0 {
                v.z = -v.z * 0.22;
                v.x *= 0.45;
                v.y *= 0.55;
            }
        }
        1 => {
            p.y = plane + side_sign * BALL_RADIUS;
            if v.y * side_sign < 0.0 {
                v.y = -v.y * 0.22;
                v.x *= 0.55;
                v.z *= 0.55;
            }
        }
        _ => {
            p.x = plane + side_sign * BALL_RADIUS;
            if v.x * side_sign < 0.0 {
                v.x = -v.x * 0.18;
                v.z *= 0.45;
                v.y *= 0.5;
            }
        }
    }
    Some((p, v))
}

/// 球门框架碰撞求解参数。
/// 命中后沿法线推出的皮肤层：球心必须离开碰撞半径一段距离，否则下一帧起点会因浮点
/// 误差落回半径内侧，被判定为「已在柱体内」而反复去穿透/弹起（旧版卡柱的直接诱因）。
const GOAL_FRAME_SKIN: f32 = 0.012;
/// 法向撞击速度低于此值视为轻触/贴柱滑动，不弹起（避免球在柱面上每帧 2 mm 抖动）。
const POST_BOUNCE_MIN_VN: f32 = 1.1;
/// 金属柱法向恢复系数与撞击瞬间切向摩擦损失。
const POST_RESTITUTION: f32 = 0.72;
const POST_TANGENT_FRIC: f32 = 0.08;

/// 线段 `[a, b]` 与静态胶囊体 `[axis_a, axis_b]`（半径 `radius`）的首次接触。
/// 返回 `(命中参数 t∈[0,1], 接触点, 单位法线, 起点是否已嵌入柱体)`。
/// 沿轨迹取 16 段采样并二分细化进入点，用于高速射门（单帧位移可大于碰撞半径）防穿透。
fn sweep_capsule_contact(
    a: Vec3,
    b: Vec3,
    axis_a: Vec3,
    axis_b: Vec3,
    radius: f32,
) -> Option<(f32, Vec3, Vec3, bool)> {
    let d = b.sub(a);
    let fallback = if d.xz_len() > 1e-4 {
        Vec3::new(-d.x, 0.0, -d.z).normalize_or(Vec3::X)
    } else {
        Vec3::X
    };
    let normal_at = |q: Vec3| -> Vec3 {
        let c = closest_point_on_segment_3d(q, axis_a, axis_b);
        let off = q.sub(c);
        if off.len() > 1e-5 {
            off.normalize_or(fallback)
        } else {
            fallback
        }
    };
    // 胶囊包围盒与线段包围盒快速排斥（绝大多数帧在此退出）
    let pad = radius + GOAL_FRAME_SKIN;
    let (cmin_x, cmax_x) = (axis_a.x.min(axis_b.x) - pad, axis_a.x.max(axis_b.x) + pad);
    let (cmin_y, cmax_y) = (axis_a.y.min(axis_b.y) - pad, axis_a.y.max(axis_b.y) + pad);
    let (cmin_z, cmax_z) = (axis_a.z.min(axis_b.z) - pad, axis_a.z.max(axis_b.z) + pad);
    if a.x.min(b.x) > cmax_x
        || a.x.max(b.x) < cmin_x
        || a.y.min(b.y) > cmax_y
        || a.y.max(b.y) < cmin_y
        || a.z.min(b.z) > cmax_z
        || a.z.max(b.z) < cmin_z
    {
        return None;
    }
    let steps = 16i32;
    let mut last_t = 0.0f32;
    for k in 0..=steps {
        let t = k as f32 / steps as f32;
        let q = a.add(d.scale(t));
        let c = closest_point_on_segment_3d(q, axis_a, axis_b);
        if q.dist(c) < radius {
            if k == 0 {
                return Some((0.0, q, normal_at(q), true));
            }
            let (mut lo, mut hi) = (last_t, t);
            for _ in 0..10 {
                let mid = 0.5 * (lo + hi);
                let qm = a.add(d.scale(mid));
                let cm = closest_point_on_segment_3d(qm, axis_a, axis_b);
                if qm.dist(cm) < radius {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let hit = a.add(d.scale(hi));
            return Some((hi, hit, normal_at(hit), false));
        }
        last_t = t;
    }
    None
}

/// 球与一侧球门框架（两根立柱 + 横梁）的连续碰撞求解，返回 `(最终位置, 最终速度, 是否实质撞击)`。
///
/// 行为约定：
/// - 命中后把球沿法线推出 `GOAL_FRAME_SKIN`，球心不再停在碰撞半径边界上（杜绝下一帧
///   起点被判为已嵌入柱体而把位置钉回旧起点，导致球卡在门柱/横梁上）；
/// - 只有真正从外部以超过 `POST_BOUNCE_MIN_VN` 的法向速度撞入才做弹性反射（e=0.72）
///   并施加一次性切向摩擦；贴柱滑动/轻触/去穿透只消去朝内法向分量，切向不逐帧重衰减；
/// - 三根胶囊按时间顺序迭代求解：先处理最早命中的面，再用反射后的速度走完本帧剩余
///   时间去检测其余胶囊，门柱顶与横梁端部圆角交接处不会互相抢位；
/// - 柱顶/横梁顶是几何不稳定平衡点：球心几乎正压柱顶且水平速度很小时给一点朝场内的
///   水平扰动，让球自然滚落，不会永久平衡停在横梁顶上。
fn resolve_goal_frame(prev: Vec3, pos: Vec3, vel: Vec3, dt: f32, side: f32) -> (Vec3, Vec3, bool) {
    let gx = side * PITCH_HALF_X;
    let radius = POST_RADIUS + BALL_RADIUS;
    // 左柱、右柱、横梁（横梁端部圆角与立柱顶自然衔接）
    let caps: [(Vec3, Vec3, bool); 3] = [
        (Vec3::new(gx, 0.0, -GOAL_HALF_Z), Vec3::new(gx, GOAL_HEIGHT, -GOAL_HALF_Z), false),
        (Vec3::new(gx, 0.0, GOAL_HALF_Z), Vec3::new(gx, GOAL_HEIGHT, GOAL_HALF_Z), false),
        (Vec3::new(gx, GOAL_HEIGHT, -GOAL_HALF_Z), Vec3::new(gx, GOAL_HEIGHT, GOAL_HALF_Z), true),
    ];
    // 整段位移的包围盒远离本侧球门框架：直接返回（绝大多数帧走这里）
    let pad = radius + GOAL_FRAME_SKIN + 0.05;
    if prev.x.min(pos.x) > gx + pad
        || prev.x.max(pos.x) < gx - pad
        || prev.z.min(pos.z) > GOAL_HALF_Z + pad
        || prev.z.max(pos.z) < -GOAL_HALF_Z - pad
        || prev.y.min(pos.y) > GOAL_HEIGHT + pad
        || prev.y.max(pos.y) < -pad
    {
        return (pos, vel, false);
    }

    let mut seg_a = prev;
    let mut seg_b = pos;
    let mut vel_cur = vel;
    let mut rem_t = dt;
    let mut final_pos = pos;
    let mut hit_sound = false;

    for _ in 0..4 {
        // 找本段位移上最早接触的胶囊
        let mut best: Option<(f32, Vec3, Vec3, bool, usize)> = None;
        for (ci, &(ca, cb, _)) in caps.iter().enumerate() {
            if let Some((t, q, n, inside)) = sweep_capsule_contact(seg_a, seg_b, ca, cb, radius) {
                if best.map_or(true, |(bt, ..)| t < bt - 1e-5) {
                    best = Some((t, q, n, inside, ci));
                }
            }
        }
        let Some((t, q, n, inside, ci)) = best else {
            final_pos = seg_b;
            break;
        };
        let (ca, cb, _is_bar) = caps[ci];
        let axis_c = closest_point_on_segment_3d(q, ca, cb);
        // 推出到碰撞半径外一个皮肤层：非嵌入时接触点已在半径边界，再外推皮肤层；
        // 嵌入时（球被其他逻辑瞬移进柱体）沿法线整体推回表面 + 皮肤层。
        let np = if inside {
            axis_c.add(n.scale(radius + GOAL_FRAME_SKIN))
        } else {
            q.add(n.scale(GOAL_FRAME_SKIN))
        };

        let vn = vel_cur.dot(n);
        if vn < 0.0 {
            let vt = vel_cur.sub(n.scale(vn));
            if !inside && -vn > POST_BOUNCE_MIN_VN {
                // 高速撞击：法向弹性反射 + 一次性切向摩擦
                vel_cur = vel_cur
                    .sub(n.scale((1.0 + POST_RESTITUTION) * vn))
                    .sub(vt.scale(POST_TANGENT_FRIC));
                hit_sound = true;
            } else {
                // 贴柱滑动 / 轻触 / 去穿透：只消去朝内法向分量，切向仅按时间轻微衰减
                let slide = (-0.6 * rem_t).exp();
                vel_cur = vt.scale(slide);
            }
        }

        // 柱顶/横梁顶不稳定平衡：近乎正压圆顶且水平速度很小时给一点朝场内的水平扰动，
        // 否则球会以 n=(0,1,0) 的竖直法线永久平衡停在横梁/立柱顶上。
        if n.y > 0.985 && vel_cur.xz_len() < 0.35 {
            vel_cur.x -= side * 0.45;
        }

        // 用碰撞后的速度走完本帧剩余时间，继续检测其余胶囊（门柱↔横梁角部）
        let rem = rem_t * (1.0 - t);
        seg_a = np;
        seg_b = np.add(vel_cur.scale(rem));
        final_pos = seg_b;
        rem_t = rem;
        if rem <= 1e-5 {
            break;
        }
    }
    (final_pos, vel_cur, hit_sound)
}

/// 连续扫掠球轨迹 [prev_bp, bp] 与胶囊体 [cap_a, cap_b, radius] 的首次碰撞点。
#[inline]
fn swept_ball_hits_capsule(prev_bp: Vec3, bp: Vec3, cap_a: Vec3, cap_b: Vec3, radius: f32) -> Option<Vec3> {
    let seg = bp.sub(prev_bp);
    for k in 0..=4 {
        let t = k as f32 * 0.25;
        let q = prev_bp.add(seg.scale(t));
        if closest_point_on_segment_3d(q, cap_a, cap_b).dist(q) < radius {
            return Some(q);
        }
    }
    None
}

/// 球轨迹 [prev_bp, bp] 在 XZ 平面上距离 player_pos 最近的插值位置（保留对应 Y 高度）。
#[inline]
fn closest_ball_xz_on_segment(player_pos: Vec3, prev_bp: Vec3, bp: Vec3) -> Vec3 {
    let sx = bp.x - prev_bp.x;
    let sz = bp.z - prev_bp.z;
    let len2 = sx * sx + sz * sz;
    if len2 < 1e-6 {
        return bp;
    }
    let t = (((player_pos.x - prev_bp.x) * sx + (player_pos.z - prev_bp.z) * sz) / len2)
        .clamp(0.0, 1.0);
    prev_bp.add(bp.sub(prev_bp).scale(t))
}

/// 计算传球出手瞬间的越位位掩码（精确实现国际足联越位规则）。
pub fn compute_offside_mask(
    players: &[Player],
    attacking_team: usize,
    passer_idx: usize,
    ball_x: f32,
    attack_dir: f32,
) -> u32 {
    let opp = 1 - attacking_team;
    // 找出防守方按进攻方向排序的倒数第 2 名防守球员（通常是最后一名后卫）
    let mut opp_xs: Vec<f32> = Vec::with_capacity(11);
    for slot in 0..11 {
        let p = &players[opp * 11 + slot];
        if p.is_available() {
            opp_xs.push(p.pos.x * attack_dir);
        }
    }
    opp_xs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let second_last_def = opp_xs.get(1).copied().unwrap_or(PITCH_HALF_X);
    let ball_proj = ball_x * attack_dir;
    let offside_line = second_last_def.max(ball_proj).max(0.0); // 己方半场不越位

    let mut mask = 0u32;
    for slot in 0..11 {
        let i = attacking_team * 11 + slot;
        if i == passer_idx || !players[i].is_available() {
            continue;
        }
        let px = players[i].pos.x * attack_dir;
        if px > offside_line + 0.35 {
            mask |= 1u32 << i;
        }
    }
    mask
}

// 辅助消除未使用导入告警
#[allow(dead_code)]
fn _keep_angle_diff() -> f32 {
    angle_diff(0.0, 0.0)
}

#[cfg(test)]
mod m1_2_tests {
    use super::*;

    fn assert_vec3_bits_eq(a: Vec3, b: Vec3, label: &str) {
        assert_eq!(a.x.to_bits(), b.x.to_bits(), "{label}.x mismatch: {a:?} vs {b:?}");
        assert_eq!(a.y.to_bits(), b.y.to_bits(), "{label}.y mismatch: {a:?} vs {b:?}");
        assert_eq!(a.z.to_bits(), b.z.to_bits(), "{label}.z mismatch: {a:?} vs {b:?}");
    }

    #[test]
    fn fast_headless_matches_normal_step_bit_for_bit_when_replays_skipped() {
        let mut cfg_norm = MatchConfig::default();
        cfg_norm.auto_play = true;
        cfg_norm.skip_replays = true;
        cfg_norm.fast_headless = false;

        let mut cfg_fast = cfg_norm;
        cfg_fast.fast_headless = true;

        let mut a = MatchSim::new_chacha(cfg_norm, 0x2002_CAFE, 13);
        let mut b = MatchSim::new_chacha(cfg_fast, 0x2002_CAFE, 13);
        let empty = FrameInput::default();

        for _ in 0..1200 {
            a.step(FIXED_DT, &empty);
            b.step(FIXED_DT, &empty);
        }

        assert_eq!(a.frame_count, b.frame_count);
        assert_eq!(a.score, b.score);
        assert_eq!(a.phase, b.phase);
        assert_eq!(a.rng, b.rng);
        assert_vec3_bits_eq(a.ball.pos, b.ball.pos, "ball.pos");
        assert_vec3_bits_eq(a.ball.vel, b.ball.vel, "ball.vel");
        assert_vec3_bits_eq(a.ball.spin, b.ball.spin, "ball.spin");
        for i in 0..22 {
            assert_vec3_bits_eq(a.players[i].pos, b.players[i].pos, &format!("p[{i}].pos"));
            assert_vec3_bits_eq(a.players[i].vel, b.players[i].vel, &format!("p[{i}].vel"));
        }
        assert!(b.replay_buf.is_empty());
        assert!(b.sfx_queue.is_empty());
        assert!(b.banner.is_none());
    }

    #[test]
    fn chacha8_envs_with_different_streams_diverge_cleanly() {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;

        let mut s0a = MatchSim::new_chacha(cfg, 777, 0);
        let mut s0b = MatchSim::new_chacha(cfg, 777, 0);
        let mut s1 = MatchSim::new_chacha(cfg, 777, 1);
        let empty = FrameInput::default();

        assert_eq!(s0a.rng, s0b.rng);
        assert_ne!(s0a.rng, s1.rng);

        for _ in 0..300 {
            s0a.step(FIXED_DT, &empty);
            s0b.step(FIXED_DT, &empty);
            s1.step(FIXED_DT, &empty);
        }

        assert_eq!(s0a.rng, s0b.rng);
        assert_vec3_bits_eq(s0a.ball.pos, s0b.ball.pos, "same_stream.ball.pos");
        assert_ne!(s0a.rng, s1.rng);
        let any_diff = (0..22).any(|i| s0a.players[i].pos.dist_xz(s1.players[i].pos) > 1e-3)
            || s0a.ball.pos.dist_xz(s1.ball.pos) > 1e-3;
        assert!(any_diff, "different streams should diverge");
    }

    #[test]
    fn active_slots_decoupled_from_red_card_supports_small_sided_3v3() {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 42, 0);

        sim.set_active_slots(&[0, 9, 10], &[0, 9, 10]);
        assert!(sim.players.iter().all(|p| !p.red_card));
        assert_eq!(sim.available_player_indices().count(), 6);

        sim.setup_kickoff(0, false);
        assert!(sim.players[sim.set_piece_taker].is_available());
        let inactive_before: Vec<Vec3> = sim
            .players
            .iter()
            .filter(|p| !p.active)
            .map(|p| p.pos)
            .collect();

        let empty = FrameInput::default();
        for _ in 0..600 {
            sim.step(FIXED_DT, &empty);
        }

        assert!(sim.ball.pos.x.is_finite() && sim.ball.pos.y.is_finite() && sim.ball.pos.z.is_finite());
        let inactive_after: Vec<Vec3> = sim
            .players
            .iter()
            .filter(|p| !p.active)
            .map(|p| p.pos)
            .collect();
        assert_eq!(inactive_before, inactive_after);
    }

    #[test]
    fn dual_frequency_step_decision_invokes_hook_and_respects_external_outfield_ai() {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        cfg.decision_interval = 6;
        cfg.external_outfield_ai = [true, false];

        let mut sim = MatchSim::new_chacha(cfg, 101, 2);
        sim.phase = MatchPhase::Playing;
        sim.home_attack_dir = 1.0;
        sim.ball.owner = None;
        sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 18.0);
        sim.players[10].pos = Vec3::new(-10.0, 0.0, 0.0);
        sim.players[10].vel = Vec3::ZERO;
        sim.players[9].pos = Vec3::new(-18.0, 0.0, -8.0);
        sim.players[9].vel = Vec3::ZERO;
        let start_x_10 = sim.players[10].pos.x;
        let start_x_9 = sim.players[9].pos.x;
        let start_gk_home = sim.players[0].pos;
        let empty = FrameInput::default();

        let mut hook_calls = 0u32;
        for _ in 0..20 {
            let summary = sim.step_decision(None, &empty, |s, _k, dt| {
                hook_calls += 1;
                // 仅驱动主队 10 号向 +X 冲刺；9 号保持静止（验证外场未被内部 AI 接管）
                let p10 = &mut s.players[10];
                let spd = p10.move_speed_cap(true, false);
                p10.steer_with_inertia(Vec3::new(1.0, 0.0, 0.0), spd, dt, None);
            });
            assert_eq!(summary.substeps, 6);
            assert!(!summary.match_ended);
        }

        assert_eq!(hook_calls, 120);
        assert!(sim.players[10].pos.x > start_x_10 + 4.0, "hook-driven player 10 should advance");
        assert!((sim.players[9].pos.x - start_x_9).abs() < 0.5, "uncontrolled external player 9 should stay put");
        assert!(sim.players[0].pos.x.is_finite() && start_gk_home.x.is_finite());
        // 客队未启用 external_outfield_ai，应正常运行
        assert!(sim.players[21].pos.x.is_finite());
    }
}
