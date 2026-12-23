//! 高层语义动作契约、合法动作掩码与 60Hz 确定性子步执行器。
//!
//! 设计原则：
//! - 中层策略（RL / 录像 / 外部控制器）以固定决策间隔（默认每 6 帧 = 10Hz）输出 `SemanticAction`；
//! - 本模块在每个 60Hz 物理帧中将语义动作映射到 `MatchSim` 现有的运动学与传射/铲抢接口，
//!   严禁直接修改球物理或绕过碰撞/冷却/门将保护规则；
//! - 移动方向统一采用进攻归一化平面 `(u, v)`（`+u` = 进攻方向，16 方向每档 22.5°）。

use crate::math::{Vec2, Vec3};
use crate::sim::{MatchSim, PlayerAction};
use crate::teams::PlayerRole;
use std::f32::consts::TAU;

pub const NUM_MOVE_DIRS: u8 = 16;
pub const MOVE_DIR_STAY: u8 = 16;
pub const NUM_ACTION_KINDS: usize = 8;

pub const FLAG_SPRINT: u8 = 1 << 0;
pub const FLAG_LOFT_OR_CHIP: u8 = 1 << 1;
pub const FLAG_FINESSE: u8 = 1 << 2;

/// 若 `param` 高位置位，则低 4 位（`0..11`）编码指定接球队友槽位；
/// 否则低 2 位编码力度档位（`0=轻 0.36`, `1=中 0.62`, `2=重 0.84`）。
pub const PARAM_TARGET_SLOT_MASK: u8 = 0x80;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ActionKind {
    #[default]
    MoveOrDribble = 0,
    ShortPass = 1,
    ThroughPass = 2,
    LongPass = 3,
    Shot = 4,
    PressTackle = 5,
    SlideTackle = 6,
    ContainIntercept = 7,
}

impl ActionKind {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ShortPass,
            2 => Self::ThroughPass,
            3 => Self::LongPass,
            4 => Self::Shot,
            5 => Self::PressTackle,
            6 => Self::SlideTackle,
            7 => Self::ContainIntercept,
            _ => Self::MoveOrDribble,
        }
    }
}

/// 4 字节紧凑语义动作（直接用于 `.kbrep` 确定性录像与 PyO3 批量通信）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemanticAction {
    pub kind: ActionKind,
    pub move_dir: u8,
    pub flags: u8,
    pub param: u8,
}

impl Default for SemanticAction {
    fn default() -> Self {
        Self::idle()
    }
}

impl SemanticAction {
    #[inline]
    pub const fn idle() -> Self {
        Self {
            kind: ActionKind::MoveOrDribble,
            move_dir: MOVE_DIR_STAY,
            flags: 0,
            param: 1,
        }
    }

    #[inline]
    pub const fn move_dir(dir: u8, sprint: bool) -> Self {
        Self {
            kind: ActionKind::MoveOrDribble,
            move_dir: dir,
            flags: if sprint { FLAG_SPRINT } else { 0 },
            param: 1,
        }
    }

    #[inline]
    pub const fn short_pass(dir: u8, power_tier: u8) -> Self {
        Self {
            kind: ActionKind::ShortPass,
            move_dir: dir,
            flags: 0,
            param: power_tier & 0x03,
        }
    }

    #[inline]
    pub const fn through_pass(dir: u8, power_tier: u8, lofted: bool) -> Self {
        Self {
            kind: ActionKind::ThroughPass,
            move_dir: dir,
            flags: if lofted { FLAG_LOFT_OR_CHIP } else { 0 },
            param: power_tier & 0x03,
        }
    }

    #[inline]
    pub const fn long_pass(dir: u8, power_tier: u8, lofted: bool) -> Self {
        Self {
            kind: ActionKind::LongPass,
            move_dir: dir,
            flags: if lofted { FLAG_LOFT_OR_CHIP } else { 0 },
            param: power_tier & 0x03,
        }
    }

    #[inline]
    pub const fn shot(dir: u8, power_tier: u8, chip: bool, finesse: bool) -> Self {
        let mut flags = 0u8;
        if chip {
            flags |= FLAG_LOFT_OR_CHIP;
        }
        if finesse {
            flags |= FLAG_FINESSE;
        }
        Self {
            kind: ActionKind::Shot,
            move_dir: dir,
            flags,
            param: power_tier & 0x03,
        }
    }

    #[inline]
    pub const fn press_tackle(dir: u8, sprint: bool) -> Self {
        Self {
            kind: ActionKind::PressTackle,
            move_dir: dir,
            flags: if sprint { FLAG_SPRINT } else { 0 },
            param: 1,
        }
    }

    #[inline]
    pub const fn slide_tackle(dir: u8) -> Self {
        Self {
            kind: ActionKind::SlideTackle,
            move_dir: dir,
            flags: 0,
            param: 1,
        }
    }

    #[inline]
    pub const fn contain(dir: u8) -> Self {
        Self {
            kind: ActionKind::ContainIntercept,
            move_dir: dir,
            flags: 0,
            param: 1,
        }
    }

    #[inline]
    pub const fn to_bytes(self) -> [u8; 4] {
        [self.kind as u8, self.move_dir, self.flags, self.param]
    }

    #[inline]
    pub fn from_bytes(b: [u8; 4]) -> Self {
        let dir = if b[1] < NUM_MOVE_DIRS {
            b[1]
        } else {
            MOVE_DIR_STAY
        };
        Self {
            kind: ActionKind::from_u8(b[0]),
            move_dir: dir,
            flags: b[2],
            param: b[3],
        }
    }
}

/// 将进攻归一化 16 方向离散编码转换为世界坐标系 XZ 平面二维方向向量。
#[inline]
pub fn move_dir_to_world(dir: u8, atk: f32) -> Vec2 {
    if dir >= NUM_MOVE_DIRS {
        return Vec2::ZERO;
    }
    let angle = (dir as f32) * (TAU / (NUM_MOVE_DIRS as f32));
    let du = angle.cos();
    let dv = angle.sin();
    Vec2::new(du * atk, dv * atk)
}

/// 将动作参数中的力度档位解码为 `[0, 1]` 连续蓄力值。
#[inline]
pub fn power_tier_to_float(param: u8) -> f32 {
    if (param & PARAM_TARGET_SLOT_MASK) != 0 {
        return 0.58;
    }
    match param & 0x03 {
        0 => 0.36,
        1 => 0.62,
        _ => 0.84,
    }
}

/// 计算指定球员当前帧的 8 维高层语义动作合法掩码。
pub fn compute_action_mask(sim: &MatchSim, player_idx: usize) -> [bool; NUM_ACTION_KINDS] {
    if player_idx >= 22 {
        return [true, false, false, false, false, false, false, false];
    }
    let p = &sim.players[player_idx];
    if !p.is_available() || p.role == PlayerRole::Gk {
        return [true, false, false, false, false, false, false, false];
    }
    let is_owner = sim.ball.owner == Some(player_idx);
    let can_kick = p.kick_cd <= 0.0
        && matches!(
            p.action,
            PlayerAction::Normal | PlayerAction::Trapping | PlayerAction::Feint
        );
    if is_owner {
        [true, can_kick, can_kick, can_kick, can_kick, false, false, false]
    } else {
        [
            true,
            false,
            false,
            false,
            false,
            true,
            p.action == PlayerAction::Normal && p.kick_cd <= 0.0,
            true,
        ]
    }
}

/// 在单个 60Hz 物理子步中应用外部控制的语义动作。
///
/// 仅作用于满足 `sim.cfg.external_outfield_ai[team] == true` 的可用外场球员；
/// 保留门将抱球强制退区优先权与所有锁定动作状态（射门引腿、滑铲、踉跄等）。
pub fn apply_semantic_actions(
    sim: &mut MatchSim,
    actions: &[SemanticAction; 22],
    substep_idx: u32,
    dt: f32,
) {
    apply_semantic_actions_team(sim, actions, 0, substep_idx, dt);
    apply_semantic_actions_team(sim, actions, 1, substep_idx, dt);
}

/// 在单个 60Hz 物理子步中仅对指定队伍应用外部语义动作（支持主客错峰 10Hz 推理各自拥有 `substep_idx == 0`）。
pub fn apply_semantic_actions_team(
    sim: &mut MatchSim,
    actions: &[SemanticAction; 22],
    team: usize,
    substep_idx: u32,
    dt: f32,
) {
    if team >= 2 {
        return;
    }
    let gk_holding = sim.gk_holding_ball();
    let start = team * 11;

    for i in start..(start + 11) {
        if !sim.is_external_outfield(i) {
            continue;
        }
        if !sim.players[i].is_available() || sim.players[i].role == PlayerRole::Gk {
            continue;
        }
        // 门将抱球期间强制退区规则优先于一切外部指令
        if gk_holding
            .and_then(|g| crate::ai::gk_retreat_target(sim, i, g))
            .is_some()
        {
            continue;
        }
        if matches!(
            sim.players[i].action,
            PlayerAction::ShotWindup
                | PlayerAction::Sliding
                | PlayerAction::Stumbled
                | PlayerAction::Kicking
                | PlayerAction::GkDiving
                | PlayerAction::GkDiveRecover
                | PlayerAction::GkThrowing
                | PlayerAction::Celebrating
                | PlayerAction::SetPiece
                | PlayerAction::ThrowInHold
                | PlayerAction::ThrowInRelease
        ) {
            continue;
        }

        let act = actions[i];
        let atk = sim.attack_dir(team);
        let dir2 = move_dir_to_world(act.move_dir, atk);
        let dir3 = Vec3::new(dir2.x, 0.0, dir2.y);
        let sprint = (act.flags & FLAG_SPRINT) != 0;

        if sim.ball.owner == Some(i) {
            let aim_2d = if (act.param & PARAM_TARGET_SLOT_MASK) != 0 {
                let slot = (act.param & 0x0F) as usize;
                let mate_idx = team * 11 + slot;
                if slot < 11 && mate_idx != i && sim.players[mate_idx].is_available() {
                    let delta = sim.players[mate_idx].pos.sub(sim.players[i].pos);
                    let len = delta.xz_len();
                    if len > 1e-3 {
                        Vec2::new(delta.x / len, delta.z / len)
                    } else if dir2.len() > 0.01 {
                        dir2
                    } else {
                        Vec2::new(atk, 0.0)
                    }
                } else if dir2.len() > 0.01 {
                    dir2
                } else {
                    Vec2::new(atk, 0.0)
                }
            } else if dir2.len() > 0.01 {
                dir2
            } else {
                Vec2::new(atk, 0.0)
            };

            if substep_idx == 0 && sim.players[i].kick_cd <= 0.0 {
                let pwr = power_tier_to_float(act.param);
                match act.kind {
                    ActionKind::ShortPass => {
                        sim.perform_pass(i, aim_2d, pwr, false, false);
                        continue;
                    }
                    ActionKind::ThroughPass => {
                        let lofted = (act.flags & FLAG_LOFT_OR_CHIP) != 0;
                        sim.perform_pass(i, aim_2d, pwr, true, lofted);
                        continue;
                    }
                    ActionKind::LongPass => {
                        sim.perform_long_pass(i, aim_2d, pwr, true);
                        continue;
                    }
                    ActionKind::Shot => {
                        let chip = (act.flags & FLAG_LOFT_OR_CHIP) != 0;
                        let finesse = (act.flags & FLAG_FINESSE) != 0;
                        sim.begin_shot_windup(i, aim_2d, pwr, chip, finesse, false);
                        continue;
                    }
                    _ => {}
                }
            }

            let p = &mut sim.players[i];
            if dir3.xz_len() > 0.01 {
                let spd = p.move_speed_cap(sprint, true);
                p.dribble_intent = dir3;
                p.steer_with_inertia(dir3, spd, dt, None);
            } else {
                p.dribble_intent = Vec3::ZERO;
                p.steer_with_inertia(Vec3::ZERO, 0.0, dt, None);
            }
        } else {
            match act.kind {
                ActionKind::SlideTackle => {
                    if substep_idx == 0
                        && sim.players[i].action == PlayerAction::Normal
                        && sim.players[i].kick_cd <= 0.0
                    {
                        let slide_dir = if dir3.xz_len() > 0.01 {
                            dir3
                        } else {
                            sim.ball
                                .pos
                                .sub(sim.players[i].pos)
                                .normalize_or(Vec3::new(atk, 0.0, 0.0))
                        };
                        sim.attempt_slide_tackle(i, slide_dir);
                        continue;
                    }
                }
                ActionKind::PressTackle => {
                    let p_pos = sim.players[i].pos;
                    let to_ball = Vec3::new(sim.ball.pos.x - p_pos.x, 0.0, sim.ball.pos.z - p_pos.z);
                    let ball_d = to_ball.xz_len();
                    if let Some(owner) = sim.ball.owner {
                        if owner / 11 != team && ball_d < 1.02 && sim.players[i].kick_cd <= 0.0 {
                            sim.attempt_standing_tackle(i);
                        }
                    }
                    let chase_dir = if dir3.xz_len() > 0.01 {
                        to_ball.normalize_or_zero().scale(0.75).add(dir3.scale(0.25))
                    } else {
                        to_ball
                    };
                    let p = &mut sim.players[i];
                    let spd = p.move_speed_cap(sprint || ball_d > 2.0, false);
                    p.steer_with_inertia(chase_dir, spd, dt, None);
                    continue;
                }
                ActionKind::ContainIntercept => {
                    let bp = sim.ball.pos;
                    let p = &mut sim.players[i];
                    let look = bp.sub(p.pos);
                    let look_ang = (look.xz_len() > 0.25).then(|| look.z.atan2(look.x));
                    let spd = if dir3.xz_len() > 0.01 {
                        p.move_speed_cap(false, false) * 0.78
                    } else {
                        0.0
                    };
                    p.steer_with_inertia(dir3, spd, dt, look_ang);
                    continue;
                }
                _ => {}
            }

            let bp = sim.ball.pos;
            let p = &mut sim.players[i];
            if dir3.xz_len() > 0.01 {
                let spd = p.move_speed_cap(sprint, false);
                p.steer_with_inertia(dir3, spd, dt, None);
            } else {
                let look = bp.sub(p.pos);
                let look_ang = (look.xz_len() > 0.25).then(|| look.z.atan2(look.x));
                p.steer_with_inertia(Vec3::ZERO, 0.0, dt, look_ang);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::FrameInput;
    use crate::sim::{MatchConfig, MatchPhase, BALL_RADIUS};

    #[test]
    fn move_dir_16_vectors_match_attack_dir_symmetry() {
        let d0_pos = move_dir_to_world(0, 1.0);
        let d0_neg = move_dir_to_world(0, -1.0);
        assert!((d0_pos.x - 1.0).abs() < 1e-5 && d0_pos.y.abs() < 1e-5);
        assert!((d0_neg.x + 1.0).abs() < 1e-5 && d0_neg.y.abs() < 1e-5);

        let d4_pos = move_dir_to_world(4, 1.0);
        assert!(d4_pos.x.abs() < 1e-5 && (d4_pos.y - 1.0).abs() < 1e-5);

        let stay = move_dir_to_world(MOVE_DIR_STAY, 1.0);
        assert_eq!(stay.x, 0.0);
        assert_eq!(stay.y, 0.0);

        for dir in 0..NUM_MOVE_DIRS {
            let v = move_dir_to_world(dir, 1.0);
            assert!((v.len() - 1.0).abs() < 1e-5, "dir {dir} should be unit length");
        }

        let act = SemanticAction::shot(3, 2, true, true);
        assert_eq!(SemanticAction::from_bytes(act.to_bytes()), act);
    }

    #[test]
    fn action_mask_distinguishes_on_ball_off_ball_and_gk() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 1, 0);
        sim.phase = MatchPhase::Playing;
        sim.ball.owner = Some(10);
        sim.players[10].action = PlayerAction::Normal;
        sim.players[10].has_ball = true;
        sim.players[10].kick_cd = 0.0;
        sim.players[9].kick_cd = 0.0;

        let owner_mask = compute_action_mask(&sim, 10);
        assert_eq!(owner_mask, [true, true, true, true, true, false, false, false]);

        let off_ball_mask = compute_action_mask(&sim, 9);
        assert_eq!(off_ball_mask, [true, false, false, false, false, true, true, true]);

        let gk_mask = compute_action_mask(&sim, 0);
        assert_eq!(gk_mask, [true, false, false, false, false, false, false, false]);

        sim.players[10].kick_cd = 0.5;
        let cd_mask = compute_action_mask(&sim, 10);
        assert_eq!(cd_mask, [true, false, false, false, false, false, false, false]);
    }

    #[test]
    fn semantic_actions_drive_dribble_pass_shot_and_tackle() {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        cfg.external_outfield_ai = [true, true];
        let mut sim = MatchSim::new_chacha(cfg, 55, 1);
        sim.phase = MatchPhase::Playing;
        sim.home_attack_dir = 1.0;
        sim.ball.owner = Some(10);
        sim.players[10].action = PlayerAction::Normal;
        sim.players[10].facing = 0.0;
        sim.players[10].vel = Vec3::ZERO;
        sim.players[10].has_ball = true;
        sim.players[10].pos = Vec3::new(10.0, 0.0, 0.0);
        sim.players[9].pos = Vec3::new(20.0, 0.0, 0.0);
        // 移开中圈开球站位的客队前锋 21（默认在 x=11.2），避免带球直接撞上对方身体
        sim.players[21].pos = Vec3::new(-10.0, 0.0, 12.0);
        sim.ball.pos = Vec3::new(10.5, BALL_RADIUS, 0.0);
        let start_x = sim.players[10].pos.x;

        // 1) Dribble forward (8 decision steps = 0.8s from standstill)
        let mut actions = [SemanticAction::idle(); 22];
        actions[10] = SemanticAction::move_dir(0, true);
        let empty = FrameInput::default();
        for _ in 0..8 {
            sim.step_semantic_decision(&actions, &empty);
        }
        assert!(
            sim.players[10].pos.x > start_x + 1.0,
            "dribble should advance: start={start_x}, end={}, action={:?}, owner={:?}",
            sim.players[10].pos.x,
            sim.players[10].action,
            sim.ball.owner,
        );

        // 2) Short pass forward toward teammate 9
        actions[10] = SemanticAction::short_pass(0, 1);
        sim.step_semantic_decision(&actions, &empty);
        assert!(sim.ball.owner != Some(10), "short pass should release ball");

        // 3) Shot windup when on ball
        sim.ball.owner = Some(10);
        sim.players[10].has_ball = true;
        sim.players[10].kick_cd = 0.0;
        sim.players[10].action = PlayerAction::Normal;
        sim.players[10].pos = Vec3::new(34.0, 0.0, 0.0);
        sim.ball.pos = Vec3::new(34.5, BALL_RADIUS, 0.0);
        actions[10] = SemanticAction::shot(0, 1, false, true);
        sim.step_semantic_decision(&actions, &empty);
        assert!(
            sim.players[10].action == PlayerAction::ShotWindup || sim.ball.was_shot,
            "shot action should start windup or release shot"
        );

        // 4) Slide tackle off ball
        sim.ball.owner = Some(10);
        sim.players[21].pos = Vec3::new(36.0, 0.0, 2.0);
        sim.players[21].action = PlayerAction::Normal;
        sim.players[21].kick_cd = 0.0;
        let mut tackle_actions = [SemanticAction::idle(); 22];
        tackle_actions[21] = SemanticAction::slide_tackle(4);
        sim.step_decision(Some(1), &empty, |s, k, dt| {
            apply_semantic_actions(s, &tackle_actions, k, dt);
        });
        assert!(
            sim.players[21].action == PlayerAction::Sliding || sim.players[21].kick_cd > 0.0,
            "slide tackle should trigger sliding state"
        );
    }
}
