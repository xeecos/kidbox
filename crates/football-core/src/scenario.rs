//! 课程学习场景生成器（1v0 → 2v1 → 2v2 → 3v3 → 5v5 → 11v11）。
//!
//! 设计目标：
//! - 使用同一套 `MatchSim` 物理核，通过 `active` 掩码与随机化初始站位构造不同复杂度训练阶段；
//! - 所有随机位置抖动均走 `sim.rng`，保持 100% 确定性与可复现性。

use crate::math::Vec3;
use crate::sim::{Ball, MatchPhase, MatchSim, PlayerAction, BALL_RADIUS, PITCH_HALF_X};
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScenarioKind {
    Stage1Shoot1v0,
    Stage2Attack2v1,
    Stage3Small2v2,
    Stage3Small3v3,
    Small5v5,
    Full11v11,
}

const SLOTS_1V0_HOME: &[usize] = &[10];
const SLOTS_1V0_AWAY: &[usize] = &[];
const SLOTS_2V1_HOME: &[usize] = &[9, 10];
const SLOTS_2V1_AWAY: &[usize] = &[0, 4];
const SLOTS_2V2: &[usize] = &[0, 9, 10];
const SLOTS_3V3: &[usize] = &[0, 6, 9, 10];
const SLOTS_5V5: &[usize] = &[0, 3, 6, 9, 10];
const SLOTS_11V11: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

impl ScenarioKind {
    pub const ALL: [ScenarioKind; 6] = [
        Self::Stage1Shoot1v0,
        Self::Stage2Attack2v1,
        Self::Stage3Small2v2,
        Self::Stage3Small3v3,
        Self::Small5v5,
        Self::Full11v11,
    ];

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "1v0" | "stage1" | "shoot_1v0" => Some(Self::Stage1Shoot1v0),
            "2v1" | "stage2" | "attack_2v1" => Some(Self::Stage2Attack2v1),
            "2v2" => Some(Self::Stage3Small2v2),
            "3v3" | "stage3" => Some(Self::Stage3Small3v3),
            "5v5" => Some(Self::Small5v5),
            "11v11" | "full" => Some(Self::Full11v11),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Stage1Shoot1v0 => "1v0",
            Self::Stage2Attack2v1 => "2v1",
            Self::Stage3Small2v2 => "2v2",
            Self::Stage3Small3v3 => "3v3",
            Self::Small5v5 => "5v5",
            Self::Full11v11 => "11v11",
        }
    }

    pub fn home_slots(self) -> &'static [usize] {
        match self {
            Self::Stage1Shoot1v0 => SLOTS_1V0_HOME,
            Self::Stage2Attack2v1 => SLOTS_2V1_HOME,
            Self::Stage3Small2v2 => SLOTS_2V2,
            Self::Stage3Small3v3 => SLOTS_3V3,
            Self::Small5v5 => SLOTS_5V5,
            Self::Full11v11 => SLOTS_11V11,
        }
    }

    pub fn away_slots(self) -> &'static [usize] {
        match self {
            Self::Stage1Shoot1v0 => SLOTS_1V0_AWAY,
            Self::Stage2Attack2v1 => SLOTS_2V1_AWAY,
            Self::Stage3Small2v2 => SLOTS_2V2,
            Self::Stage3Small3v3 => SLOTS_3V3,
            Self::Small5v5 => SLOTS_5V5,
            Self::Full11v11 => SLOTS_11V11,
        }
    }

    #[inline]
    pub fn is_drill(self) -> bool {
        matches!(self, Self::Stage1Shoot1v0 | Self::Stage2Attack2v1)
    }

    #[inline]
    pub fn default_max_steps(self) -> u32 {
        match self {
            Self::Stage1Shoot1v0 => 120,
            Self::Stage2Attack2v1 => 180,
            Self::Stage3Small2v2 => 300,
            Self::Stage3Small3v3 => 400,
            Self::Small5v5 => 500,
            Self::Full11v11 => 600,
        }
    }
}

fn reset_common_state(sim: &mut MatchSim, kind: ScenarioKind) {
    sim.score = [0, 0];
    sim.stats = [Default::default(), Default::default()];
    sim.goals.clear();
    sim.home_attack_dir = 1.0;
    sim.pass_receiver = None;
    sim.pass_lead_pos = None;
    sim.pass_target_hint = None;
    sim.preview_pass_target = None;
    sim.pending_shot = None;
    sim.second_press_idx = None;
    sim.gk_hold_timer = 0.0;
    sim.one_two_flag = false;
    sim.action_queue.clear();

    sim.set_active_slots(kind.home_slots(), kind.away_slots());
    for p in &mut sim.players {
        p.vel = Vec3::ZERO;
        p.action = PlayerAction::Normal;
        p.action_timer = 0.0;
        p.kick_cd = 0.0;
        p.stamina = 1.0;
        p.has_ball = false;
        p.red_card = false;
        p.yellow_cards = 0;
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
        p.one_two_sprint = 0.0;
        p.ai_cached_target = Vec3::ZERO;
    }

    sim.ball = Ball::default();
}

/// 将 `MatchSim` 初始化为指定课程场景的开局状态。
pub fn apply_scenario(sim: &mut MatchSim, kind: ScenarioKind) {
    reset_common_state(sim, kind);

    match kind {
        ScenarioKind::Stage1Shoot1v0 => {
            sim.cfg.offside_enabled = false;
            sim.phase = MatchPhase::Playing;
            let x = sim.rng.range(4.0, 28.0);
            let z = sim.rng.range(-15.0, 15.0);
            let facing = (-z).atan2(PITCH_HALF_X - x);
            sim.players[10].pos = Vec3::new(x, 0.0, z);
            sim.players[10].facing = facing;
            sim.players[10].has_ball = true;
            sim.active_home = 10;

            let bx = x + facing.cos() * 0.5;
            let bz = z + facing.sin() * 0.5;
            sim.ball.pos = Vec3::new(bx, BALL_RADIUS, bz);
            sim.ball.owner = Some(10);
            sim.ball.last_touch_team = 0;
            sim.ball.last_touch_player = Some(10);
        }
        ScenarioKind::Stage2Attack2v1 => {
            sim.cfg.offside_enabled = false;
            sim.phase = MatchPhase::Playing;
            // 前场 2v1：持球人 24~36m、另一攻击手拉边接应，客队中卫卡在球门与球之间
            // （30~46m），门将 50.5m。开局即处于离门约 20~28m 的攻防场景，便于学习
            // “吸引防守→分球→射门”且失球后回追距离可控。
            let x10 = sim.rng.range(24.0, 36.0);
            let z10 = sim.rng.range(-9.0, 9.0);
            let f10 = (-z10).atan2(PITCH_HALF_X - x10);
            sim.players[10].pos = Vec3::new(x10, 0.0, z10);
            sim.players[10].facing = f10;
            sim.players[10].has_ball = true;
            sim.active_home = 10;

            let x9 = (x10 + sim.rng.range(2.0, 9.0)).clamp(28.0, 44.0);
            let z9 = if z10 >= 0.0 {
                sim.rng.range(-13.0, -5.0)
            } else {
                sim.rng.range(5.0, 13.0)
            };
            sim.players[9].pos = Vec3::new(x9, 0.0, z9);
            sim.players[9].facing = (-z9).atan2(PITCH_HALF_X - x9);

            // 客队中卫 (11 + 4 = 15) 与门将 (11)
            let dx = (x10 + sim.rng.range(5.0, 10.0)).clamp(30.0, 46.0);
            let dz = (z10 * 0.5 + sim.rng.range(-2.5, 2.5)).clamp(-13.0, 13.0);
            sim.players[15].pos = Vec3::new(dx, 0.0, dz);
            sim.players[15].facing = (z10 - dz).atan2(x10 - dx);

            sim.players[11].pos = Vec3::new(PITCH_HALF_X - 2.0, 0.0, 0.0);
            sim.players[11].facing = PI;

            let bx = x10 + f10.cos() * 0.5;
            let bz = z10 + f10.sin() * 0.5;
            sim.ball.pos = Vec3::new(bx, BALL_RADIUS, bz);
            sim.ball.owner = Some(10);
            sim.ball.last_touch_team = 0;
            sim.ball.last_touch_player = Some(10);
        }
        ScenarioKind::Stage3Small2v2 | ScenarioKind::Stage3Small3v3 | ScenarioKind::Small5v5 => {
            sim.cfg.offside_enabled = matches!(kind, ScenarioKind::Small5v5);
            sim.phase = MatchPhase::Playing;

            // 双方门将就位
            sim.players[0].pos = Vec3::new(-(PITCH_HALF_X - 2.0), 0.0, 0.0);
            sim.players[0].facing = 0.0;
            sim.players[11].pos = Vec3::new(PITCH_HALF_X - 2.0, 0.0, 0.0);
            sim.players[11].facing = PI;

            // 紧凑对称站位 + 确定性小扰动。
            // 2v2/3v3 采用「前场压缩」布局（局部坐标系中心 x = X_SHIFT = +18m），
            // 开场即离对方球门约 28~36m，密集进球信号让课程能从 2v1 平滑过渡。
            const X_SHIFT: f32 = 18.0;
            let layout: &[(usize, f32, f32)] = match kind {
                ScenarioKind::Stage3Small2v2 => &[
                    (10, X_SHIFT - 4.0, 0.0),
                    (9, X_SHIFT - 11.0, -7.0),
                ],
                ScenarioKind::Stage3Small3v3 => &[
                    (10, X_SHIFT - 4.0, 0.0),
                    (9, X_SHIFT - 11.0, -9.0),
                    (6, X_SHIFT - 15.0, 9.0),
                ],
                ScenarioKind::Small5v5 => &[
                    (10, -4.0, 0.0),
                    (9, -10.0, -10.0),
                    (6, -14.0, 10.0),
                    (3, -24.0, 0.0),
                ],
                _ => &[],
            };
            let mirror_x = if matches!(kind, ScenarioKind::Small5v5) {
                0.0
            } else {
                2.0 * X_SHIFT
            };

            let home_starts = sim.rng.f32() < 0.5;
            for &(slot, base_x, base_z) in layout {
                let jx_h = sim.rng.range(-2.0, 2.0);
                let jz_h = sim.rng.range(-2.0, 2.0);
                let h = &mut sim.players[slot];
                h.pos = Vec3::new(base_x + jx_h, 0.0, base_z + jz_h);
                h.facing = 0.0;

                let jx_a = sim.rng.range(-2.0, 2.0);
                let jz_a = sim.rng.range(-2.0, 2.0);
                let a = &mut sim.players[11 + slot];
                a.pos = Vec3::new(mirror_x - base_x + jx_a, 0.0, -base_z + jz_a);
                a.facing = PI;
            }

            let owner_team = if home_starts { 0 } else { 1 };
            let owner_idx = owner_team * 11 + 10;
            let atk = if home_starts { 1.0 } else { -1.0 };
            let op_pos = sim.players[owner_idx].pos;
            sim.players[owner_idx].has_ball = true;
            sim.active_home = 10;
            sim.ball.pos = Vec3::new(op_pos.x + atk * 0.5, BALL_RADIUS, op_pos.z);
            sim.ball.owner = Some(owner_idx);
            sim.ball.last_touch_team = owner_team;
            sim.ball.last_touch_player = Some(owner_idx);
        }
        ScenarioKind::Full11v11 => {
            sim.cfg.offside_enabled = true;
            sim.setup_kickoff(0, true);
        }
    }
}

/// 判断课程训练场景是否应当提前终止当前回合。
#[inline]
pub fn scenario_early_done(sim: &MatchSim, kind: ScenarioKind) -> bool {
    if sim.phase == MatchPhase::FullTime {
        return true;
    }
    if kind.is_drill() {
        if matches!(
            sim.phase,
            MatchPhase::GoalScored
                | MatchPhase::GoalKick
                | MatchPhase::CornerKick
                | MatchPhase::ThrowIn
                | MatchPhase::FreeKick
                | MatchPhase::PenaltyKick
                | MatchPhase::Offside
        ) {
            return true;
        }
        // 2v1 是纯进攻演练：客队（防守方）一旦夺回球权或门将没收，本轮立即结束。
        // 这样单轮只评估「这一波进攻能否形成射门/进球」，避免无人防守的空门反击
        // 用 -5 终局惩罚淹没进攻学习信号；防守与攻防转换留给 3v3 课程。
        if matches!(kind, ScenarioKind::Stage2Attack2v1) {
            if let Some(owner) = sim.ball.owner {
                if owner / 11 == 1 {
                    return true;
                }
            }
            if sim.gk_holding_ball().is_some() {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action_exec::SemanticAction;
    use crate::input::FrameInput;
    use crate::sim::MatchConfig;

    #[test]
    fn all_six_scenarios_apply_and_step_cleanly_without_nan() {
        let empty = FrameInput::default();
        for kind in ScenarioKind::ALL {
            assert_eq!(ScenarioKind::from_name(kind.name()), Some(kind));
            let mut cfg = MatchConfig::default();
            cfg.auto_play = true;
            cfg.fast_headless = true;
            cfg.skip_replays = true;
            cfg.external_outfield_ai = [true, true];
            let mut sim = MatchSim::new_chacha(cfg, 2026, kind as u64);
            apply_scenario(&mut sim, kind);

            let expected_active = kind.home_slots().len() + kind.away_slots().len();
            assert_eq!(
                sim.available_player_indices().count(),
                expected_active,
                "scenario {} active count mismatch",
                kind.name()
            );

            let mut acts = [SemanticAction::idle(); 22];
            if kind == ScenarioKind::Stage1Shoot1v0 {
                acts[10] = SemanticAction::move_dir(0, true);
            } else {
                acts[10] = SemanticAction::move_dir(0, true);
                acts[21] = SemanticAction::press_tackle(0, true);
            }

            for _ in 0..60 {
                sim.step_semantic_decision(&acts, &empty);
                assert!(
                    sim.ball.pos.is_finite() && sim.ball.vel.is_finite(),
                    "NaN/Inf ball in scenario {}",
                    kind.name()
                );
                for i in 0..22 {
                    assert!(
                        sim.players[i].pos.is_finite() && sim.players[i].vel.is_finite(),
                        "NaN/Inf player {i} in scenario {}",
                        kind.name()
                    );
                }
            }
        }
    }
}
