//! 课程学习场景生成器（1v0 → 2v1 → 2v2 → 3v3 → 5v5 → 11v11）。
//!
//! 设计目标：
//! - 使用同一套 `MatchSim` 物理核，通过 `active` 掩码与随机化初始站位构造不同复杂度训练阶段；
//! - 所有随机位置抖动均走 `sim.rng`，保持 100% 确定性与可复现性。

use crate::math::Vec3;
use crate::sim::{Ball, MatchPhase, MatchSim, PlayerAction, BALL_RADIUS, PITCH_HALF_X};
use crate::teams::{Formation, PlayerRole, TEAMS};
use std::f32::consts::PI;

/// 跨位置与跨阵容泛化随机化配置（M3.2，默认全关闭以保证旧行为逐位兼容）。
#[derive(Clone, Copy, Debug, Default)]
pub struct PositionRandomizationConfig {
    /// 是否启用开局随机阵型 + 外场能力槽位洗牌。
    pub enabled: bool,
    /// 属性均匀抖动半幅（如 `0.08` 表示每项能力 `±0.08`，钳制在 `[0.45, 0.99]`）。
    pub attr_jitter: f32,
    /// 单局中途随机触发 `Fwd/Wing ↔ Def/Mid` 角色互换的概率（`[0.0, 1.0]`）。
    pub mid_swap_prob: f32,
    /// 是否每局随机抽取 16 支球队中的不同能力模板（仅替换外场 1..11 能力，保留门将）。
    pub randomize_teams: bool,
}

#[derive(Clone, Copy)]
struct OutfieldSkills {
    speed: f32,
    accel: f32,
    shoot_power: f32,
    shoot_acc: f32,
    pass: f32,
    dribble: f32,
    defense: f32,
    header: f32,
    max_stamina: f32,
}

/// 按 `sim.rng` 对指定球队执行随机阵型、外场能力洗牌与微扰（零外部依赖、100% 确定性）。
pub fn apply_position_randomization(
    sim: &mut MatchSim,
    cfg: &PositionRandomizationConfig,
    teams: [bool; 2],
    reposition_kickoff: bool,
) {
    if !cfg.enabled {
        return;
    }
    let jitter = cfg.attr_jitter.clamp(0.0, 0.25);

    for team in 0..2 {
        if !teams[team] {
            continue;
        }
        // 1) 可选随机球队模板（只替换外场 1..11 能力，保持门将稳定）
        if cfg.randomize_teams {
            let tid = (sim.rng.next_u32() as usize) % TEAMS.len();
            let tdef = &TEAMS[tid];
            for s in 1..11 {
                let tpl = tdef.players[s];
                let p = &mut sim.players[team * 11 + s];
                p.speed = (tpl.speed as f32 / 100.0).clamp(0.45, 0.99);
                p.accel = (tpl.accel as f32 / 100.0).clamp(0.45, 0.99);
                p.shoot_power = (tpl.shoot_power as f32 / 100.0).clamp(0.45, 0.99);
                p.shoot_acc = (tpl.shoot_acc as f32 / 100.0).clamp(0.45, 0.99);
                p.pass = (tpl.pass as f32 / 100.0).clamp(0.45, 0.99);
                p.dribble = (tpl.dribble as f32 / 100.0).clamp(0.45, 0.99);
                p.defense = (tpl.defense as f32 / 100.0).clamp(0.45, 0.99);
                p.header = (tpl.header as f32 / 100.0).clamp(0.45, 0.99);
                p.max_stamina = (tpl.stamina as f32 / 100.0).clamp(0.65, 1.0);
            }
        }

        // 2) 随机选择 6 大标准阵型之一（更新全部 11 槽位的 role 与 home_anchor）
        let form_idx = (sim.rng.next_u32() as usize) % Formation::ALL.len();
        let form = Formation::ALL[form_idx];
        sim.apply_formation(team, form);

        // 3) 对外场 10 名球员（slot 1..11）的能力画像执行 Fisher-Yates 洗牌，解耦个体与位置
        let mut skills = [OutfieldSkills {
            speed: 0.7,
            accel: 0.7,
            shoot_power: 0.7,
            shoot_acc: 0.7,
            pass: 0.7,
            dribble: 0.7,
            defense: 0.7,
            header: 0.7,
            max_stamina: 0.85,
        }; 10];
        for (k, sk) in skills.iter_mut().enumerate() {
            let p = &sim.players[team * 11 + 1 + k];
            *sk = OutfieldSkills {
                speed: p.speed,
                accel: p.accel,
                shoot_power: p.shoot_power,
                shoot_acc: p.shoot_acc,
                pass: p.pass,
                dribble: p.dribble,
                defense: p.defense,
                header: p.header,
                max_stamina: p.max_stamina,
            };
        }
        for i in (1..10).rev() {
            let j = (sim.rng.next_u32() as usize) % (i + 1);
            skills.swap(i, j);
        }
        for (k, sk) in skills.iter().enumerate() {
            let p = &mut sim.players[team * 11 + 1 + k];
            let j = |base: f32, r: &mut crate::math::Rng| -> f32 {
                if jitter > 0.0 {
                    (base + r.range(-jitter, jitter)).clamp(0.45, 0.99)
                } else {
                    base.clamp(0.45, 0.99)
                }
            };
            p.speed = j(sk.speed, &mut sim.rng);
            p.accel = j(sk.accel, &mut sim.rng);
            p.shoot_power = j(sk.shoot_power, &mut sim.rng);
            p.shoot_acc = j(sk.shoot_acc, &mut sim.rng);
            p.pass = j(sk.pass, &mut sim.rng);
            p.dribble = j(sk.dribble, &mut sim.rng);
            p.defense = j(sk.defense, &mut sim.rng);
            p.header = j(sk.header, &mut sim.rng);
            p.max_stamina = sk.max_stamina.clamp(0.65, 1.0);
        }
    }

    if reposition_kickoff {
        sim.setup_kickoff(0, true);
    }
}

/// 局中实时互换同队两名外场球员的 `(role, home_anchor)`（绝不瞬移 `pos`/`vel`）。
pub fn swap_outfield_roles(sim: &mut MatchSim, team: usize, slot_a: usize, slot_b: usize) -> bool {
    if team >= 2 || !(1..11).contains(&slot_a) || !(1..11).contains(&slot_b) || slot_a == slot_b {
        return false;
    }
    let ia = team * 11 + slot_a;
    let ib = team * 11 + slot_b;
    if !sim.players[ia].is_available() || !sim.players[ib].is_available() {
        return false;
    }
    let role_a = sim.players[ia].role;
    let anchor_a = sim.players[ia].home_anchor;
    let role_b = sim.players[ib].role;
    let anchor_b = sim.players[ib].home_anchor;
    sim.players[ia].role = role_b;
    sim.players[ia].home_anchor = anchor_b;
    sim.players[ib].role = role_a;
    sim.players[ib].home_anchor = anchor_a;
    true
}

/// 局中随机挑选一对活跃外场球员互换角色与锚点（优先 `Fwd/Wing ↔ Def/Mid`）。
pub fn trigger_random_mid_episode_swap(sim: &mut MatchSim, team: usize) -> Option<(usize, usize)> {
    if team >= 2 {
        return None;
    }
    let mut front = Vec::with_capacity(6);
    let mut back = Vec::with_capacity(8);
    let mut all = Vec::with_capacity(10);
    for slot in 1..11 {
        let p = &sim.players[team * 11 + slot];
        if !p.is_available() {
            continue;
        }
        all.push(slot);
        match p.role {
            PlayerRole::Fwd | PlayerRole::Wing => front.push(slot),
            PlayerRole::Def | PlayerRole::Mid => back.push(slot),
            PlayerRole::Gk => {}
        }
    }
    if all.len() < 2 {
        return None;
    }
    let (slot_a, slot_b) = if !front.is_empty() && !back.is_empty() {
        let a = front[(sim.rng.next_u32() as usize) % front.len()];
        let b = back[(sim.rng.next_u32() as usize) % back.len()];
        (a, b)
    } else {
        let idx_a = (sim.rng.next_u32() as usize) % all.len();
        let mut idx_b = (sim.rng.next_u32() as usize) % (all.len() - 1);
        if idx_b >= idx_a {
            idx_b += 1;
        }
        (all[idx_a], all[idx_b])
    };
    if swap_outfield_roles(sim, team, slot_a, slot_b) {
        Some((slot_a, slot_b))
    } else {
        None
    }
}

/// 直接覆写单名外场球员的角色与归一化锚点（绝不瞬移 `pos`/`vel`）。
pub fn set_player_role_and_anchor(
    sim: &mut MatchSim,
    team: usize,
    slot: usize,
    role: PlayerRole,
    home_anchor: (f32, f32),
) -> bool {
    if team >= 2 || !(1..11).contains(&slot) || role == PlayerRole::Gk {
        return false;
    }
    let p = &mut sim.players[team * 11 + slot];
    if !p.is_available() {
        return false;
    }
    p.role = role;
    p.home_anchor = home_anchor;
    true
}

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

    #[test]
    fn position_randomization_shuffles_formations_roles_and_jitter_deterministically() {
        let rcfg = PositionRandomizationConfig {
            enabled: true,
            attr_jitter: 0.08,
            mid_swap_prob: 0.5,
            randomize_teams: true,
        };
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim_a = MatchSim::new_chacha(cfg, 777, 0);
        let mut sim_b = MatchSim::new_chacha(cfg, 777, 0);
        let gk0_before = (sim_a.players[0].speed, sim_a.players[0].gk, sim_a.players[0].role);

        apply_position_randomization(&mut sim_a, &rcfg, [true, true], true);
        apply_position_randomization(&mut sim_b, &rcfg, [true, true], true);

        // 确定性：同种子结果逐位一致
        assert_eq!(sim_a.cfg.home_formation, sim_b.cfg.home_formation);
        assert_eq!(sim_a.cfg.away_formation, sim_b.cfg.away_formation);
        for i in 0..22 {
            assert_eq!(sim_a.players[i].role, sim_b.players[i].role);
            assert_eq!(sim_a.players[i].home_anchor, sim_b.players[i].home_anchor);
            assert_eq!(sim_a.players[i].speed, sim_b.players[i].speed);
            assert_eq!(sim_a.players[i].defense, sim_b.players[i].defense);
        }
        // 门将槽位 0 保持不变
        assert_eq!(
            (sim_a.players[0].speed, sim_a.players[0].gk, sim_a.players[0].role),
            gk0_before
        );
        // 所有抖动后的外场能力均严格落在 [0.45, 0.99]
        for s in 1..11 {
            let p = &sim_a.players[s];
            for v in [
                p.speed, p.accel, p.shoot_power, p.shoot_acc, p.pass, p.dribble, p.defense, p.header,
            ] {
                assert!((0.45..=0.99).contains(&v), "stat out of clamp range: {v}");
            }
        }
        // 多个不同种子可覆盖全部 6 种阵型
        let mut seen = [false; 6];
        for seed in 0..120u64 {
            let mut s = MatchSim::new_chacha(cfg, 1000 + seed, 0);
            apply_position_randomization(&mut s, &rcfg, [true, false], false);
            let idx = Formation::ALL
                .iter()
                .position(|&f| f == s.cfg.home_formation)
                .unwrap();
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&x| x), "not all 6 formations sampled: {seen:?}");
    }

    #[test]
    fn swap_outfield_roles_updates_obs_anchors_without_teleporting() {
        use crate::action_exec::NUM_ACTION_KINDS;
        use crate::obs::{extract_obs_into, EGO_OBS_DIM, ENTITY_DIM, MAX_ENTITIES};
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 321, 0);
        sim.apply_formation(0, Formation::F442);
        sim.setup_kickoff(0, true);
        sim.phase = MatchPhase::Playing;

        // F442: slot 2 是 Def (-0.66, -0.22)，slot 9 是 Fwd (0.24, -0.22)
        assert_eq!(sim.players[2].role, PlayerRole::Def);
        assert_eq!(sim.players[9].role, PlayerRole::Fwd);
        let pos2_before = sim.players[2].pos;
        let pos9_before = sim.players[9].pos;

        let mut ego_before = vec![0.0f32; 22 * EGO_OBS_DIM];
        let mut ent = vec![0.0f32; 22 * MAX_ENTITIES * ENTITY_DIM];
        let mut em = vec![0u8; 22 * MAX_ENTITIES];
        let mut am = vec![0u8; 22 * NUM_ACTION_KINDS];
        extract_obs_into(&sim, None, &mut ego_before, &mut ent, &mut em, &mut am);

        assert!(swap_outfield_roles(&mut sim, 0, 2, 9));
        // 绝不瞬移位置
        assert_eq!(sim.players[2].pos, pos2_before);
        assert_eq!(sim.players[9].pos, pos9_before);
        assert_eq!(sim.players[2].role, PlayerRole::Fwd);
        assert_eq!(sim.players[9].role, PlayerRole::Def);

        let mut ego_after = vec![0.0f32; 22 * EGO_OBS_DIM];
        extract_obs_into(&sim, None, &mut ego_after, &mut ent, &mut em, &mut am);

        // obs_v1 ego[32..36] 为角色 one-hot（Def=33, Fwd=35），ego[30] 为纵向锚点偏移
        let b2 = 2 * EGO_OBS_DIM;
        let b9 = 9 * EGO_OBS_DIM;
        assert_eq!(ego_before[b9 + 35], 1.0);
        assert_eq!(ego_after[b9 + 33], 1.0);
        assert_eq!(ego_before[b2 + 33], 1.0);
        assert_eq!(ego_after[b2 + 35], 1.0);
        // 原前锋 9 号改为后卫后，纵向锚点偏移应大幅指向后方（显著变负）
        assert!(
            ego_after[b9 + 30] < ego_before[b9 + 30] - 0.35,
            "swapped Fwd->Def anchor delta should jump backward: before={} after={}",
            ego_before[b9 + 30],
            ego_after[b9 + 30]
        );
        // 原后卫 2 号改为前锋后，纵向锚点偏移应大幅指向前方（显著变正）
        assert!(
            ego_after[b2 + 30] > ego_before[b2 + 30] + 0.35,
            "swapped Def->Fwd anchor delta should jump forward: before={} after={}",
            ego_before[b2 + 30],
            ego_after[b2 + 30]
        );
    }
}
