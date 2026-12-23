//! 零堆分配 `obs_v1` 观测特征提取器。
//!
//! 全部特征采用进攻归一化相对坐标系（己方进攻方向始终为 `+u`，宽度为 `v`）：
//! - Self（14 维）
//! - Ball（12 维）
//! - Field & Role Anchor（10 维）
//! - Player Command `c`（12 维，M1–M3 默认全零占位，M4.1 起由 `command::TeamCommandState` 激活）
//! - Entities（`21 × 12` + `entity_mask: [u8; 21]`）
//! - Action Mask（`[u8; 8]`，与 `action_exec::ActionKind` 对齐）

use crate::action_exec::{compute_action_mask, NUM_ACTION_KINDS};
use crate::ai;
use crate::sim::{MatchPhase, MatchSim, BALL_RADIUS, PITCH_HALF_X, PITCH_HALF_Z};
use crate::teams::PlayerRole;

pub const SELF_DIM: usize = 14;
pub const BALL_DIM: usize = 12;
pub const FIELD_DIM: usize = 10;
pub const CMD_DIM: usize = 12;
pub const EGO_OBS_DIM: usize = SELF_DIM + BALL_DIM + FIELD_DIM + CMD_DIM; // 48
pub const MAX_ENTITIES: usize = 21;
pub const ENTITY_DIM: usize = 12;
/// 集中式 Critic（CTDE）单队视角全局状态维度：球(10) + 比赛上下文(6) + 22人×6 = 148。
pub const GLOBAL_STATE_DIM: usize = 10 + 6 + 22 * 6;

#[inline]
fn role_one_hot(role: PlayerRole) -> [f32; 4] {
    match role {
        PlayerRole::Gk => [1.0, 0.0, 0.0, 0.0],
        PlayerRole::Def => [0.0, 1.0, 0.0, 0.0],
        PlayerRole::Mid => [0.0, 0.0, 1.0, 0.0],
        PlayerRole::Wing => [0.0, 0.0, 0.5, 0.5],
        PlayerRole::Fwd => [0.0, 0.0, 0.0, 1.0],
    }
}

/// 将 22 名球员的 `obs_v1` 观测特征与合法动作掩码直接写入调用方预分配的连续切片（零堆分配）。
pub fn extract_obs_into(
    sim: &MatchSim,
    cmds: Option<&[[f32; CMD_DIM]; 22]>,
    out_ego: &mut [f32],
    out_entities: &mut [f32],
    out_entity_mask: &mut [u8],
    out_action_mask: &mut [u8],
) {
    assert_eq!(out_ego.len(), 22 * EGO_OBS_DIM);
    assert_eq!(out_entities.len(), 22 * MAX_ENTITIES * ENTITY_DIM);
    assert_eq!(out_entity_mask.len(), 22 * MAX_ENTITIES);
    assert_eq!(out_action_mask.len(), 22 * NUM_ACTION_KINDS);

    let anchors = [
        ai::compute_team_anchors(sim, 0),
        ai::compute_team_anchors(sim, 1),
    ];
    let bp = sim.ball.pos;
    let bv = sim.ball.vel;
    let bspin = sim.ball.spin;
    let owner = sim.ball.owner;

    for i in 0..22 {
        let mask = compute_action_mask(sim, i);
        let am_base = i * NUM_ACTION_KINDS;
        for k in 0..NUM_ACTION_KINDS {
            out_action_mask[am_base + k] = mask[k] as u8;
        }

        let ego_slice = &mut out_ego[i * EGO_OBS_DIM..(i + 1) * EGO_OBS_DIM];
        let ent_slice =
            &mut out_entities[i * MAX_ENTITIES * ENTITY_DIM..(i + 1) * MAX_ENTITIES * ENTITY_DIM];
        let em_slice = &mut out_entity_mask[i * MAX_ENTITIES..(i + 1) * MAX_ENTITIES];

        let p = &sim.players[i];
        if !p.is_available() {
            ego_slice.fill(0.0);
            ent_slice.fill(0.0);
            em_slice.fill(0);
            continue;
        }

        let team = i / 11;
        let slot = i % 11;
        let atk = sim.attack_dir(team);

        let pu = p.pos.x * atk;
        let pv = p.pos.z * atk;
        let pvu = p.vel.x * atk;
        let pvv = p.vel.z * atk;
        let cos_f = p.facing.cos() * atk;
        let sin_f = p.facing.sin() * atk;
        let is_owner = owner == Some(i);

        // 1) Self (14)
        ego_slice[0] = pu / PITCH_HALF_X;
        ego_slice[1] = pv / PITCH_HALF_Z;
        ego_slice[2] = pvu / 10.0;
        ego_slice[3] = pvv / 10.0;
        ego_slice[4] = cos_f;
        ego_slice[5] = sin_f;
        ego_slice[6] = p.stamina;
        ego_slice[7] = if is_owner { 1.0 } else { 0.0 };
        ego_slice[8] = p.kick_cd.clamp(0.0, 1.0);
        ego_slice[9] = p.speed;
        ego_slice[10] = p.pass;
        ego_slice[11] = p.shoot_acc;
        ego_slice[12] = p.dribble;
        ego_slice[13] = p.defense;

        // 2) Ball (12)
        let bu = bp.x * atk;
        let bv_z = bp.z * atk;
        let bvu = bv.x * atk;
        let bvv = bv.z * atk;
        let me_owner = if is_owner { 1.0 } else { 0.0 };
        let team_owner = if matches!(owner, Some(o) if o != i && o / 11 == team) {
            1.0
        } else {
            0.0
        };
        let opp_owner = if matches!(owner, Some(o) if o / 11 != team) {
            1.0
        } else {
            0.0
        };
        let bbase = SELF_DIM;
        ego_slice[bbase] = (bu - pu) / PITCH_HALF_X;
        ego_slice[bbase + 1] = (bp.y - BALL_RADIUS) / 5.0;
        ego_slice[bbase + 2] = (bv_z - pv) / PITCH_HALF_Z;
        ego_slice[bbase + 3] = bvu / 30.0;
        ego_slice[bbase + 4] = bv.y / 20.0;
        ego_slice[bbase + 5] = bvv / 30.0;
        ego_slice[bbase + 6] = bspin.x / 20.0;
        ego_slice[bbase + 7] = bspin.y / 20.0;
        ego_slice[bbase + 8] = bspin.z / 20.0;
        ego_slice[bbase + 9] = me_owner;
        ego_slice[bbase + 10] = team_owner;
        ego_slice[bbase + 11] = opp_owner;

        // 3) Field & Anchor (10)
        let anch = anchors[team][slot];
        let au = anch.x * atk;
        let av = anch.z * atk;
        let role_oh = role_one_hot(p.role);
        let fbase = SELF_DIM + BALL_DIM;
        ego_slice[fbase] = (PITCH_HALF_X - pu) / (PITCH_HALF_X * 2.0);
        ego_slice[fbase + 1] = -pv / (PITCH_HALF_Z * 2.0);
        ego_slice[fbase + 2] = (-PITCH_HALF_X - pu) / (PITCH_HALF_X * 2.0);
        ego_slice[fbase + 3] = -pv / (PITCH_HALF_Z * 2.0);
        ego_slice[fbase + 4] = (au - pu) / PITCH_HALF_X;
        ego_slice[fbase + 5] = (av - pv) / PITCH_HALF_Z;
        ego_slice[fbase + 6..fbase + 10].copy_from_slice(&role_oh);

        // 4) Player command vector c (12)
        let cbase = SELF_DIM + BALL_DIM + FIELD_DIM;
        if let Some(c) = cmds {
            ego_slice[cbase..cbase + CMD_DIM].copy_from_slice(&c[i]);
        } else {
            ego_slice[cbase..cbase + CMD_DIM].fill(0.0);
        }

        // 5) Entities (21 x 12): teammates (j != i) first, then opponents
        let mut cursor = 0usize;
        for is_mate in [true, false] {
            let target_team = if is_mate { team } else { 1 - team };
            for s in 0..11 {
                let j = target_team * 11 + s;
                if j == i {
                    continue;
                }
                let eb = cursor * ENTITY_DIM;
                let q = &sim.players[j];
                if !q.is_available() {
                    em_slice[cursor] = 0;
                    ent_slice[eb..eb + ENTITY_DIM].fill(0.0);
                } else {
                    em_slice[cursor] = 1;
                    let qu = q.pos.x * atk;
                    let qv = q.pos.z * atk;
                    let qvu = q.vel.x * atk;
                    let qvv = q.vel.z * atk;
                    let q_role = role_one_hot(q.role);
                    ent_slice[eb] = (qu - pu) / PITCH_HALF_X;
                    ent_slice[eb + 1] = (qv - pv) / PITCH_HALF_Z;
                    ent_slice[eb + 2] = (qvu - pvu) / 10.0;
                    ent_slice[eb + 3] = (qvv - pvv) / 10.0;
                    ent_slice[eb + 4] = q.facing.cos() * atk;
                    ent_slice[eb + 5] = q.facing.sin() * atk;
                    ent_slice[eb + 6] = if is_mate { 1.0 } else { -1.0 };
                    ent_slice[eb + 7] = if owner == Some(j) { 1.0 } else { 0.0 };
                    ent_slice[eb + 8..eb + 12].copy_from_slice(&q_role);
                }
                cursor += 1;
            }
        }
        debug_assert_eq!(cursor, MAX_ENTITIES);
    }
}

/// 提取集中式 Critic（CTDE）双队视角全局状态（长度必须为 `2 * GLOBAL_STATE_DIM`）。
pub fn extract_global_state_into(sim: &MatchSim, out_both_teams: &mut [f32]) {
    assert_eq!(out_both_teams.len(), 2 * GLOBAL_STATE_DIM);
    let bp = sim.ball.pos;
    let bv = sim.ball.vel;
    let bspin = sim.ball.spin;
    let owner = sim.ball.owner;
    let is_playing = if sim.phase == MatchPhase::Playing {
        1.0
    } else {
        0.0
    };
    let active_counts = [
        (0..11)
            .filter(|&s| sim.players[s].is_available())
            .count() as f32,
        (0..11)
            .filter(|&s| sim.players[11 + s].is_available())
            .count() as f32,
    ];

    for team in 0..2 {
        let opp = 1 - team;
        let atk = sim.attack_dir(team);
        let dst = &mut out_both_teams[team * GLOBAL_STATE_DIM..(team + 1) * GLOBAL_STATE_DIM];

        let owner_sign = match owner.map(|o| o / 11) {
            Some(t) if t == team => 1.0,
            Some(_) => -1.0,
            None => 0.0,
        };
        // Ball (10)
        dst[0] = (bp.x * atk) / PITCH_HALF_X;
        dst[1] = (bp.y - BALL_RADIUS) / 5.0;
        dst[2] = (bp.z * atk) / PITCH_HALF_Z;
        dst[3] = (bv.x * atk) / 30.0;
        dst[4] = bv.y / 20.0;
        dst[5] = (bv.z * atk) / 30.0;
        dst[6] = bspin.x / 20.0;
        dst[7] = bspin.y / 20.0;
        dst[8] = bspin.z / 20.0;
        dst[9] = owner_sign;

        // Context (6)
        dst[10] = (sim.score[team] as f32 - sim.score[opp] as f32) / 5.0;
        dst[11] = (sim.match_clock_secs / 5400.0).clamp(0.0, 1.5);
        dst[12] = if owner_sign > 0.0 { 1.0 } else { 0.0 };
        dst[13] = if owner_sign < 0.0 { 1.0 } else { 0.0 };
        dst[14] = is_playing;
        dst[15] = (active_counts[team] - active_counts[opp]) / 11.0;

        // Players (22 x 6): own team first, then opponent team
        let mut cursor = 16;
        for &target_team in &[team, opp] {
            for s in 0..11 {
                let idx = target_team * 11 + s;
                let p = &sim.players[idx];
                if !p.is_available() {
                    dst[cursor..cursor + 6].fill(0.0);
                } else {
                    dst[cursor] = 1.0;
                    dst[cursor + 1] = (p.pos.x * atk) / PITCH_HALF_X;
                    dst[cursor + 2] = (p.pos.z * atk) / PITCH_HALF_Z;
                    dst[cursor + 3] = (p.vel.x * atk) / 10.0;
                    dst[cursor + 4] = (p.vel.z * atk) / 10.0;
                    dst[cursor + 5] = if owner == Some(idx) { 1.0 } else { 0.0 };
                }
                cursor += 6;
            }
        }
        debug_assert_eq!(cursor, GLOBAL_STATE_DIM);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use crate::sim::MatchConfig;

    #[test]
    fn obs_v1_shapes_are_finite_and_mask_inactive_players() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 42, 0);
        sim.set_active_slots(&[0, 9, 10], &[0, 9, 10]);
        sim.setup_kickoff(0, true);

        let mut ego = vec![0.0f32; 22 * EGO_OBS_DIM];
        let mut ent = vec![0.0f32; 22 * MAX_ENTITIES * ENTITY_DIM];
        let mut emask = vec![0u8; 22 * MAX_ENTITIES];
        let mut amask = vec![0u8; 22 * NUM_ACTION_KINDS];

        extract_obs_into(&sim, None, &mut ego, &mut ent, &mut emask, &mut amask);

        assert!(ego.iter().all(|v| v.is_finite()));
        assert!(ent.iter().all(|v| v.is_finite()));
        // Active player sees 5 other active players (2 teammates + 3 opponents)
        let active_10_count: usize = emask[10 * MAX_ENTITIES..11 * MAX_ENTITIES]
            .iter()
            .map(|&m| m as usize)
            .sum();
        assert_eq!(active_10_count, 5);
        // Inactive player has zeroed ego and entity mask
        assert!(ego[5 * EGO_OBS_DIM..6 * EGO_OBS_DIM].iter().all(|&v| v == 0.0));
        assert!(emask[5 * MAX_ENTITIES..6 * MAX_ENTITIES].iter().all(|&m| m == 0));
    }

    #[test]
    fn obs_v1_is_symmetric_under_attack_dir_flip() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim_pos = MatchSim::new_chacha(cfg, 7, 0);
        let mut sim_neg = MatchSim::new_chacha(cfg, 7, 0);
        sim_pos.home_attack_dir = 1.0;
        sim_neg.home_attack_dir = -1.0;

        // 180° 镜像所有位置、速度、朝向与球体位置
        for p in &mut sim_neg.players {
            p.pos = Vec3::new(-p.pos.x, p.pos.y, -p.pos.z);
            p.vel = Vec3::new(-p.vel.x, p.vel.y, -p.vel.z);
            p.facing += std::f32::consts::PI;
        }
        sim_neg.ball.pos = Vec3::new(-sim_neg.ball.pos.x, sim_neg.ball.pos.y, -sim_neg.ball.pos.z);
        sim_neg.ball.vel = Vec3::new(-sim_neg.ball.vel.x, sim_neg.ball.vel.y, -sim_neg.ball.vel.z);

        let mut ego_a = vec![0.0f32; 22 * EGO_OBS_DIM];
        let mut ent_a = vec![0.0f32; 22 * MAX_ENTITIES * ENTITY_DIM];
        let mut em_a = vec![0u8; 22 * MAX_ENTITIES];
        let mut am_a = vec![0u8; 22 * NUM_ACTION_KINDS];
        extract_obs_into(&sim_pos, None, &mut ego_a, &mut ent_a, &mut em_a, &mut am_a);

        let mut ego_b = vec![0.0f32; 22 * EGO_OBS_DIM];
        let mut ent_b = vec![0.0f32; 22 * MAX_ENTITIES * ENTITY_DIM];
        let mut em_b = vec![0u8; 22 * MAX_ENTITIES];
        let mut am_b = vec![0u8; 22 * NUM_ACTION_KINDS];
        extract_obs_into(&sim_neg, None, &mut ego_b, &mut ent_b, &mut em_b, &mut am_b);

        for k in 0..EGO_OBS_DIM {
            let a = ego_a[10 * EGO_OBS_DIM + k];
            let b = ego_b[10 * EGO_OBS_DIM + k];
            assert!(
                (a - b).abs() < 1e-4,
                "ego feature[{k}] mismatch under attack flip: {a} vs {b}"
            );
        }

        let mut gs_a = vec![0.0f32; 2 * GLOBAL_STATE_DIM];
        let mut gs_b = vec![0.0f32; 2 * GLOBAL_STATE_DIM];
        extract_global_state_into(&sim_pos, &mut gs_a);
        extract_global_state_into(&sim_neg, &mut gs_b);
        assert!(gs_a.iter().all(|v| v.is_finite()));
        for k in 0..GLOBAL_STATE_DIM {
            assert!(
                (gs_a[k] - gs_b[k]).abs() < 1e-4,
                "global_state[{k}] mismatch under attack flip: {} vs {}",
                gs_a[k],
                gs_b[k]
            );
        }
    }
}
