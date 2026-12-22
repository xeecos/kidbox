//! 基于势能的稠密奖励塑形（PBRS）与 12×8 预期威胁（xT）表。
//!
//! 设计要点（M2.3 课程学习版）：
//! - 球队势能 `Φ_team = 持球溢价 + xT(球位)`：持球方为正、对方持球为负；
//!   无人控球时固定为 `0.5 × 持球溢价`（没有场地推进项），堵住「把球捅向前场后丢权」的刷分路径。
//!   循环倒脚/回传闭环的净收益恒 `≤ 0`（严格 PBRS）。
//! - 射门奖励按到球门距离的 xG 近似加权（远射几乎为 0、近门高），且射门步照常结算
//!   势能差，使「远射丢权」为负、近距离高质量起脚与进球为正，引导先渗透再终结。
//! - 抢断奖励只按真实球权转换结算（不读取会被起铲刷数的 `stats.tackles`）。
//! - 个体无球支援势能：本方持球时奖励「前插 + 拉开空当 − 扎堆球边」，对方持球时
//!   仅奖励最近一人上抢、其余保持球门侧保护，避免全员追球。
//! - 进球/失球终局项永不衰减；`shaping_scale` 随训练步数退火至 0。

use crate::math::Vec3;
use crate::sim::{MatchSim, PITCH_HALF_X, PITCH_HALF_Z};
use crate::teams::PlayerRole;

/// 持球溢价：同一位置持球的价值高于松球/对方持球，防止「把球踢远丢权」刷推进分。
pub const POSSESSION_PREMIUM: f32 = 0.20;

/// 12（纵深：己方底线 -> 对方底线）× 8（宽度：对称边路 -> 中路）预期威胁（xT）基础网格。
pub const XT_GRID: [[f32; 8]; 12] = [
    [0.0038, 0.0044, 0.0050, 0.0054, 0.0054, 0.0050, 0.0044, 0.0038],
    [0.0052, 0.0062, 0.0072, 0.0078, 0.0078, 0.0072, 0.0062, 0.0052],
    [0.0074, 0.0088, 0.0102, 0.0110, 0.0110, 0.0102, 0.0088, 0.0074],
    [0.0102, 0.0120, 0.0138, 0.0148, 0.0148, 0.0138, 0.0120, 0.0102],
    [0.0138, 0.0160, 0.0182, 0.0196, 0.0196, 0.0182, 0.0160, 0.0138],
    [0.0180, 0.0208, 0.0238, 0.0256, 0.0256, 0.0238, 0.0208, 0.0180],
    [0.0235, 0.0272, 0.0312, 0.0340, 0.0340, 0.0312, 0.0272, 0.0235],
    [0.0310, 0.0365, 0.0425, 0.0468, 0.0468, 0.0425, 0.0365, 0.0310],
    [0.0420, 0.0510, 0.0615, 0.0685, 0.0685, 0.0615, 0.0510, 0.0420],
    [0.0560, 0.0730, 0.0950, 0.1120, 0.1120, 0.0950, 0.0730, 0.0560],
    [0.0720, 0.1050, 0.1550, 0.2150, 0.2150, 0.1550, 0.1050, 0.0720],
    [0.0900, 0.1400, 0.2400, 0.3800, 0.3800, 0.2400, 0.1400, 0.0900],
];

/// 在进攻归一化平面 `(u, v)` 上双线性插值查询预期威胁值 `xT`。
#[inline]
pub fn xt_at(u: f32, v: f32) -> f32 {
    let nu = ((u + PITCH_HALF_X) / (PITCH_HALF_X * 2.0)).clamp(0.0, 1.0) * 11.0;
    let nv = ((v + PITCH_HALF_Z) / (PITCH_HALF_Z * 2.0)).clamp(0.0, 1.0) * 7.0;

    let r0 = (nu.floor() as usize).min(11);
    let r1 = (r0 + 1).min(11);
    let c0 = (nv.floor() as usize).min(7);
    let c1 = (c0 + 1).min(7);

    let tr = nu - r0 as f32;
    let tc = nv - c0 as f32;

    let v00 = XT_GRID[r0][c0];
    let v01 = XT_GRID[r0][c1];
    let v10 = XT_GRID[r1][c0];
    let v11 = XT_GRID[r1][c1];

    let top = v00 + (v01 - v00) * tc;
    let bot = v10 + (v11 - v10) * tc;
    top + (bot - top) * tr
}

#[derive(Clone, Copy, Debug)]
pub struct RewardConfig {
    pub gamma: f32,
    pub shaping_scale: f32,
    /// 兼容字段（M2.x 配置/接口保留；个体无球塑形已改为按位置势能逐人结算）。
    pub team_spirit: f32,
    pub goal_reward: f32,
    pub pbrs_xt_weight: f32,
    /// 球权由对方转入本方（真实抢断/拦截成功）时的一次性奖励。
    pub possession_gain_weight: f32,
    /// 质量加权射门奖励：`shot_xg_weight * exp(-(shot_dist - 8) / 7)`，只鼓励近距离高质量起脚。
    pub shot_xg_weight: f32,
    /// 传球成功奖励（仅小额；推进价值主要由 xT 势能差结算，避免来回倒脚 ping-pong 刷分）。
    pub pass_complete_weight: f32,
    /// 无球支援/防守位置势能权重（逐球员 PBRS）。
    pub support_potential_weight: f32,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            shaping_scale: 1.0,
            team_spirit: 0.5,
            goal_reward: 8.0,
            pbrs_xt_weight: 4.0,
            possession_gain_weight: 0.15,
            shot_xg_weight: 2.2,
            // 仅象征性非负；推进价值全部由 xT 势能差结算，保证来回倒脚循环净收益 ≤ 0。
            pass_complete_weight: 0.02,
            support_potential_weight: 2.0,
        }
    }
}

/// 球队级「球权 + 推进」势能 `Φ_team(s)`。
///
/// - 己方控球：`+POSSESSION_PREMIUM + xT(球位)`
/// - 对方控球：`-(POSSESSION_PREMIUM + xT(对方进攻视角球位))`
/// - 无人控球：固定 `0.5 * POSSESSION_PREMIUM`（不含场地推进项，避免盲目大脚/丢球滚向前场刷分）
pub fn team_xt_potential(sim: &MatchSim, team: usize) -> f32 {
    let atk = sim.attack_dir(team);
    let bu = sim.ball.pos.x * atk;
    let bv = sim.ball.pos.z * atk;
    let my_xt = xt_at(bu, bv);
    let opp_xt = xt_at(-bu, -bv);
    let prem = POSSESSION_PREMIUM;
    match sim.ball.owner.map(|o| o / 11) {
        Some(t) if t == team => prem + my_xt,
        Some(_) => -(prem + opp_xt),
        None => 0.5 * prem,
    }
}

#[inline]
fn point_to_segment_dist_xz(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = Vec3::new(b.x - a.x, 0.0, b.z - a.z);
    let ap = Vec3::new(p.x - a.x, 0.0, p.z - a.z);
    let len2 = ab.x * ab.x + ab.z * ab.z;
    if len2 < 1e-6 {
        return ap.xz_len();
    }
    let t = ((ap.x * ab.x + ap.z * ab.z) / len2).clamp(0.0, 1.0);
    let proj = Vec3::new(a.x + ab.x * t, 0.0, a.z + ab.z * t);
    Vec3::new(p.x - proj.x, 0.0, p.z - proj.z).xz_len()
}

/// 无球球员位置势能 `Φ_support[i]`（门将/未激活为 0，范围约 `[-0.2, 0.16]`）：
///
/// - 本方控球（非持球人）：前插（领先球位的归一化纵深） + 空当（离最近对手的距离） − 扎堆（贴近持球人）。
/// - 对方控球：离球最近的一人获得「上抢」势能，其余人获得「球门侧保护」（离 ball→己方球门连线距离）。
/// - 松球：离球最近的一人去争抢，其余保持原位（0）。
pub fn player_support_potentials(sim: &MatchSim) -> [f32; 22] {
    let mut out = [0.0f32; 22];
    let owner = sim.ball.owner;
    let owner_team = owner.map(|o| o / 11);
    let ball = sim.ball.pos;

    for t in 0..2 {
        let opp = 1 - t;
        let atk = sim.attack_dir(t);
        match owner_team {
            Some(ot) if ot == t => {
                let owner_idx = owner.unwrap();
                for s in 1..11 {
                    let i = t * 11 + s;
                    if !sim.players[i].is_available() || i == owner_idx {
                        continue;
                    }
                    let p = &sim.players[i];
                    let ahead = (((p.pos.x - ball.x) * atk) / 15.0).clamp(-0.5, 1.0);
                    let mut d_opp = 12.0f32;
                    for os in 1..11 {
                        let oi = opp * 11 + os;
                        if sim.players[oi].is_available() {
                            let d = p.pos.dist_xz(sim.players[oi].pos);
                            if d < d_opp {
                                d_opp = d;
                            }
                        }
                    }
                    let open = d_opp.min(6.0) / 6.0;
                    let d_ball = p.pos.dist_xz(ball);
                    let crowd = (1.0 - d_ball / 6.0).max(0.0);
                    out[i] = 0.10 * ahead + 0.05 * open - 0.12 * crowd;
                }
            }
            Some(_) => {
                // 对方控球：最近者上抢，其余站 ball→己方球门 连线一侧保护
                let mut nearest: Option<usize> = None;
                let mut nd = f32::MAX;
                for s in 1..11 {
                    let i = t * 11 + s;
                    if !sim.players[i].is_available() {
                        continue;
                    }
                    let d = sim.players[i].pos.dist_xz(ball);
                    if d < nd {
                        nd = d;
                        nearest = Some(i);
                    }
                }
                let own_goal = Vec3::new(-PITCH_HALF_X * atk, 0.0, 0.0);
                for s in 1..11 {
                    let i = t * 11 + s;
                    if !sim.players[i].is_available() {
                        continue;
                    }
                    if Some(i) == nearest {
                        out[i] = -0.12 * (nd.min(20.0) / 20.0);
                    } else {
                        let d_line = point_to_segment_dist_xz(sim.players[i].pos, ball, own_goal);
                        out[i] = -0.10 * (d_line.min(15.0) / 15.0);
                    }
                }
            }
            None => {
                // 松球：只有离球最近的本方外场球员去争抢
                let mut nearest: Option<usize> = None;
                let mut nd = f32::MAX;
                for s in 1..11 {
                    let i = t * 11 + s;
                    if !sim.players[i].is_available() {
                        continue;
                    }
                    let d = sim.players[i].pos.dist_xz(ball);
                    if d < nd {
                        nd = d;
                        nearest = Some(i);
                    }
                }
                if let Some(ni) = nearest {
                    out[ni] = -0.10 * (nd.min(20.0) / 20.0);
                }
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct RewardSnapshot {
    pub score: [u32; 2],
    pub owner_team: Option<usize>,
    pub ball_pos: Vec3,
    pub attack_dir: [f32; 2],
    pub passes_completed: [u32; 2],
    pub tackles: [u32; 2],
    pub shots: [u32; 2],
    pub shots_on_target: [u32; 2],
    pub team_pot: [f32; 2],
    pub support_pot: [f32; 22],
}

impl RewardSnapshot {
    pub fn capture(sim: &MatchSim) -> Self {
        Self {
            score: sim.score,
            owner_team: sim.ball.owner.map(|o| o / 11),
            ball_pos: sim.ball.pos,
            attack_dir: [sim.attack_dir(0), sim.attack_dir(1)],
            passes_completed: [
                sim.stats[0].passes_completed,
                sim.stats[1].passes_completed,
            ],
            tackles: [sim.stats[0].tackles, sim.stats[1].tackles],
            shots: [sim.stats[0].shots, sim.stats[1].shots],
            shots_on_target: [
                sim.stats[0].shots_on_target,
                sim.stats[1].shots_on_target,
            ],
            team_pot: [team_xt_potential(sim, 0), team_xt_potential(sim, 1)],
            support_pot: player_support_potentials(sim),
        }
    }
}

/// 根据决策步前后快照计算 22 名球员的步奖励（在自动重置前调用）。
pub fn compute_step_rewards(
    prev: &RewardSnapshot,
    sim: &MatchSim,
    cfg: &RewardConfig,
) -> [f32; 22] {
    let goal_delta = [
        sim.score[0].saturating_sub(prev.score[0]),
        sim.score[1].saturating_sub(prev.score[1]),
    ];
    let any_goal = goal_delta[0] > 0 || goal_delta[1] > 0;
    let scale = cfg.shaping_scale.clamp(0.0, 1.0);
    let cur_owner_team = sim.ball.owner.map(|o| o / 11);
    let shot_d = [
        sim.stats[0].shots.saturating_sub(prev.shots[0]),
        sim.stats[1].shots.saturating_sub(prev.shots[1]),
    ];
    let any_shot = shot_d[0] > 0 || shot_d[1] > 0;

    let mut team_reward = [0.0f32; 2];
    for t in 0..2 {
        let opp = 1 - t;
        let goal_term = (goal_delta[t] as f32 - goal_delta[opp] as f32) * cfg.goal_reward;
        let mut sh = 0.0f32;

        if scale > 0.0 && !any_goal {
            // 1) 球权 + 推进势能差（射门步照常结算：远射放弃球权会被扣分，近距离射门由 xG 抵消后仍为正）
            let cur_pot = team_xt_potential(sim, t);
            sh += cfg.pbrs_xt_weight * (cfg.gamma * cur_pot - prev.team_pot[t]);

            // 2) 事件奖励。注意：不再直接使用 `stats.tackles`（滑铲起脚即 +1，
            //    与真实抢断无关，会被原地滑铲刷分）；真实抢断只通过下面的球权转换结算。
            if cur_owner_team == Some(t) && prev.owner_team == Some(opp) {
                sh += cfg.possession_gain_weight;
            }
            let comp_d = sim.stats[t]
                .passes_completed
                .saturating_sub(prev.passes_completed[t]);
            if comp_d > 0 {
                sh += comp_d as f32 * cfg.pass_complete_weight;
            }
            if shot_d[t] > 0 {
                let goal_x = if sim.attack_dir(t) > 0.0 {
                    PITCH_HALF_X
                } else {
                    -PITCH_HALF_X
                };
                let dx = goal_x - prev.ball_pos.x;
                let dz = prev.ball_pos.z;
                let dist = (dx * dx + dz * dz).sqrt();
                let xg = (-(dist - 8.0) / 7.0).exp().clamp(0.0, 1.0);
                sh += shot_d[t] as f32 * cfg.shot_xg_weight * xg;
            }
        }
        team_reward[t] = goal_term + scale * sh;
    }

    let skip_support = any_goal || any_shot;
    let cur_support = if scale > 0.0 && !skip_support {
        player_support_potentials(sim)
    } else {
        [0.0f32; 22]
    };

    let mut rewards = [0.0f32; 22];
    for i in 0..22 {
        let p = &sim.players[i];
        if !p.is_available() || p.role == PlayerRole::Gk {
            continue;
        }
        let t = i / 11;
        let mut r = team_reward[t];
        if scale > 0.0 && !skip_support {
            r += scale
                * cfg.support_potential_weight
                * (cfg.gamma * cur_support[i] - prev.support_pot[i]);
        }
        rewards[i] = r;
    }
    rewards
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::MatchConfig;

    #[test]
    fn xt_grid_increases_toward_opponent_goal_and_is_symmetric() {
        assert!(xt_at(45.0, 0.0) > xt_at(20.0, 0.0));
        assert!(xt_at(20.0, 0.0) > xt_at(0.0, 0.0));
        assert!(xt_at(0.0, 0.0) > xt_at(-45.0, 0.0));
        assert!((xt_at(35.0, 12.0) - xt_at(35.0, -12.0)).abs() < 1e-6);
        assert!(xt_at(48.0, 0.0) > xt_at(48.0, 28.0));
    }

    #[test]
    fn possession_premium_orders_own_ball_above_loose_and_opponent_ball() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 1, 0);
        sim.ball.pos = Vec3::new(30.0, 0.22, 0.0);

        sim.ball.owner = Some(10);
        let own = team_xt_potential(&sim, 0);
        sim.ball.owner = None;
        let loose = team_xt_potential(&sim, 0);
        sim.ball.owner = Some(15);
        let opp = team_xt_potential(&sim, 0);
        assert!(own > loose && loose > opp, "own={own} loose={loose} opp={opp}");

        // 松球推进到门前也不应超过同队在中前场持球（堵住捅远丢权刷分）
        sim.ball.pos = Vec3::new(48.0, 0.22, 0.0);
        sim.ball.owner = None;
        let loose_front = team_xt_potential(&sim, 0);
        sim.ball.pos = Vec3::new(30.0, 0.22, 0.0);
        sim.ball.owner = Some(10);
        let own_mid = team_xt_potential(&sim, 0);
        assert!(
            own_mid > loose_front,
            "own_mid={own_mid} should exceed loose_front={loose_front}"
        );
    }

    #[test]
    fn pbrs_closed_loop_cannot_farm_positive_reward() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 1, 0);
        sim.home_attack_dir = 1.0;
        sim.ball.owner = Some(10);
        let rcfg = RewardConfig {
            gamma: 0.99,
            shaping_scale: 1.0,
            team_spirit: 1.0,
            ..RewardConfig::default()
        };

        let waypoints = [
            Vec3::new(-10.0, 0.22, -5.0),
            Vec3::new(15.0, 0.22, -5.0),
            Vec3::new(15.0, 0.22, 5.0),
            Vec3::new(-10.0, 0.22, 5.0),
            Vec3::new(-10.0, 0.22, -5.0),
        ];
        sim.ball.pos = waypoints[0];
        let mut total_discounted = 0.0f32;
        let mut disc = 1.0f32;
        for w in &waypoints[1..] {
            let prev = RewardSnapshot::capture(&sim);
            sim.ball.pos = *w;
            let r = compute_step_rewards(&prev, &sim, &rcfg);
            total_discounted += disc * r[10];
            disc *= rcfg.gamma;
        }
        // 严格 PBRS 闭环：折现总回报应等于 (γ^N - 1) * Φ(s_0) <= 0
        assert!(
            total_discounted <= 1e-5,
            "closed loop should not yield positive reward: {total_discounted}"
        );
    }

    #[test]
    fn shaping_scale_zero_preserves_only_goal_reward() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 2, 0);
        sim.home_attack_dir = 1.0;
        sim.ball.owner = Some(10);
        sim.ball.pos = Vec3::new(0.0, 0.22, 0.0);
        let prev = RewardSnapshot::capture(&sim);

        sim.ball.pos = Vec3::new(40.0, 0.22, 0.0);
        sim.stats[0].passes_completed += 1;
        let rcfg = RewardConfig {
            shaping_scale: 0.0,
            ..RewardConfig::default()
        };
        let r = compute_step_rewards(&prev, &sim, &rcfg);
        assert_eq!(r[10], 0.0);
        assert_eq!(r[21], 0.0);
    }

    #[test]
    fn goal_scored_yields_strong_positive_home_and_negative_away_reward() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 3, 0);
        let prev = RewardSnapshot::capture(&sim);
        sim.score[0] += 1;
        let rcfg = RewardConfig::default();
        let r = compute_step_rewards(&prev, &sim, &rcfg);
        assert_eq!(r[10], rcfg.goal_reward);
        assert_eq!(r[21], -rcfg.goal_reward);
        // 门将不参与外场奖励
        assert_eq!(r[0], 0.0);
        assert_eq!(r[11], 0.0);
    }

    #[test]
    fn close_range_shot_xg_reward_exceeds_long_range_shot() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mk = |bx: f32| -> f32 {
            let mut sim = MatchSim::new_chacha(cfg, 5, 0);
            sim.ball.owner = Some(10);
            sim.players[10].pos = Vec3::new(bx, 0.0, 0.0);
            sim.ball.pos = Vec3::new(bx, 0.22, 0.0);
            let prev = RewardSnapshot::capture(&sim);
            sim.stats[0].shots += 1;
            sim.ball.owner = None;
            sim.ball.pos = Vec3::new(bx + 2.0, 0.22, 0.0);
            compute_step_rewards(&prev, &sim, &RewardConfig::default())[10]
        };
        let close = mk(44.0);
        let far = mk(25.0);
        assert!(
            close > far + 0.4,
            "close shot reward {close} should dominate long shot reward {far}"
        );
    }

    #[test]
    fn forward_pass_completion_rewards_more_than_backward_pass() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mk = |from_x: f32, to_x: f32| -> f32 {
            let mut sim = MatchSim::new_chacha(cfg, 6, 0);
            sim.ball.owner = Some(10);
            sim.players[10].pos = Vec3::new(from_x, 0.0, 0.0);
            sim.ball.pos = Vec3::new(from_x, 0.22, 0.0);
            let prev = RewardSnapshot::capture(&sim);
            sim.stats[0].passes += 1;
            sim.stats[0].passes_completed += 1;
            sim.ball.pass_release_pos = Vec3::new(from_x, 0.22, 0.0);
            sim.players[9].pos = Vec3::new(to_x, 0.0, 0.0);
            sim.ball.owner = Some(9);
            sim.ball.pos = Vec3::new(to_x, 0.22, 0.0);
            compute_step_rewards(&prev, &sim, &RewardConfig::default())[10]
        };
        let fwd = mk(20.0, 32.0);
        let back = mk(20.0, 10.0);
        // 向后传球让传球人留在球前方，会拿到少量「前插位置」势能，因此差距不悬殊；
        // 但推进方向整体仍更优（前传把球送到更靠前的持球点，xT 势能更高）。
        assert!(
            fwd > back + 0.01,
            "forward pass reward {fwd} should exceed backward pass reward {back}"
        );
    }

    #[test]
    fn support_potential_prefers_forward_run_and_penalizes_crowding() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 7, 0);
        sim.home_attack_dir = 1.0;
        sim.ball.owner = Some(10);
        sim.players[10].pos = Vec3::new(30.0, 0.0, 0.0);
        sim.ball.pos = Vec3::new(30.5, 0.22, 0.0);
        // 客队全部拉开到远端，保证主队 9 号处于空当
        for s in 0..11 {
            sim.players[11 + s].pos = Vec3::new(-40.0, 0.0, -28.0 + s as f32 * 0.1);
        }
        sim.players[9].pos = Vec3::new(42.0, 0.0, 12.0);
        let open_run = player_support_potentials(&sim)[9];

        sim.players[9].pos = Vec3::new(31.0, 0.0, 0.5); // 贴着持球人扎堆
        let crowded = player_support_potentials(&sim)[9];

        sim.players[9].pos = Vec3::new(20.0, 0.0, 12.0); // 回撤落后于球
        let behind = player_support_potentials(&sim)[9];

        assert!(
            open_run > crowded + 0.05,
            "open forward run {open_run} should beat crowding {crowded}"
        );
        assert!(
            open_run > behind + 0.05,
            "open forward run {open_run} should beat dropping behind {behind}"
        );
    }

    #[test]
    fn defending_potential_only_presses_with_nearest_player() {
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 8, 0);
        sim.home_attack_dir = 1.0;
        sim.ball.owner = Some(15);
        sim.players[15].pos = Vec3::new(0.0, 0.0, 0.0);
        sim.ball.pos = Vec3::new(0.5, 0.22, 0.0);
        sim.players[10].pos = Vec3::new(3.0, 0.0, 0.0); // 最近
        sim.players[9].pos = Vec3::new(30.0, 0.0, 20.0); // 远离球但回防线路
        let pot = player_support_potentials(&sim);
        assert!(pot[10] > pot[9] - 0.001, "nearest presser {} vs far {}", pot[10], pot[9]);
        // 最近上抢者离球越近势能越高
        sim.players[10].pos = Vec3::new(12.0, 0.0, 0.0);
        let pot_far = player_support_potentials(&sim)[10];
        assert!(pot[10] > pot_far, "closer presser potential should be higher");
    }
}
