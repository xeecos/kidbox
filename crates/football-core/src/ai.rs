//! 现代足球战术 AI：动态紧凑阵型线、四角色防守（逼抢/协防保护/封堵传球线/混合盯人）、
//! 无球进攻跑位（接应三角/反越位斜插/禁区包抄）、效用函数持球决策与多方向避障盘带，
//! 同时保留守门员 100% 自主扑救/抱球/出击逻辑。

use crate::command::{MicroCommandKind, PlayerCommand};
use crate::math::{lerp, Vec2, Vec3};
use crate::physics::{self, BallTuning};
use crate::sim::{
    MatchSim, PlayerAction, GOAL_HALF_Z, GOAL_HEIGHT, PENALTY_BOX_HALF_Z, PENALTY_BOX_X,
    PITCH_HALF_X, PITCH_HALF_Z,
};
use crate::teams::PlayerRole;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DefRole {
    Zone,
    Press,
    Cover,
    Screen(usize),
    Mark(usize),
    Intercept,
}

#[derive(Clone, Copy)]
enum AtkRole {
    Zone,
    Support(i8),
    ChannelRun(f32),
    BoxCrash(i8),
}

#[derive(Clone, Copy)]
struct TeamBlock {
    atk: f32,
    def_line_u: f32,
    block_len: f32,
    min_ax: f32,
    max_ax: f32,
    has_team_ball: bool,
    opp_offside_u: f32,
    width_mult: f32,
    flank_shift_z: f32,
}

impl TeamBlock {
    fn zonal_anchor(&self, home_anchor: (f32, f32), role: PlayerRole, bp: Vec3) -> Vec3 {
        let depth_t = ((home_anchor.0 - self.min_ax) / (self.max_ax - self.min_ax).max(0.1))
            .clamp(0.0, 1.0);
        let mut u = self.def_line_u + depth_t * self.block_len;
        // 防守阵型稍宽、向球侧横移收敛更克制，避免中场无球时全队被吸成一团
        let mut width_scale = (if self.has_team_ball { 0.96 } else { 0.90 }) * self.width_mult;

        // 边后卫攻守切换：进攻同侧套上助攻，防守弱侧内收保护后点
        if role == PlayerRole::Def && home_anchor.1.abs() > 0.45 {
            let flank_prod = (home_anchor.1 * self.atk) * bp.z;
            if self.has_team_ball && flank_prod > 0.0 {
                u += 8.0;
            } else if !self.has_team_ball && flank_prod < -4.0 {
                width_scale *= 0.84;
            }
        }

        if self.has_team_ball && role != PlayerRole::Def && u > 0.0 {
            u = u.min((self.opp_offside_u - 1.0).max(0.0));
        }
        let tx = (u * self.atk).clamp(-PITCH_HALF_X + 4.5, PITCH_HALF_X - 4.5);
        let ball_follow = if self.has_team_ball { 0.22 } else { 0.18 };
        let tz = (home_anchor.1 * self.atk * PITCH_HALF_Z * width_scale
            + bp.z * ball_follow
            + self.flank_shift_z)
            .clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5);
        Vec3::new(tx, 0.0, tz)
    }
}

/// 点 p 到线段 ab 在 XZ 平面上的最短距离。
#[inline]
pub fn point_to_segment_dist_xz(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let abx = b.x - a.x;
    let abz = b.z - a.z;
    let len2 = abx * abx + abz * abz;
    if len2 < 1e-6 {
        return p.dist_xz(a);
    }
    let t = (((p.x - a.x) * abx + (p.z - a.z) * abz) / len2).clamp(0.0, 1.0);
    let cx = a.x + abx * t;
    let cz = a.z + abz * t;
    let dx = p.x - cx;
    let dz = p.z - cz;
    (dx * dx + dz * dz).sqrt()
}

/// 计算己方防线在进攻归一化 X 轴（u = x * atk，己方底线=-52.5，中线=0，对方底线=+52.5）上的合理高度。
pub fn compute_defensive_line_u(
    ball_u: f32,
    has_team_ball: bool,
    mentality_shift: f32,
    deepest_opp_u: f32,
) -> f32 {
    let ment_m = mentality_shift * 38.0;
    if has_team_ball {
        let base = (ball_u - 25.0).clamp(-26.0, 6.0) + ment_m;
        return base.clamp(-30.0, 11.0);
    }

    let base = if ball_u >= 4.0 {
        (-15.0 + (ball_u - 4.0) * 0.28).clamp(-16.0, -3.0)
    } else if ball_u >= -32.0 {
        (ball_u - 13.0).clamp(-34.5, -15.0)
    } else {
        (-34.5 + (ball_u + 32.0) * 0.45).clamp(-41.0, -34.5)
    };
    let mut line = base + ment_m * 0.75;
    if deepest_opp_u < -18.0 && deepest_opp_u > -44.0 {
        line = line.min((deepest_opp_u - 1.5).max(-41.5));
    }
    line.clamp(-42.0, -2.0)
}

/// 计算进攻方看到的对手倒数第二名防守球员越位线（至少 >= 0.0，己方半场不越位）。
fn compute_offside_line_u(sim: &MatchSim, attacking_team: usize) -> f32 {
    let atk = sim.attack_dir(attacking_team);
    let opp = 1 - attacking_team;
    let mut max1 = -PITCH_HALF_X;
    let mut max2 = -PITCH_HALF_X;
    for s in 0..11 {
        let j = opp * 11 + s;
        if !sim.players[j].is_available() {
            continue;
        }
        let u = sim.players[j].pos.x * atk;
        if u > max1 {
            max2 = max1;
            max1 = u;
        } else if u > max2 {
            max2 = u;
        }
    }
    max2.max(0.0)
}

fn build_team_block(sim: &MatchSim, team: usize, has_team_ball: bool) -> TeamBlock {
    let atk = sim.attack_dir(team);
    let opp = 1 - team;
    let ball_u = sim.ball.pos.x * atk;
    let ment = if team == 0 {
        sim.home_mentality.x_shift()
    } else {
        sim.away_mentality.x_shift()
    };

    let mut deepest_opp_u = PITCH_HALF_X;
    for s in 1..11 {
        let j = opp * 11 + s;
        if !sim.players[j].is_available() {
            continue;
        }
        let u = sim.players[j].pos.x * atk;
        if u < deepest_opp_u {
            deepest_opp_u = u;
        }
    }

    let mut min_ax = 1.0f32;
    let mut max_ax = -1.0f32;
    for s in 1..11 {
        let i = team * 11 + s;
        let ax = sim.players[i].home_anchor.0;
        if ax < min_ax {
            min_ax = ax;
        }
        if ax > max_ax {
            max_ax = ax;
        }
    }

    let sl = sim.cmd_state.sliders[team].clamped();
    let ment_eff = if sl.is_neutral() {
        ment
    } else {
        ment + (sl.def_line - 0.5) * 0.28
    };
    let width_mult = if sl.is_neutral() {
        1.0
    } else {
        (1.0 + (sl.attack_width - 0.5) * 0.55).clamp(0.70, 1.30)
    };
    let ap = sim.adapt_params[team].clamped();
    let mut def_line_u = compute_defensive_line_u(ball_u, has_team_ball, ment_eff, deepest_opp_u);
    let mut block_len = if has_team_ball { 44.0 } else { 31.0 };
    let mut width_mult_eff = width_mult;
    let mut flank_shift_z = 0.0f32;
    if !ap.is_neutral() {
        def_line_u = (def_line_u + ap.def_line_offset_m).clamp(-44.0, 12.0);
        if !has_team_ball {
            block_len = (block_len + ap.compactness_offset_m).clamp(20.0, 42.0);
            flank_shift_z = ap.flank_shift_z;
        }
        width_mult_eff = (width_mult_eff + ap.width_bias).clamp(0.65, 1.35);
    }
    let opp_offside_u = compute_offside_line_u(sim, team);

    TeamBlock {
        atk,
        def_line_u,
        block_len,
        min_ax,
        max_ax,
        has_team_ball,
        opp_offside_u,
        width_mult: width_mult_eff,
        flank_shift_z,
    }
}

/// 计算指定球队 11 名球员当前的动态阵型锚点（复用于 `obs_v1` 观测特征提取）。
pub fn compute_team_anchors(sim: &MatchSim, team: usize) -> [Vec3; 11] {
    let bp = sim.ball.pos;
    let has_team_ball = sim
        .ball
        .owner
        .map(|o| o / 11 == team)
        .unwrap_or(sim.ball.last_touch_team == team);
    let blk = build_team_block(sim, team, has_team_ball);
    let mut anchors = [Vec3::ZERO; 11];
    anchors[0] = Vec3::new(-blk.atk * (PITCH_HALF_X - 2.0), 0.0, 0.0);
    for slot in 1..11 {
        let p = &sim.players[team * 11 + slot];
        anchors[slot] = blk.zonal_anchor(p.home_anchor, p.role, bp);
    }
    anchors
}

fn assign_def_roles(
    sim: &MatchSim,
    team: usize,
    block: &TeamBlock,
    anchors: &[Vec3; 11],
    loose_ball: bool,
) -> [DefRole; 11] {
    let mut roles = [DefRole::Zone; 11];
    let bp = sim.ball.pos;
    let owner = sim.ball.owner;
    let atk = block.atk;
    let ball_u = bp.x * atk;
    let opp = 1 - team;

    let is_eligible = |slot: usize| -> bool {
        let i = team * 11 + slot;
        sim.players[i].is_available() && !(team == 0 && !sim.cfg.ai_home && i == sim.active_home)
    };

    // 1) 机会拦截者：对方传球飞行中（owner 无、pass_team 有），最快到达拦截点的球员全速冲抢。
    //    完全松球（pass_team 也无）改由下方 `loose_chaser` 统一指派唯一追球者，
    //    这里不再叠加拦截者，避免同一队 2~3 人同时扑向松球。
    if !loose_ball && owner.is_none() && sim.ball.vel.xz_len() > 2.0 {
        let mut best_slot = None;
        let mut best_t = 1.36f32;
        for slot in 1..11 {
            if !is_eligible(slot) {
                continue;
            }
            let i = team * 11 + slot;
            let spd = sim.players[i].move_speed_cap(true, false);
            let (ip, t) = sim.predict_ball_intercept(sim.players[i].pos, spd);
            let d = sim.players[i].pos.dist_xz(ip);
            if t <= 1.35 && d <= spd * t + 0.65 && t < best_t {
                best_t = t;
                best_slot = Some(slot);
            }
        }
        if let Some(s) = best_slot {
            roles[s] = DefRole::Intercept;
        }
    }

    // 2) 主逼抢者（优先选择门侧球员，避免前锋从背后无效回追而中卫退守底线）
    let human_pressing = team == 0
        && !sim.cfg.ai_home
        && sim.active_home != 0
        && sim.players[sim.active_home].is_available()
        && sim.players[sim.active_home].pos.dist_xz(bp) < 8.5
        && sim.players[sim.active_home].pos.x * atk <= ball_u + 2.0;

    // 已有指定追球者时不再叠加主逼抢者：
    // - 松球：`loose_chaser` 已是本队唯一追球人（不再额外 Press）；
    // - 传球飞行中：`Intercept` 已在追球路（不再额外 Press）。
    let has_intercept = roles.iter().any(|r| matches!(r, DefRole::Intercept));
    let already_chasing = loose_ball || (owner.is_none() && has_intercept);
    if !human_pressing && !already_chasing {
        let mut best_slot = None;
        let mut best_cost = f32::MAX;
        for slot in 1..11 {
            if !is_eligible(slot) || roles[slot] != DefRole::Zone {
                continue;
            }
            let i = team * 11 + slot;
            let p = &sim.players[i];
            let p_u = p.pos.x * atk;
            let d = p.pos.dist_xz(bp);
            let wrong_side_pen = if p_u > ball_u + 1.5 {
                (p_u - ball_u) * 1.15 + 5.0
            } else {
                0.0
            };
            let role_pen = if ball_u < 0.0 && matches!(p.role, PlayerRole::Def | PlayerRole::Mid) {
                -1.5
            } else {
                0.0
            };
            let cost = d + wrong_side_pen + role_pen;
            if cost < best_cost {
                best_cost = cost;
                best_slot = Some(slot);
            }
        }
        if let Some(s) = best_slot {
            roles[s] = DefRole::Press;
        }
    }

    // 手动第二协防（按住 □）
    if team == 0 {
        if let Some(sp) = sim.second_press_idx {
            if sp > 0 && sp < 11 && is_eligible(sp) {
                roles[sp] = DefRole::Press;
            }
        }
    }

    // 3) 协防保护者（Cover）：第二名门侧中卫/后腰，封堵突破与射门路线
    let mut cover_slot = None;
    let mut cover_d = 22.0f32;
    for slot in 1..11 {
        if !is_eligible(slot) || roles[slot] != DefRole::Zone {
            continue;
        }
        let i = team * 11 + slot;
        let p = &sim.players[i];
        if !matches!(p.role, PlayerRole::Def | PlayerRole::Mid) {
            continue;
        }
        let p_u = p.pos.x * atk;
        if p_u > ball_u + 1.5 {
            continue;
        }
        let d = p.pos.dist_xz(bp);
        if d < cover_d {
            cover_d = d;
            cover_slot = Some(slot);
        }
    }
    if let Some(s) = cover_slot {
        roles[s] = DefRole::Cover;
    }

    let press_adj = sim.adapt_params[team].clamped().press_radius_offset_m;
    let search_radius = (16.0 + press_adj).clamp(10.0, 22.0);
    // 4) 封堵传球线（Screen）：对方持球时切入持球人与最危险接球点之间
    let mut screened_opp = None;
    if let Some(oi) = owner {
        let mut best_opp = None;
        let mut best_threat = -1e9f32;
        for os in 1..11 {
            let j = opp * 11 + os;
            if j == oi || !sim.players[j].is_available() {
                continue;
            }
            let op = sim.players[j].pos;
            let d = op.dist_xz(bp);
            if !(7.0..=26.0).contains(&d) {
                continue;
            }
            let opp_u = op.x * atk;
            if opp_u >= ball_u + 6.0 {
                continue;
            }
            let threat = -opp_u - op.z.abs() * 0.45 - d * 0.12;
            if threat > best_threat {
                best_threat = threat;
                best_opp = Some(j);
            }
        }
        if let Some(target_opp) = best_opp {
            let mid = bp.lerp(sim.players[target_opp].pos, 0.42);
            let mut best_s = None;
            let mut best_sd = search_radius;
            for slot in 1..11 {
                if !is_eligible(slot) || roles[slot] != DefRole::Zone {
                    continue;
                }
                let i = team * 11 + slot;
                if !matches!(sim.players[i].role, PlayerRole::Mid | PlayerRole::Wing) {
                    continue;
                }
                let d = sim.players[i].pos.dist_xz(mid);
                if d < best_sd {
                    best_sd = d;
                    best_s = Some(slot);
                }
            }
            if let Some(s) = best_s {
                roles[s] = DefRole::Screen(target_opp);
                screened_opp = Some(target_opp);
            }
        }
    }

    // 5) 区域+人盯人混合（Mark）：锁定己方半场最多 3 名危险无球进攻球员
    let mut marked_opps = [usize::MAX; 3];
    let mut marked_n = 0usize;
    for _ in 0..3 {
        let mut best_opp = None;
        let mut best_threat = -1e9f32;
        for os in 1..11 {
            let j = opp * 11 + os;
            if Some(j) == owner || Some(j) == screened_opp || !sim.players[j].is_available() {
                continue;
            }
            if marked_opps[..marked_n].contains(&j) {
                continue;
            }
            let op = sim.players[j].pos;
            let opp_u = op.x * atk;
            if opp_u >= 4.0 {
                continue;
            }
            // 已处于球边 6.5m 混战区（由逼抢/协防/封线处理）的对手不再额外派人贴防，
            // 否则盯人者会一起涌到球边形成一群人挤在一起。
            if op.dist_xz(bp) < 6.5 {
                continue;
            }
            let threat = -opp_u - op.z.abs() * 0.45;
            if threat > best_threat {
                best_threat = threat;
                best_opp = Some(j);
            }
        }
        let Some(target_opp) = best_opp else {
            break;
        };
        marked_opps[marked_n] = target_opp;
        marked_n += 1;

        let opp_pos = sim.players[target_opp].pos;
        let mut best_marker = None;
        let mut best_md = search_radius;
        for prefer_def in [true, false] {
            if best_marker.is_some() {
                break;
            }
            for slot in 1..11 {
                if !is_eligible(slot) || roles[slot] != DefRole::Zone {
                    continue;
                }
                let i = team * 11 + slot;
                let is_def = sim.players[i].role == PlayerRole::Def;
                if prefer_def != is_def || (!prefer_def && sim.players[i].role != PlayerRole::Mid) {
                    continue;
                }
                let anchor_d = anchors[slot].dist_xz(opp_pos);
                if anchor_d < best_md {
                    best_md = anchor_d;
                    best_marker = Some(slot);
                }
            }
        }
        if let Some(s) = best_marker {
            roles[s] = DefRole::Mark(target_opp);
        }
    }

    roles
}

fn assign_atk_roles(sim: &MatchSim, team: usize, block: &TeamBlock) -> [AtkRole; 11] {
    let mut roles = [AtkRole::Zone; 11];
    let bp = sim.ball.pos;
    let owner = sim.ball.owner;
    let atk = block.atk;
    let ball_u = bp.x * atk;
    let gx = sim.target_goal_x(team);

    let is_eligible = |slot: usize| -> bool {
        let i = team * 11 + slot;
        sim.players[i].is_available()
            && owner != Some(i)
            && !(team == 0 && !sim.cfg.ai_home && i == sim.active_home)
    };

    // 1) 边路传中禁区包抄（近点/点球点/远点）
    if ball_u > 18.0 && bp.z.abs() > 12.5 {
        let targets: [i8; 3] = [-1, 0, 1];
        for t in targets {
            let mut best_slot = None;
            let mut best_d = f32::MAX;
            for slot in 1..11 {
                if !is_eligible(slot) || !matches!(roles[slot], AtkRole::Zone) {
                    continue;
                }
                let i = team * 11 + slot;
                if !matches!(
                    sim.players[i].role,
                    PlayerRole::Fwd | PlayerRole::Wing | PlayerRole::Mid
                ) {
                    continue;
                }
                let d = (gx - sim.players[i].pos.x).abs() + sim.players[i].pos.z.abs() * 0.4;
                if d < best_d {
                    best_d = d;
                    best_slot = Some(slot);
                }
            }
            if let Some(s) = best_slot {
                roles[s] = AtkRole::BoxCrash(t);
            }
        }
    }

    // 2) 反越位斜插通道（贴着对方越位线保持不越位并插入肋部空当）
    if ball_u > -8.0 {
        for _ in 0..2 {
            let mut best_slot = None;
            let mut best_u = -1e9f32;
            for slot in 1..11 {
                if !is_eligible(slot) || !matches!(roles[slot], AtkRole::Zone) {
                    continue;
                }
                let i = team * 11 + slot;
                if !matches!(sim.players[i].role, PlayerRole::Fwd | PlayerRole::Wing) {
                    continue;
                }
                let u = sim.players[i].pos.x * atk;
                if u >= ball_u - 4.0 && u > best_u {
                    best_u = u;
                    best_slot = Some(slot);
                }
            }
            if let Some(s) = best_slot {
                let i = team * 11 + s;
                let lane_z = (sim.players[i].home_anchor.1 * atk * 22.0).clamp(-16.0, 16.0);
                roles[s] = AtkRole::ChannelRun(lane_z);
            }
        }
    }

    // 3) 接应三角（持球人左右两侧各一名中场/边卫拉出清晰传球角度）
    for side in [-1i8, 1i8] {
        let mut best_slot = None;
        let mut best_d = 28.0f32;
        for slot in 1..11 {
            if !is_eligible(slot) || !matches!(roles[slot], AtkRole::Zone) {
                continue;
            }
            let i = team * 11 + slot;
            if !matches!(sim.players[i].role, PlayerRole::Mid | PlayerRole::Def | PlayerRole::Wing) {
                continue;
            }
            let dz = sim.players[i].pos.z - bp.z;
            if side < 0 && dz > 4.0 {
                continue;
            }
            if side > 0 && dz < -4.0 {
                continue;
            }
            let d = sim.players[i].pos.dist_xz(bp);
            if d < best_d {
                best_d = d;
                best_slot = Some(slot);
            }
        }
        if let Some(s) = best_slot {
            roles[s] = AtkRole::Support(side);
        }
    }

    roles
}

/// 门将抱球期间对方球员的强制退区 / 让位目标（`None` = 该球员无需强制退让）。
///
/// 规则：门将控住球后，对方必须**快速离开罚球区**，且**不得站在门将正前方**阻挡发球：
/// - 处于禁区（外扩 `MARGIN` 缓冲带）内的对手：奔向最近的出口（禁区前沿或两侧）；
/// - 已在禁区外但挡在门将前方（身前 9.5m、横向 ±3.4m 走廊）或贴身 2.4m 内的对手：侧向让开 ≥4.2m；
/// - 退区目标若仍落在门将正前方走廊内（从禁区前沿出去时常见），改为侧向让开，
///   确保门将走到大禁区线附近发球时面前是空的。
pub fn gk_retreat_target(sim: &MatchSim, i: usize, gk_idx: usize) -> Option<Vec3> {
    let gk_team = sim.players[gk_idx].team;
    let p = &sim.players[i];
    if p.team == gk_team || p.role == PlayerRole::Gk {
        return None;
    }
    let gk = sim.players[gk_idx].pos;
    let pos = p.pos;
    let gx = sim.own_goal_x(gk_team);
    let inw = sim.attack_dir(gk_team); // 从门将防守球门指向场内
    const MARGIN: f32 = 2.2;
    const FRONT_CLEAR: f32 = 3.8; // 让位后与门将中线的横向净距
    let edge_x = gx + inw * (PENALTY_BOX_X + MARGIN);
    let edge_z = PENALTY_BOX_HALF_Z + MARGIN;
    let inside_x = (edge_x - pos.x) * inw > 0.0;
    let inside_zone = inside_x && pos.z.abs() < edge_z;

    let ahead = (pos.x - gk.x) * inw;
    let lateral = (pos.z - gk.z).abs();
    let blocking = (ahead > -0.4 && ahead < 9.5 && lateral < 3.4) || pos.dist_xz(gk) < 2.4;
    if !inside_zone && !blocking {
        return None;
    }

    let z_side = if (pos.z - gk.z).abs() > 0.2 {
        (pos.z - gk.z).signum()
    } else if pos.z.abs() > 0.5 {
        pos.z.signum()
    } else if i % 2 == 0 {
        1.0
    } else {
        -1.0
    };

    let mut target = if inside_zone {
        // 最近出口：禁区前沿（向场内方向）或两侧边线外；都带 MARGIN 缓冲
        let d_front = ((edge_x - pos.x) * inw).max(0.0);
        let d_pos = (edge_z - pos.z).max(0.0);
        let d_neg = (pos.z + edge_z).max(0.0);
        if d_front <= d_pos && d_front <= d_neg {
            // 当前正挡在门将面前：出区同时向侧面斜插让开，避免沿门将正前方直线退出去
            let z = if blocking {
                (gk.z + z_side * 12.0).clamp(-edge_z + 0.4, edge_z - 0.4)
            } else {
                pos.z
            };
            Vec3::new(edge_x, 0.0, z)
        } else if d_pos <= d_neg {
            Vec3::new(pos.x, 0.0, edge_z)
        } else {
            Vec3::new(pos.x, 0.0, -edge_z)
        }
    } else {
        // 已在禁区外但挡在门将面前：原地侧向让开
        let z = (gk.z + z_side * 4.2).clamp(-PITCH_HALF_Z + 1.5, PITCH_HALF_Z - 1.5);
        Vec3::new(pos.x, 0.0, z)
    };

    // 出口若仍处于门将正前方阻挡走廊，侧向让开
    let t_ahead = (target.x - gk.x) * inw;
    let t_lat = (target.z - gk.z).abs();
    if t_ahead > -0.4 && t_ahead < 9.5 && t_lat < FRONT_CLEAR {
        target.z = (gk.z + z_side * 4.2).clamp(-PITCH_HALF_Z + 1.5, PITCH_HALF_Z - 1.5);
    }
    Some(target)
}

/// 无球队员目标点的队友间距修正：把目标点从 6.5m 内的同队队友推开，
/// 避免中场对抗时多名无球队员（协防/封线/盯人/接应/包抄）目标重叠挤成一团。
/// 第一逼抢点、拦截者、接球人与追松球者不参与（其目标本身就是球/落点）。
fn spread_off_ball_target(sim: &MatchSim, i: usize, team: usize, target: Vec3) -> Vec3 {
    let mut tp = target;
    for j in (team * 11)..(team * 11 + 11) {
        if j == i || !sim.players[j].is_available() || sim.players[j].role == PlayerRole::Gk {
            continue;
        }
        if sim.ball.owner == Some(j) {
            continue;
        }
        let d = tp.dist_xz(sim.players[j].pos);
        if d < 6.5 && d > 0.01 {
            let away = tp.sub(sim.players[j].pos);
            let dir = Vec3::new(away.x / d, 0.0, away.z / d);
            tp = tp.add(dir.scale((6.5 - d) * 0.55));
        } else if d <= 0.01 {
            tp = tp.add(Vec3::new(if j % 2 == 0 { 0.8 } else { -0.8 }, 0.0, 0.4));
        }
    }
    tp.x = tp.x.clamp(-PITCH_HALF_X + 3.5, PITCH_HALF_X - 3.5);
    tp.z = tp.z.clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5);
    tp.y = 0.0;
    tp
}

/// 松球追抢者选择：每队只指派 **1 名** 最近/最快的非门将球员追球。
///
/// - 不设距离/时间上限：球落在无人区时也由最近的人上前，避免“最近的人离球较远就没人抢”；
/// - 玩家半自动追球接管范围内（光标离球 <10.5m 且不慢于对手）且光标是最近者时，
///   由玩家光标接管，AI 队友不再同抢；球较远时仍派 AI 队友追，避免没人上前。
fn select_loose_chaser(sim: &MatchSim, team: usize, bp: Vec3) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for slot in 1..11 {
        let i = team * 11 + slot;
        if !sim.players[i].is_available() {
            continue;
        }
        if team == 0 && !sim.cfg.ai_home && i == sim.active_home {
            continue;
        }
        if matches!(
            sim.players[i].action,
            PlayerAction::Sliding
                | PlayerAction::Stumbled
                | PlayerAction::GkDiveRecover
                | PlayerAction::ShotWindup
        ) {
            continue;
        }
        let spd = sim.players[i].move_speed_cap(true, false).max(1.0);
        let t = sim.players[i].pos.dist_xz(bp) / spd;
        if best.map_or(true, |(_, bt)| t < bt) {
            best = Some((i, t));
        }
    }
    if team == 0 && !sim.cfg.ai_home {
        let ah = sim.active_home;
        if ah > 0 && ah < 11 && sim.players[ah].is_available() {
            let ah_spd = sim.players[ah].move_speed_cap(true, false).max(1.0);
            let ah_d = sim.players[ah].pos.dist_xz(bp);
            let ah_t = ah_d / ah_spd;
            let mut nearest_opp_d = f32::MAX;
            for oi in 11..22 {
                if sim.players[oi].is_available() {
                    nearest_opp_d = nearest_opp_d.min(sim.players[oi].pos.dist_xz(bp));
                }
            }
            let cursor_auto_chase = ah_d < 10.5 && (ah_d <= nearest_opp_d + 1.2 || ah_d < 3.0);
            if cursor_auto_chase && best.map_or(false, |(_, bt)| ah_t <= bt + 0.10) {
                best = None;
            }
        }
    }
    best.map(|(i, _)| i)
}

pub fn update_team_ai(sim: &mut MatchSim, dt: f32) {
    let diff = sim.cfg.difficulty.skill();
    let bp = sim.ball.pos;
    let owner = sim.ball.owner;
    let gk_holding = sim.gk_holding_ball();

    sim.ai_think_timer -= dt;
    let can_decide = sim.ai_think_timer <= 0.0;
    if can_decide {
        sim.ai_think_timer = 0.38 + (1.0 - diff) * 0.22;
    }

    // 预计算两队整体战术块、阵型锚点与攻守角色分配（零堆分配）
    let mut blocks = [TeamBlock {
        atk: 1.0,
        def_line_u: -20.0,
        block_len: 31.0,
        min_ax: -0.7,
        max_ax: 0.3,
        has_team_ball: false,
        opp_offside_u: 0.0,
        width_mult: 1.0,
        flank_shift_z: 0.0,
    }; 2];
    let mut anchors = [[Vec3::ZERO; 11]; 2];
    let mut def_roles = [[DefRole::Zone; 11]; 2];
    let mut atk_roles = [[AtkRole::Zone; 11]; 2];
    // 无主松球（非传球飞行中）：每队派距球最近且来得及赶到的球员半自动上前拿球
    let mut loose_chaser: [Option<usize>; 2] = [None, None];
    // 射门飞行中不算“松球”（门将读球/扑救优先，不让外场球员集体追球）；
    // 其余无主且非传球飞行中的球都视为松球，由每队唯一追球者上前处理。
    let loose_ball = owner.is_none() && sim.ball.pass_team.is_none() && !sim.ball.was_shot;

    for team in 0..2 {
        let has_team_ball =
            owner.map(|o| o / 11 == team).unwrap_or(sim.ball.last_touch_team == team);
        let blk = build_team_block(sim, team, has_team_ball);
        for slot in 1..11 {
            let p = &sim.players[team * 11 + slot];
            anchors[team][slot] = blk.zonal_anchor(p.home_anchor, p.role, bp);
        }
        if has_team_ball {
            atk_roles[team] = assign_atk_roles(sim, team, &blk);
        } else if gk_holding.is_none() {
            // 门将抱球期间：对方不做逼抢/封线/盯人分工，只保持阵型锚点，
            // 滞留在禁区或挡在门将面前者由下方强制退区分支接管。
            def_roles[team] = assign_def_roles(sim, team, &blk, &anchors[team], loose_ball);
        }
        blocks[team] = blk;

        if loose_ball {
            loose_chaser[team] = select_loose_chaser(sim, team, bp);
        }
    }

    // 1) 持球 AI 效用决策与多方向避障盘带
    if let Some(oi) = owner {
        let team = oi / 11;
        let is_ai = team == 1 || sim.cfg.ai_home;
        if is_ai && !sim.is_external_outfield(oi) && sim.players[oi].role != PlayerRole::Gk {
            ai_ball_carrier(sim, oi, dt, diff, can_decide);
        }
    }

    // 2) 全场无球 AI 球员移动、逼抢、盯人、抢断与门将逻辑
    for i in 0..22 {
        let p_role = sim.players[i].role;
        if !sim.players[i].is_available() {
            continue;
        }
        let team = i / 11;
        let slot = i % 11;
        let forced_retreat = gk_holding.and_then(|g| gk_retreat_target(sim, i, g));
        if team == 0 && !sim.cfg.ai_home && i == sim.active_home && forced_retreat.is_none() {
            continue;
        }
        if owner == Some(i) {
            continue;
        }

        if p_role == PlayerRole::Gk {
            if matches!(
                sim.players[i].action,
                PlayerAction::ShotWindup
                    | PlayerAction::Sliding
                    | PlayerAction::Stumbled
                    | PlayerAction::GkDiving
                    | PlayerAction::GkDiveRecover
                    | PlayerAction::GkThrowing
                    | PlayerAction::Kicking
            ) {
                continue;
            }
            update_goalkeeper(sim, i, dt, diff);
            continue;
        }

        // 门将抱球规则优先于一切动作状态：对方球员（含玩家当前操控的光标球员）
        // 必须立刻退出禁区、让开门将正面，不允许任何“上前”动作——
        // 包括射门随摆（Kicking 仍带前冲惯性）、铲球滑行、踉跄、蓄力引腿等；
        // 直接取消这些状态并剥离朝门将 / 朝球门深处的速度分量，再全速撤向出口。
        if let Some(rt) = forced_retreat {
            let g = gk_holding.expect("forced_retreat 仅来自门将抱球状态");
            let gk_pos = sim.players[g].pos;
            let inw = sim.attack_dir(sim.players[g].team);
            let p = &mut sim.players[i];
            if p.action != PlayerAction::Normal {
                p.action = PlayerAction::Normal;
                p.action_timer = 0.0;
                p.shot_windup_frac = 0.0;
                p.trap_high = false;
            }
            // 剥离朝门将方向的速度：否则射门/逼抢后惯性会让人继续往门将身上滑
            let to_gk = gk_pos.sub(p.pos);
            let d_gk = to_gk.xz_len();
            if d_gk > 1e-4 {
                let dir = Vec3::new(to_gk.x / d_gk, 0.0, to_gk.z / d_gk);
                let v_toward = p.vel.x * dir.x + p.vel.z * dir.z;
                if v_toward > 0.0 {
                    p.vel.x -= dir.x * v_toward;
                    p.vel.z -= dir.z * v_toward;
                }
            }
            // 剥离朝球门线（更深进入禁区）的速度分量（inw 由球门指向场内，v_in<0 即朝球门）
            let v_in = p.vel.x * inw;
            if v_in < 0.0 {
                p.vel.x -= inw * v_in;
            }
            let p_pos = p.pos;
            let delta = rt.sub(p_pos);
            if delta.xz_len() > 0.12 {
                let spd = p.move_speed_cap(true, false);
                p.steer_with_inertia(delta, spd, dt, None);
            } else {
                let look = sim.ball.pos.sub(p_pos);
                let look_ang = if look.xz_len() > 0.25 {
                    Some(look.z.atan2(look.x))
                } else {
                    None
                };
                p.steer_with_inertia(Vec3::ZERO, 0.0, dt, look_ang);
            }
            continue;
        }

        // 外场由外部控制器接管时，仍保留上方门将逻辑与门将抱球强制退区规则
        if sim.is_external_outfield(i) {
            continue;
        }

        if matches!(
            sim.players[i].action,
            PlayerAction::ShotWindup
                | PlayerAction::Sliding
                | PlayerAction::Stumbled
                | PlayerAction::GkDiving
                | PlayerAction::GkDiveRecover
                | PlayerAction::GkThrowing
                | PlayerAction::Kicking
        ) {
            continue;
        }

        let blk = &blocks[team];
        let atk = blk.atk;
        let own_gx = sim.own_goal_x(team);
        let gx = sim.target_goal_x(team);
        let p_pos = sim.players[i].pos;
        let ball_u = bp.x * atk;
        let has_team_ball = blk.has_team_ball;
        let is_receiver =
            owner.is_none() && sim.pass_receiver == Some(i) && sim.ball.pass_team == Some(team);
        let is_loose_chaser = loose_chaser[team] == Some(i);
        let def_role = def_roles[team][slot];
        let atk_role = atk_roles[team][slot];

        let active_cmd = sim.cmd_state.micro[i];
        let has_move_cmd = matches!(
            active_cmd.kind,
            MicroCommandKind::RunInBehind
                | MicroCommandKind::DropSupport
                | MicroCommandKind::PressTarget
        );
        let target = if is_receiver {
            let spr_spd = sim.players[i].move_speed_cap(true, false);
            // 直塞/提前量传球：优先向预期落点前插迎球（跑到空当接球），
            // 而不是按“最早能碰到的点”回身/原地等球（那会让直塞总像传到脚下）。
            let (intercept, _t) = if let Some(lead) = sim.pass_lead_pos {
                sim.predict_ball_intercept_lead(p_pos, spr_spd, lead)
            } else {
                sim.predict_ball_intercept(p_pos, spr_spd)
            };
            intercept
        } else if is_loose_chaser {
            // 松球半自动追抢：直接奔向预测接球点（静止球即球位），无论当前处于进攻还是防守阵型
            let spr_spd = sim.players[i].move_speed_cap(true, false);
            let (intercept, _t) = sim.predict_ball_intercept(p_pos, spr_spd);
            intercept
        } else if has_move_cmd {
            active_cmd.target_world
        } else if sim.players[i].one_two_sprint > 0.0 {
            Vec3::new(
                (p_pos.x + atk * 14.0).clamp(-PITCH_HALF_X + 6.0, PITCH_HALF_X - 6.0),
                0.0,
                p_pos.z,
            )
        } else if !has_team_ball {
            match def_role {
                DefRole::Intercept => {
                    let spr_spd = sim.players[i].move_speed_cap(true, false);
                    let (ip, _t) = sim.predict_ball_intercept(p_pos, spr_spd);
                    ip
                }
                DefRole::Press => {
                    let to_own_goal = Vec3::new(own_gx - bp.x, 0.0, -bp.z * 0.25)
                        .normalize_or(Vec3::new(-atk, 0.0, 0.0));
                    let opp_vel = owner.map(|o| sim.players[o].vel).unwrap_or(sim.ball.vel);
                    let d = p_pos.dist_xz(bp);
                    if owner.is_some() && d > 1.5 {
                        bp.add(opp_vel.scale(0.16)).add(to_own_goal.scale(0.45))
                    } else if owner.is_some() {
                        bp.add(opp_vel.scale(0.06)).add(to_own_goal.scale(0.14))
                    } else {
                        bp.add(sim.ball.vel.scale(0.14))
                    }
                }
                DefRole::Cover => {
                    let to_own_goal = Vec3::new(own_gx - bp.x, 0.0, bp.z * 0.25 - bp.z)
                        .normalize_or(Vec3::new(-atk, 0.0, 0.0));
                    // 协防保护退到球后 7.5m（旧 4.0m 与逼抢者/持球人挤在同一团）
                    let mut tp = bp.add(to_own_goal.scale(7.5));
                    let min_u = -44.5;
                    if tp.x * atk < min_u {
                        tp.x = min_u * atk;
                    }
                    tp.z = tp.z.clamp(-PITCH_HALF_Z + 3.0, PITCH_HALF_Z - 3.0);
                    tp
                }
                DefRole::Screen(target_opp) => {
                    let op = sim.players[target_opp].pos;
                    // 封线者站在球与危险接球人之间，但至少离球 6.5m，不加入球边扎堆
                    let to_op = op.sub(bp);
                    let db = to_op.xz_len();
                    let frac = if db > 1.0 { (6.5 / db).clamp(0.40, 0.72) } else { 0.40 };
                    let mut tp = bp.add(to_op.scale(frac));
                    tp.x = (tp.x - atk * 1.0).clamp(-PITCH_HALF_X + 6.0, PITCH_HALF_X - 6.0);
                    tp.z = tp.z.clamp(-PITCH_HALF_Z + 3.0, PITCH_HALF_Z - 3.0);
                    tp
                }
                DefRole::Mark(target_opp) => {
                    let opp_p = sim.players[target_opp].pos;
                    let opp_v = sim.players[target_opp].vel;
                    let opp_pred = opp_p.add(Vec3::new(opp_v.x * 0.14, 0.0, opp_v.z * 0.14));
                    let opp_u = opp_pred.x * atk;
                    let tightness = if opp_u < -26.0 { 1.45 } else { 2.35 };
                    let to_goal = Vec3::new(own_gx - opp_pred.x, 0.0, -opp_pred.z)
                        .normalize_or(Vec3::new(-atk, 0.0, 0.0));
                    let to_ball = bp.sub(opp_pred).normalize_or_zero();
                    let mut tp = opp_pred.add(to_goal.scale(tightness)).add(to_ball.scale(0.20));
                    if tp.x * atk < -46.0 {
                        tp.x = -46.0 * atk;
                    }
                    tp.x = tp.x.clamp(-PITCH_HALF_X + 4.5, PITCH_HALF_X - 4.5);
                    tp.z = tp.z.clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5);
                    tp
                }
                DefRole::Zone => anchors[team][slot],
            }
        } else {
            match atk_role {
                AtkRole::BoxCrash(post_mode) => {
                    let z = match post_mode {
                        -1 => bp.z.signum() * 3.2,
                        1 => -bp.z.signum() * 5.2,
                        _ => 0.0,
                    };
                    let x_off = match post_mode {
                        -1 => 7.0,
                        1 => 8.0,
                        _ => 11.5,
                    };
                    Vec3::new(gx - atk * x_off, 0.0, z)
                }
                AtkRole::ChannelRun(lane_z) => {
                    let max_u = (blk.opp_offside_u - 1.1).clamp(4.0, 45.5);
                    let target_u = (ball_u + 11.0).min(max_u);
                    Vec3::new(target_u * atk, 0.0, lane_z)
                }
                AtkRole::Support(side) => {
                    let side_f = side as f32;
                    let is_ball_side = side_f * bp.z >= 0.0 || (bp.z.abs() < 4.0 && side < 0);
                    let fwd_off = if is_ball_side {
                        if ball_u < 34.0 { 8.5 } else { 2.5 }
                    } else if ball_u < 24.0 {
                        5.5
                    } else {
                        -1.0
                    };
                    let mut u = ball_u + fwd_off;
                    if u > 0.0 {
                        u = u.min((blk.opp_offside_u - 1.0).max(0.0));
                    }
                    let tx = (u * atk).clamp(-PITCH_HALF_X + 7.0, PITCH_HALF_X - 7.0);
                    let mut tp = Vec3::new(
                        tx,
                        0.0,
                        (bp.z + side_f * 13.0).clamp(-20.0, 20.0),
                    );
                    // 若传球线上有防守球员阻挡，向边侧平移让出清晰传球通道
                    let opp = 1 - team;
                    for os in 1..11 {
                        let oi = opp * 11 + os;
                        if sim.players[oi].is_available()
                            && point_to_segment_dist_xz(sim.players[oi].pos, bp, tp) < 2.2
                        {
                            tp.z = (tp.z + side_f * 3.0)
                                .clamp(-PITCH_HALF_Z + 3.0, PITCH_HALF_Z - 3.0);
                            break;
                        }
                    }
                    tp
                }
                AtkRole::Zone => anchors[team][slot],
            }
        };

        // 错峰个人视觉反应延迟：接球人/主逼抢者反应快，远端无球球员存在真实反应滞后
        let react_int = if is_receiver || is_loose_chaser {
            0.06
        } else if matches!(def_role, DefRole::Press | DefRole::Cover | DefRole::Intercept) {
            0.10 + (1.0 - diff) * 0.08
        } else {
            0.20 + (1.0 - diff) * 0.14
        };
        if sim.players[i].ai_react_timer <= 0.0
            || sim.players[i].ai_cached_target.xz_len() < 0.001
            || has_move_cmd
            || (is_receiver && sim.players[i].ai_cached_target.dist_xz(target) > 6.0)
        {
            sim.players[i].ai_cached_target = target;
            sim.players[i].ai_react_timer = react_int;
        }
        let mut eff_target = sim.players[i].ai_cached_target;
        // 队友间距修正（接球/追松球/逼抢/拦截/一脚出球跑位/玩家微操指令保持原目标）
        let is_primary_ball_role = matches!(def_role, DefRole::Press | DefRole::Intercept);
        if !is_receiver
            && !is_loose_chaser
            && !has_move_cmd
            && sim.players[i].one_two_sprint <= 0.0
            && !is_primary_ball_role
        {
            eff_target = spread_off_ball_target(sim, i, team, eff_target);
        }

        let delta = eff_target.sub(p_pos);
        let dist = delta.xz_len();
        let aggressive = is_receiver
            || is_loose_chaser
            || has_move_cmd
            || matches!(def_role, DefRole::Press | DefRole::Intercept)
            || sim.players[i].one_two_sprint > 0.0
            || matches!(atk_role, AtkRole::ChannelRun(_) | AtkRole::BoxCrash(_));
        let sprint = (is_receiver && dist > 1.8)
            || (active_cmd.kind == MicroCommandKind::RunInBehind && dist > 1.5)
            || (active_cmd.kind == MicroCommandKind::PressTarget && dist > 1.5)
            || (active_cmd.kind == MicroCommandKind::DropSupport && dist > 6.5)
            || (aggressive && dist > 3.6)
            || (matches!(def_role, DefRole::Mark(_) | DefRole::Cover) && dist > 5.5);
        let speed_cap = if is_receiver {
            sim.players[i].move_speed_cap(sprint, false)
        } else {
            sim.players[i].move_speed_cap(sprint, false) * (0.80 + 0.16 * diff)
        };

        let look = bp.sub(p_pos);
        let look_ang = if look.xz_len() > 0.3 {
            Some(look.z.atan2(look.x))
        } else {
            None
        };
        if aggressive {
            if dist > 0.28 {
                sim.players[i].steer_with_inertia(delta, speed_cap, dt, None);
            } else {
                sim.players[i].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_ang);
            }
        } else if dist > 0.45 {
            let ramp = (dist / 1.5).clamp(0.28, 1.0);
            let look_ov = if dist < 2.8 { look_ang } else { None };
            sim.players[i].steer_with_inertia(delta, speed_cap * ramp, dt, look_ov);
        } else {
            sim.players[i].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_ang);
        }

        // 防守主动抢断与战术铲球（禁区内严禁 AI 盲目铲球送点）
        if active_cmd.kind == MicroCommandKind::PressTarget
            && !has_team_ball
            && sim.players[i].kick_cd <= 0.0
        {
            if let Some(oi) = owner {
                if oi / 11 != team && p_pos.dist_xz(sim.players[oi].pos) < 1.65 {
                    sim.attempt_standing_tackle(i);
                }
            }
        } else if def_role == DefRole::Press && !has_team_ball && sim.players[i].kick_cd <= 0.0 {
            if let Some(oi) = owner {
                let carrier_pos = sim.players[oi].pos;
                let d_carrier = p_pos.dist_xz(carrier_pos);
                let d_ball = p_pos.dist_xz(bp);
                let goal_side = p_pos.x * atk <= carrier_pos.x * atk + 0.6;
                if d_ball < 0.92 && d_carrier < 1.25 {
                    let bonus = if goal_side || sim.players[i].defense > 0.78 {
                        1.25
                    } else {
                        1.0
                    };
                    let prob = ((4.2 + 5.8 * diff) * dt * bonus).clamp(0.05, 0.45);
                    if sim.rng.f32() < prob {
                        sim.attempt_standing_tackle(i);
                    }
                } else if diff >= 0.72
                    && (1.15..=2.05).contains(&d_ball)
                    && carrier_pos.x * atk < 2.0
                    && sim.players[oi].vel.xz_len() > 4.2
                    && goal_side
                    && ((p_pos.x - own_gx).abs() > PENALTY_BOX_X + 1.5
                        || p_pos.z.abs() > PENALTY_BOX_HALF_Z + 1.0)
                {
                    if sim.rng.f32() < 0.55 * diff * dt {
                        let slide_dir = bp.sub(p_pos).normalize_or_zero();
                        sim.attempt_slide_tackle(i, slide_dir);
                    }
                }
            }
        }
    }
}

/// 评估持球者所有队友的传球/直塞效用，返回 (最佳队友下标, 效用分, 是否倾向直塞)。
pub fn evaluate_best_pass_target(sim: &MatchSim, oi: usize) -> Option<(usize, f32, bool)> {
    let team = oi / 11;
    let opp = 1 - team;
    let atk = sim.attack_dir(team);
    let pos = sim.players[oi].pos;
    let carrier_u = pos.x * atk;
    let opp_offside_u = compute_offside_line_u(sim, team);

    let mut best: Option<(usize, f32, bool)> = None;
    let mut best_score = -1e9f32;

    for slot in 1..11 {
        let m = team * 11 + slot;
        if m == oi || !sim.players[m].is_available() {
            continue;
        }
        let mp = sim.players[m].pos;
        let dist = pos.dist_xz(mp);
        if !(5.5..=42.0).contains(&dist) {
            continue;
        }

        // 传球走廊净空 + 接球人周围空当
        let mut lane_clear = f32::MAX;
        let mut recv_space = f32::MAX;
        for os in 1..11 {
            let j = opp * 11 + os;
            if !sim.players[j].is_available() {
                continue;
            }
            let op = sim.players[j].pos;
            let ld = point_to_segment_dist_xz(op, pos, mp);
            if ld < lane_clear {
                lane_clear = ld;
            }
            let rd = op.dist_xz(mp);
            if rd < recv_space {
                recv_space = rd;
            }
        }

        let m_u = mp.x * atk;
        let delta_u = m_u - carrier_u;
        // 底线/肋部倒三角回敲禁区属于极具威胁的进攻配合，而非保守回传
        let is_box_cutback =
            carrier_u > 35.0 && m_u > 27.0 && mp.z.abs() < 13.5 && delta_u > -10.0;
        let prog = if is_box_cutback {
            0.90
        } else if delta_u >= 0.0 {
            (delta_u / 20.0).min(1.0) * 0.95
        } else {
            (delta_u / 14.0).max(-1.65)
        };
        let mut back_pen = 0.0f32;
        if !is_box_cutback && carrier_u > 14.0 && delta_u < -4.0 {
            back_pen -= 0.85;
            if m_u < 6.0 {
                back_pen -= 0.55;
            }
        }
        // 前场（进攻三区）只认倒三角回敲，任何向后/回传都重罚，避免“能射不射往回传”
        if !is_box_cutback && carrier_u > 18.0 && delta_u < -0.5 {
            back_pen -= 0.50 + (delta_u / 12.0).min(0.55).abs();
        }
        if !is_box_cutback
            && carrier_u > 12.0
            && sim.players[m].role == PlayerRole::Def
            && delta_u < -3.0
        {
            back_pen -= 0.65;
        }
        let xt_bonus = if m_u > 30.0 && mp.z.abs() < 16.0 {
            0.68
        } else if m_u > 16.0 && mp.z.abs() < 18.0 {
            0.34
        } else {
            0.0
        };
        let switch_bonus = if carrier_u > 5.0
            && delta_u >= -2.0
            && (mp.z - pos.z).abs() > 12.0
            && recv_space > 4.0
        {
            0.42
        } else {
            0.0
        };
        let lane_pen = if lane_clear < 1.25 { -1.55 } else { 0.0 };
        let offside = m_u > opp_offside_u - 0.4 && m_u > 0.0;
        let offside_pen = if offside { -2.0 } else { 0.0 };
        // 远距离向前长传（空当转移/过顶找前锋）：给明显加成，让长传真正进入 AI 选项
        let long_bonus = if dist >= 23.0
            && delta_u >= 4.0
            && !offside
            && recv_space > 3.6
            && lane_clear >= 1.45
        {
            0.34
        } else {
            0.0
        };

        // 前方空当适合直塞
        let mut prefer_through = false;
        let mut through_bonus = 0.0f32;
        // 直塞提前空间：允许塞向禁区/防线身后，并检查提前 11m 落点附近 3.8m 内无人
        // （侵略性：放宽到更深的空当、更远的提前量，直塞打身后而不是送脚下）
        if m_u > carrier_u + 3.0 && !offside && m_u + 11.0 < PITCH_HALF_X - 1.5 {
            let lead_pt = Vec3::new(mp.x + atk * 11.0, 0.0, mp.z);
            let mut space_open = true;
            for os in 1..11 {
                let j = opp * 11 + os;
                if sim.players[j].is_available() && sim.players[j].pos.dist_xz(lead_pt) < 3.8 {
                    space_open = false;
                    break;
                }
            }
            if space_open {
                prefer_through = true;
                through_bonus = 0.70 + (delta_u / 40.0).clamp(0.0, 0.20);
            }
        }

        let fwd_link_bonus = if delta_u >= 1.5 && lane_clear >= 1.5 && !offside {
            0.28
        } else {
            0.0
        };
        let score = prog
            + recv_space.min(6.0) * 0.085
            + lane_clear.min(3.2) * 0.14
            + xt_bonus
            + switch_bonus
            + long_bonus
            + through_bonus
            + fwd_link_bonus
            + lane_pen
            + offside_pen
            + back_pen;
        if score > best_score {
            best_score = score;
            best = Some((m, score, prefer_through));
        }
    }

    best
}

fn ai_ball_carrier(sim: &mut MatchSim, oi: usize, dt: f32, diff: f32, can_decide: bool) {
    // 若已进入射门蓄力引腿阶段，交由 step_pending_shot 推进击球
    if sim.players[oi].action == PlayerAction::ShotWindup {
        return;
    }
    let team = oi / 11;
    let opp = 1 - team;
    let atk = sim.attack_dir(team);
    let gx = sim.target_goal_x(team);
    let pos = sim.players[oi].pos;
    // 停球缓冲阶段先稳住重心并顺势带出一小步，禁止零延迟秒传秒射
    if sim.players[oi].action == PlayerAction::Trapping {
        let carry = Vec3::new(gx - pos.x, 0.0, -pos.z * 0.3).normalize_or(Vec3::new(atk, 0.0, 0.0));
        let spd = sim.players[oi].move_speed_cap(false, true) * 0.55;
        sim.players[oi].steer_with_inertia(carry, spd, dt, None);
        return;
    }
    let hold_t = sim.players[oi].possession_time;
    let carrier_u = pos.x * atk;
    let dist_to_goal = ((gx - pos.x).powi(2) + pos.z.powi(2)).sqrt();

    // 0) M4.2: 玩家 CallForPass 指令（防盲从：距球门 ≤ 14 m 时仍保留直接射门权）
    if sim.cmd_state.micro[oi].kind == MicroCommandKind::CallForPass
        && sim.players[oi].kick_cd <= 0.0
        && dist_to_goal > 14.0
    {
        let tgt_pos = sim.cmd_state.micro[oi]
            .target_player
            .filter(|&tp| tp < 22 && sim.players[tp].is_available())
            .map(|tp| sim.players[tp].pos)
            .unwrap_or(sim.cmd_state.micro[oi].target_world);
        let delta = tgt_pos.sub(pos);
        let dist = delta.xz_len();
        if dist > 1.5 {
            let aim = Vec2::new(delta.x / dist, delta.z / dist);
            let pwr = (dist / 30.0).clamp(0.32, 0.85);
            if dist > 22.0 {
                sim.perform_long_pass(oi, aim, pwr, true);
            } else {
                sim.perform_pass(oi, aim, pwr, false, false);
            }
            sim.cmd_state.micro[oi] = PlayerCommand::none();
            return;
        }
    }

    let mut nearest_opp = f32::MAX;
    for s in 0..11 {
        let j = opp * 11 + s;
        if !sim.players[j].is_available() {
            continue;
        }
        let d = sim.players[j].pos.dist_xz(pos);
        if d < nearest_opp {
            nearest_opp = d;
        }
    }

    let best_pass = evaluate_best_pass_target(sim, oi);
    let best_pass_score = best_pass.map(|(_, sc, _)| sc).unwrap_or(-10.0);

    // 1) 己方禁区深处遇紧逼且无安全传球点：立即大脚解围
    if carrier_u < -33.0
        && nearest_opp < 2.8
        && best_pass_score < 0.35
        && sim.players[oi].kick_cd <= 0.0
    {
        let side = if pos.z.abs() > 1.0 {
            pos.z.signum()
        } else {
            1.0
        };
        sim.perform_long_pass(oi, Vec2::new(atk, side * 0.45), 0.78, true);
        return;
    }

    let sudden_pressure =
        hold_t >= 0.38 && nearest_opp < 2.1 && sim.players[oi].kick_cd <= 0.0 && sim.rng.f32() < 0.08;

    // 2) 射门效用评估：每帧都检查（不等 can_decide 计时器，避免稍纵即逝的起脚窗口
    //    被 0.4s 的思考间隔或回传决策错过；仍需先停球站稳 >= 0.30s）
    if hold_t >= 0.30 && dist_to_goal < 31.0 && pos.z.abs() < 20.0 {
        let gk_pos = sim.players[opp * 11].pos;
        let corner_sign = if gk_pos.z.abs() > 0.35 {
            -gk_pos.z.signum()
        } else if sim.rng.f32() < 0.5 {
            1.0
        } else {
            -1.0
        };
        let gz = corner_sign * sim.rng.range(0.46, 0.72);
        let corner_pos = Vec3::new(gx, 0.0, gz * GOAL_HALF_Z);
        let mut shot_lane_clear = f32::MAX;
        for os in 1..11 {
            let j = opp * 11 + os;
            if !sim.players[j].is_available() {
                continue;
            }
            let op = sim.players[j].pos;
            if op.dist_xz(pos) < dist_to_goal {
                let ld = point_to_segment_dist_xz(op, pos, corner_pos);
                if ld < shot_lane_clear {
                    shot_lane_clear = ld;
                }
            }
        }
        let shoot_acc = sim.players[oi].shoot_acc;
        // 射门效用：距离越近/射术越好/线路越干净越高；禁区内正面机会给额外小加成，
        // 线路被挡时惩罚大幅减轻（禁区附近仍应果断起脚，可折射/补射，而不是回传）。
        let lane_score = if shot_lane_clear > 1.65 {
            0.32
        } else if shot_lane_clear > 1.05 {
            -0.12
        } else {
            -0.46
        };
        let central = pos.z.abs() < 13.0;
        let close_range = dist_to_goal < 15.5;
        let u_shoot = (1.18 - dist_to_goal / 30.0) * 1.15
            + 0.30 * shoot_acc
            + lane_score
            + if close_range && central { 0.16 } else { 0.0 }
            - (pos.z.abs() / 24.0) * 0.50;
        let threshold = if close_range && central {
            0.42
        } else if dist_to_goal < 20.0 && central {
            0.52
        } else {
            0.64
        };
        if u_shoot > threshold {
            let power = (0.46 + dist_to_goal * 0.014).clamp(0.46, 0.80);
            let chip = (gk_pos.x - gx).abs() > 4.5 && dist_to_goal < 14.5;
            let finesse = pos.z.abs() > 4.5 && dist_to_goal > 11.0;
            sim.begin_shot_windup(oi, Vec2::new(atk, gz), power, chip, finesse, false);
            return;
        }
    }

    if can_decide || sudden_pressure {
        // 3) 边路深入进攻三区且禁区内有队友包抄 -> 果断传中（除非禁区内已有绝佳倒三角/直传点）
        if hold_t >= 0.45 && pos.z.abs() > 13.5 && (gx - pos.x).abs() < 24.0 {
            let mut box_mates = 0usize;
            for s in 1..11 {
                let m = team * 11 + s;
                if m == oi || !sim.players[m].is_available() {
                    continue;
                }
                let mp = sim.players[m].pos;
                if (gx - mp.x).abs() < 18.0 && mp.z.abs() < 13.0 {
                    box_mates += 1;
                }
            }
            let best_pass_is_box_attack = best_pass
                .map(|(mi, _, _)| {
                    let mp = sim.players[mi].pos;
                    let mu = mp.x * atk;
                    mu > 30.0 && mp.z.abs() < 13.5 && mu >= carrier_u - 8.0
                })
                .unwrap_or(false);
            if box_mates > 0 && !(best_pass_is_box_attack && best_pass_score > 1.25) {
                sim.perform_long_pass(oi, Vec2::new(atk * 0.35, -pos.z.signum()), 0.62, true);
                return;
            }
        }

        // 4) 选择最佳效用队友进行短传 / 直塞 / 长传转移（前场严禁无压迫回传，后场/开球允许安全出球）
        let min_pass_hold = if nearest_opp < 4.0 {
            0.42
        } else {
            0.58 + (1.0 - diff) * 0.18
        };
        if let Some((mi, sc, prefer_through)) = best_pass {
            let m_pos = sim.players[mi].pos;
            let m_u = m_pos.x * atk;
            let delta_u = m_u - carrier_u;
            let is_cutback = carrier_u > 35.0 && m_u > 27.0 && m_pos.z.abs() < 13.5;
            let is_backpass = !is_cutback && delta_u < -4.0;
            let in_final_third = carrier_u > 18.0;
            // 前场除倒三角外，禁止向后回传（哪怕只回 1.5~4m 的“安全回敲”）；
            // 只有极贴身压迫（<1.6m）时才允许回撤一小步解围，其余应射门/向前推进
            let near_backpass = !is_cutback && in_final_third && delta_u < -1.5;
            let block_backpass = (is_backpass
                && carrier_u > 10.0
                && ((carrier_u > 16.0 && nearest_opp > 2.3)
                    || nearest_opp > 3.2
                    || carrier_u > 22.0))
                || (near_backpass && nearest_opp > 1.6);
            let should_pass = if block_backpass {
                false
            } else if is_backpass {
                if carrier_u <= 10.0 {
                    hold_t >= min_pass_hold && sc > 0.10
                } else {
                    hold_t >= min_pass_hold && nearest_opp < 2.8 && sc > 0.45
                }
            } else {
                (hold_t >= min_pass_hold
                    && ((nearest_opp < 6.5 && delta_u >= 1.0 && sc > 0.40)
                        || (nearest_opp < 5.0 && sc > 0.18)
                        || sc > 0.55
                        || (prefer_through && sc > 0.42)))
                    || (sudden_pressure && sc > -0.1)
            };
            if should_pass {
                let mp = m_pos;
                let to_m = mp.sub(pos);
                let dist = to_m.xz_len();
                let dir2 = Vec2::new(to_m.x, to_m.z).normalize_or_zero();
                let pwr = ((dist - 6.0) / 36.0).clamp(0.24, 0.80);
                if dist > 23.0 && (!prefer_through || dist > 32.0) {
                    // perform_long_pass 的落点由 desired_long = 18 + 36·power 决定：
                    // 旧代码复用短传力量公式（(dist-6)/36）会让长传超远失控；这里按目标距离反推
                    let long_pwr = ((dist - 18.0) / 36.0).clamp(0.12, 0.95);
                    sim.perform_long_pass(oi, dir2, long_pwr, true);
                } else {
                    sim.perform_pass(oi, dir2, pwr, prefer_through, false);
                }
                return;
            }
        }
    }

    // 5) 多方向 Context-Steering 避障盘带：主动绕开前方防守者冲向空当与球门
    let to_goal = Vec2::new(gx - pos.x, -pos.z * 0.45).normalize_or_zero();
    let base_ang = to_goal.y.atan2(to_goal.x);
    let cand_degs: [f32; 9] = [-90.0, -65.0, -42.0, -20.0, 0.0, 20.0, 42.0, 65.0, 90.0];

    let mut best_dir = Vec3::new(to_goal.x, 0.0, to_goal.y);
    let mut best_sc = -1e9f32;
    for deg in cand_degs {
        let ang = base_ang + deg.to_radians();
        let dx = ang.cos();
        let dz = ang.sin();
        let prog_w = if carrier_u > 12.0 { 1.28 } else { 1.15 };
        let mut sc = (dx * to_goal.x + dz * to_goal.y) * prog_w;
        if carrier_u > 12.0 && dx * atk < 0.0 {
            sc -= 0.45;
        }

        // 边线/底线安全惩罚
        let probe_x = pos.x + dx * 4.5;
        let probe_z = pos.z + dz * 4.5;
        if probe_x.abs() > PITCH_HALF_X - 3.5 {
            sc -= (probe_x.abs() - (PITCH_HALF_X - 3.5)) * 0.65;
        }
        if probe_z.abs() > PITCH_HALF_Z - 3.5 {
            sc -= (probe_z.abs() - (PITCH_HALF_Z - 3.5)) * 0.65;
        }

        // 防守球员斥力避让
        for os in 0..11 {
            let j = opp * 11 + os;
            if !sim.players[j].is_available() {
                continue;
            }
            let rel_x = sim.players[j].pos.x - pos.x;
            let rel_z = sim.players[j].pos.z - pos.z;
            let dist = (rel_x * rel_x + rel_z * rel_z).sqrt();
            if dist < 8.5 && dist > 0.05 {
                let align = (rel_x * dx + rel_z * dz) / dist;
                if rel_x * dx + rel_z * dz > -0.5 {
                    let prox = 1.0 - dist / 8.5;
                    sc -= prox * prox * (0.4 + 0.8 * align.max(0.0)) * 2.1;
                }
            }
        }

        // 边路进入进攻三区时略微鼓励内切射门或下底传中
        if carrier_u > 28.0 && pos.z.abs() > 14.0 {
            let inward = -pos.z.signum() * dz;
            sc += inward * 0.14;
        }

        if sc > best_sc {
            best_sc = sc;
            best_dir = Vec3::new(dx, 0.0, dz);
        }
    }

    let sprint = nearest_opp > 4.2 && dist_to_goal > 16.0;
    let spd = sim.players[oi].move_speed_cap(sprint, true) * (0.80 + 0.16 * diff);
    sim.players[oi].steer_with_inertia(best_dir, spd, dt, None);
}

/// 按与 `step_ball_physics` 一致的重力、空气阻力、马格努斯旋转与草皮弹跳/滚阻模型，
/// 预测无主球到达指定 X 平面（门将拦截平面）的时间、交点位置与速度。
/// 门将读球误差幅度（米，阶段 3.4 旋钮）：gk 属性越低、难度越低、离门越远，预判落点偏移越大。
pub fn gk_read_error(gk: f32, diff: f32, dist_line: f32) -> f32 {
    let dist_scale = (dist_line / 28.0).clamp(0.25, 1.3);
    ((1.0 - gk).max(0.0) * 0.55 + (1.0 - diff).max(0.0) * 0.18) * dist_scale
}

/// 预测球飞抵 `target_x` 平面的 `(用时, 交点, 速度)`。
///
/// 阶段 3.4 起改用与真实飞行同源的 `physics::step_ball_free`（阻力危机、旋转弧线、
/// 上下旋、高速子步、落地弹跳滚动），并关闭无旋随机扰动（不可预知，门将只读确定性主体）。
fn predict_ball_cross_x(
    bp: Vec3,
    bv: Vec3,
    spin: Vec3,
    target_x: f32,
    max_t: f32,
    tuning: &BallTuning,
) -> Option<(f32, Vec3, Vec3)> {
    let mut tuning = *tuning;
    tuning.knuckle_accel = 0.0;
    let dt = 1.0 / 60.0;
    let steps = ((max_t / dt).ceil() as usize).max(1) + 1;
    let mut b = physics::free_ball_at(bp, bv, spin);
    let mut t = 0.0f32;
    for _ in 0..steps {
        let p_prev = b.pos;
        physics::step_ball_free(&mut b, dt, &tuning);
        let np = b.pos;
        if (p_prev.x - target_x) * (np.x - target_x) <= 0.0 && (np.x - p_prev.x).abs() > 1e-5 {
            let frac = ((target_x - p_prev.x) / (np.x - p_prev.x)).clamp(0.0, 1.0);
            let hit = Vec3::new(
                target_x,
                p_prev.y + (np.y - p_prev.y) * frac,
                p_prev.z + (np.z - p_prev.z) * frac,
            );
            let vel = Vec3::new(
                (np.x - p_prev.x) / dt,
                (np.y - p_prev.y) / dt,
                (np.z - p_prev.z) / dt,
            );
            return Some((t + frac * dt, hit, vel));
        }
        t += dt;
        if t >= max_t {
            break;
        }
    }
    None
}

pub fn update_goalkeeper(sim: &mut MatchSim, gk_idx: usize, dt: f32, diff: f32) {
    if matches!(
        sim.players[gk_idx].action,
        PlayerAction::GkDiving
            | PlayerAction::GkDiveRecover
            | PlayerAction::GkPickup
            | PlayerAction::GkThrowing
            | PlayerAction::Kicking
            | PlayerAction::Jumping
    ) {
        return;
    }

    let team = gk_idx / 11;
    let own_gx = sim.own_goal_x(team);
    let atk = sim.attack_dir(team);
    let bp = sim.ball.pos;
    let bv = sim.ball.vel;

    // 面对射门预测落点并飞身侧扑/跃起高球抱球
    let dist_line = (bp.x - own_gx).abs();
    let ball_spd = bv.xz_len();
    // 射门（带 was_shot 标记且球速快）：门将提前读射，按真实弧线预测落点并提前移动/侧扑
    let shot_like = sim.ball.was_shot && ball_spd > 16.0;
    let heading_to_goal = bv.x * atk < -5.0 && dist_line < 34.0;
    if heading_to_goal && sim.ball.owner.is_none() {
        // 门将实际拦截平面在门线前约 1.6m
        let gk_x = own_gx + atk * 1.6;
        let tuning = sim.ball_tuning;
        if let Some((t, pred_pos, _v)) = predict_ball_cross_x(bp, bv, sim.ball.spin, gk_x, 1.35, &tuning) {
            // 3.4 读球误差：属性/难度/距离越低越容易误判（射门才启用；确定性伪随机相位，不吃主 RNG 流）
            let (misread_z, misread_y) = if shot_like {
                let base = gk_read_error(sim.players[gk_idx].gk, diff, dist_line);
                let phase = sim.frame_count as f32 * 0.11 + bp.x * 0.73 + bp.z * 1.31 + bv.x * 0.05;
                (phase.sin() * base, (phase * 1.7).cos() * base * 0.28)
            } else {
                (0.0, 0.0)
            };
            let pred_z = pred_pos.z + misread_z;
            let pred_y = (pred_pos.y + misread_y).max(0.2);
            let on_target =
                pred_pos.z.abs() < GOAL_HALF_Z + 0.35 && pred_pos.y < GOAL_HEIGHT + 0.40;
            let dz = pred_z - sim.players[gk_idx].pos.z;
            let dive_time = if shot_like { 0.80 } else { 0.62 };
            if on_target && t <= dive_time && sim.players[gk_idx].action == PlayerAction::Normal {
                if dz.abs() > 0.42 {
                    let dive_dir = dz.signum();
                    // 按剩余到达时间与阻尼位移公式反推侧扑初速，恰好扑向预测点而不越过
                    let max_dive = (4.0 + sim.players[gk_idx].gk * 1.8) * (0.86 + 0.14 * diff);
                    let need = dz.abs() * 2.0 / (1.0 - (-2.0 * t.max(0.12)).exp());
                    let dive_spd = need.clamp(2.4, max_dive);
                    let dive_vy = (2.0 + (pred_y - 0.6).clamp(0.0, 1.8) * 1.15).clamp(2.0, 3.8);
                    sim.players[gk_idx].action = PlayerAction::GkDiving;
                    sim.players[gk_idx].action_timer = (t + 0.16).clamp(0.42, 0.90);
                    sim.players[gk_idx].dive_dir = dive_dir;
                    sim.players[gk_idx].vel = Vec3::new(0.0, dive_vy, dive_dir * dive_spd);
                    return;
                } else if pred_y > 1.45 {
                    sim.players[gk_idx].action = PlayerAction::Jumping;
                    sim.players[gk_idx].action_timer = 0.56;
                    sim.players[gk_idx].vel = Vec3::new(0.0, 4.1, dz * 2.4);
                    return;
                }
            }
            let target = Vec3::new(gk_x, 0.0, pred_z.clamp(-GOAL_HALF_Z, GOAL_HALF_Z));
            let track_spd = if shot_like { 5.4 + diff * 1.3 } else { 5.0 + diff * 1.4 };
            move_gk_toward(sim, gk_idx, target, track_spd, dt);
            return;
        }
        // 慢速滚球/1.35s 内到不了拦截平面：保守跟防到球门线前
        let target = Vec3::new(gk_x, 0.0, (bp.z + bv.z * 0.4).clamp(-GOAL_HALF_Z, GOAL_HALF_Z));
        move_gk_toward(sim, gk_idx, target, 5.0 + diff * 1.4, dt);
        return;
    }

    // 2) 禁区内无人控制滚地球：若无队友更近，守门员主动出击抱球/解围
    let in_own_box = (bp.x - own_gx).abs() < 14.0 && bp.z.abs() < 12.5;
    if sim.ball.owner.is_none() && in_own_box {
        let gk_d = sim.players[gk_idx].pos.dist_xz(bp);
        let mut mate_closer = false;
        for slot in 1..11 {
            let mi = team * 11 + slot;
            if sim.players[mi].is_available() && sim.players[mi].pos.dist_xz(bp) + 1.5 < gk_d {
                mate_closer = true;
                break;
            }
        }
        if !mate_closer {
            let spd = sim.players[gk_idx].move_speed_cap(true, false);
            move_gk_toward(sim, gk_idx, Vec3::new(bp.x, 0.0, bp.z), spd, dt);
            return;
        }
    }

    // 3) 对方持球突入禁区：主动缩小射门角度
    if let Some(o) = sim.ball.owner {
        if o / 11 != team && (bp.x - own_gx).abs() < 12.5 && bp.z.abs() < 10.0 {
            let dist_b = (bp.x - own_gx).abs();
            let step_out = (dist_b * 0.45).clamp(2.2, 6.2);
            let gz = (bp.z * 0.45).clamp(-GOAL_HALF_Z, GOAL_HALF_Z);
            let target = Vec3::new(own_gx + atk * step_out, 0.0, gz);
            move_gk_toward(sim, gk_idx, target, 5.0 + diff * 1.1, dt);
            return;
        }
    }

    // 常规角平分线站位
    let gx_off = if (bp.x - own_gx).abs() < 22.0 { 3.2 } else { 1.8 };
    let gz = (bp.z * 0.28).clamp(-GOAL_HALF_Z * 0.78, GOAL_HALF_Z * 0.78);
    let target = Vec3::new(own_gx + atk * gx_off, 0.0, gz);
    move_gk_toward(sim, gk_idx, target, 4.2, dt);
}

/// 界外球目标评估：FIFA 第 15 条规则界外球无越位，优先选择球道畅通、摆脱盯防、向前的接应点。
pub fn select_best_throw_in_target(
    sim: &MatchSim,
    team: usize,
    taker: usize,
    aim_dir: Option<Vec3>,
) -> Option<usize> {
    let throw_pos = sim.set_piece_pos;
    let atk = sim.attack_dir(team);
    let opp = 1 - team;
    let side_sign = if throw_pos.z >= 0.0 { 1.0 } else { -1.0 };
    let inbound = -side_sign;
    let aim_norm = aim_dir.map(|d| Vec3::new(d.x, 0.0, d.z).normalize_or_zero());

    let mut best = None;
    let mut best_score = -1e9f32;
    for slot in 1..11 {
        let i = team * 11 + slot;
        if i == taker || !sim.players[i].is_available() {
            continue;
        }
        let mp = sim.players[i].pos;
        if (mp.z - throw_pos.z) * inbound < 1.2 {
            continue;
        }
        let delta = Vec3::new(mp.x - throw_pos.x, 0.0, mp.z - throw_pos.z);
        let dist = delta.xz_len();
        if !(3.0..=26.0).contains(&dist) {
            continue;
        }
        let dir = delta.scale(1.0 / dist);
        let mut align_bonus = 0.0f32;
        if let Some(ad) = aim_norm {
            if ad.xz_len() > 0.1 {
                let align = dir.dot(ad);
                if align < 0.45 {
                    continue;
                }
                align_bonus = align * 2.4;
            }
        }

        let mut recv_space = f32::MAX;
        let mut lane_clear = f32::MAX;
        for os in 0..11 {
            let j = opp * 11 + os;
            if !sim.players[j].is_available() {
                continue;
            }
            let op = sim.players[j].pos;
            let d_recv = op.dist_xz(mp);
            if d_recv < recv_space {
                recv_space = d_recv;
            }
            if op.dist_xz(throw_pos) < dist + 1.5 {
                let ld = point_to_segment_dist_xz(op, throw_pos, mp);
                if ld < lane_clear {
                    lane_clear = ld;
                }
            }
        }

        let lane_pen = if lane_clear < 1.3 { -1.3 } else { 0.0 };
        let prog = ((mp.x - throw_pos.x) * atk / 18.0).clamp(-0.35, 0.75) * 0.65;
        let score = recv_space.min(6.5) * 0.24
            + lane_clear.min(3.0) * 0.16
            + lane_pen
            - (dist - 11.0).abs() * 0.04
            + prog
            + align_bonus;

        if score > best_score {
            best_score = score;
            best = Some(i);
        }
    }
    best
}

/// 界外球期间的实时战术 AI：进攻方 4 名附近队友主动跑位拉扯接应（短接/沿边前插/内线支点/后方保护），
/// 防守方同步紧逼盯人、封堵发球线路并遵守 2m 退距规则，其余球员向球侧紧凑横移。
pub fn update_throw_in_ai(sim: &mut MatchSim, dt: f32) {
    let team = sim.set_piece_team;
    let opp = 1 - team;
    let taker = sim.set_piece_taker;
    let throw_pos = sim.set_piece_pos;
    let side_sign = if throw_pos.z >= 0.0 { 1.0 } else { -1.0 };
    let inbound = -side_sign;
    let atk = sim.attack_dir(team);
    let diff = sim.cfg.difficulty.skill();
    let t_wave = sim.frame_count as f32 * (1.0 / 60.0) * 2.1;

    // 1) 进攻方选出距离发球点最近的 4 名外场队友（零堆分配）
    let mut recv_slots = [None; 4];
    let mut recv_dists = [f32::MAX; 4];
    let mut is_recv = [false; 11];
    for slot in 1..11 {
        let i = team * 11 + slot;
        if i == taker || !sim.players[i].is_available() {
            continue;
        }
        let d = sim.players[i].pos.dist_xz(throw_pos);
        for k in 0..4 {
            if d < recv_dists[k] {
                for m in (k + 1..4).rev() {
                    recv_dists[m] = recv_dists[m - 1];
                    recv_slots[m] = recv_slots[m - 1];
                }
                recv_dists[k] = d;
                recv_slots[k] = Some(slot);
                break;
            }
        }
    }

    let recv_targets = [
        // 0: 短距离拉边接应（左右轻摆晃开盯人）
        Vec3::new(
            (throw_pos.x + atk * (2.5 + 2.8 * t_wave.sin()))
                .clamp(-PITCH_HALF_X + 3.5, PITCH_HALF_X - 3.5),
            0.0,
            (throw_pos.z + inbound * (6.2 + 1.5 * (t_wave * 0.85).cos()))
                .clamp(-PITCH_HALF_Z + 2.2, PITCH_HALF_Z - 2.2),
        ),
        // 1: 沿边前插（利用界外球无越位规则拉开纵深）
        Vec3::new(
            (throw_pos.x + atk * (12.5 + 3.2 * (t_wave * 0.9 + 1.1).sin()))
                .clamp(-PITCH_HALF_X + 3.0, PITCH_HALF_X - 3.0),
            0.0,
            (throw_pos.z + inbound * (4.6 + 1.5 * (t_wave * 0.75).cos()))
                .clamp(-PITCH_HALF_Z + 2.0, PITCH_HALF_Z - 2.0),
        ),
        // 2: 内线三角支点
        Vec3::new(
            (throw_pos.x + atk * (5.2 + 2.2 * (t_wave * 0.75 + 2.3).cos()))
                .clamp(-PITCH_HALF_X + 4.5, PITCH_HALF_X - 4.5),
            0.0,
            (throw_pos.z + inbound * (12.2 + 1.8 * (t_wave * 0.8).sin()))
                .clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5),
        ),
        // 3: 后侧安全接应/回做点
        Vec3::new(
            (throw_pos.x - atk * (7.8 + 1.8 * (t_wave * 0.7).sin()))
                .clamp(-PITCH_HALF_X + 5.0, PITCH_HALF_X - 5.0),
            0.0,
            (throw_pos.z + inbound * (8.2 + 1.4 * (t_wave * 0.65).cos()))
                .clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5),
        ),
    ];

    for k in 0..4 {
        if let Some(slot) = recv_slots[k] {
            is_recv[slot] = true;
            let idx = team * 11 + slot;
            let target = recv_targets[k];
            let p_pos = sim.players[idx].pos;
            let delta = target.sub(p_pos);
            let dist = delta.xz_len();
            let spd = sim.players[idx].move_speed_cap(dist > 6.5, false)
                * if dist > 5.0 { 0.92 } else { 0.76 };
            let look_throw = if dist < 2.2 {
                let to_t = throw_pos.sub(p_pos);
                if to_t.xz_len() > 0.2 {
                    Some(to_t.z.atan2(to_t.x))
                } else {
                    None
                }
            } else {
                None
            };
            if dist > 0.25 {
                sim.players[idx].steer_with_inertia(delta, spd, dt, look_throw);
            } else {
                sim.players[idx].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_throw);
            }
        }
    }

    // 进攻方其余外场队友整体向球侧紧凑移动
    let atk_block = build_team_block(sim, team, true);
    let bp = sim.ball.pos;
    for slot in 1..11 {
        let idx = team * 11 + slot;
        if idx == taker || is_recv[slot] || !sim.players[idx].is_available() {
            continue;
        }
        let anchor = atk_block.zonal_anchor(sim.players[idx].home_anchor, sim.players[idx].role, bp);
        let target = Vec3::new(
            lerp(anchor.x, throw_pos.x, 0.16).clamp(-PITCH_HALF_X + 4.5, PITCH_HALF_X - 4.5),
            0.0,
            lerp(anchor.z, throw_pos.z + inbound * 16.0, 0.28)
                .clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5),
        );
        let p_pos = sim.players[idx].pos;
        let delta = target.sub(p_pos);
        let dist = delta.xz_len();
        let look_throw = if dist < 1.8 {
            let to_t = throw_pos.sub(p_pos);
            if to_t.xz_len() > 0.2 {
                Some(to_t.z.atan2(to_t.x))
            } else {
                None
            }
        } else {
            None
        };
        let spd = sim.players[idx].move_speed_cap(false, false) * 0.80;
        if dist > 0.35 {
            sim.players[idx].steer_with_inertia(delta, spd, dt, look_throw);
        } else {
            sim.players[idx].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_throw);
        }
    }
    update_goalkeeper(sim, team * 11, dt, diff);

    // 2) 防守方紧盯前 3 名接应点，另派 1 人封堵发球线路（严格遵守 >= 2m 退距规则）
    let mut used = [false; 11];
    let opp_own_goal = Vec3::new(sim.own_goal_x(opp), 0.0, 0.0);
    for k in 0..3 {
        let Some(r_slot) = recv_slots[k] else {
            continue;
        };
        let r_idx = team * 11 + r_slot;
        let recv_pos = sim.players[r_idx].pos;
        let mut best_slot = None;
        let mut best_d = f32::MAX;
        for d_slot in 1..11 {
            if used[d_slot] {
                continue;
            }
            let d_idx = opp * 11 + d_slot;
            if !sim.players[d_idx].is_available() {
                continue;
            }
            let d = sim.players[d_idx].pos.dist_xz(recv_pos);
            if d < best_d {
                best_d = d;
                best_slot = Some(d_slot);
            }
        }
        if let Some(d_slot) = best_slot {
            used[d_slot] = true;
            let d_idx = opp * 11 + d_slot;
            let to_goal = opp_own_goal.sub(recv_pos).normalize_or(Vec3::new(-atk, 0.0, 0.0));
            let to_throw = throw_pos.sub(recv_pos).normalize_or(Vec3::new(0.0, 0.0, -inbound));
            let mut mark_pos = recv_pos.add(to_goal.scale(1.15)).add(to_throw.scale(0.85));
            mark_pos.x = mark_pos.x.clamp(-PITCH_HALF_X + 2.0, PITCH_HALF_X - 2.0);
            mark_pos.z = mark_pos.z.clamp(-PITCH_HALF_Z + 1.8, PITCH_HALF_Z - 1.8);
            if mark_pos.dist_xz(throw_pos) < 2.6 {
                let away = mark_pos.sub(throw_pos).normalize_or(Vec3::new(0.0, 0.0, inbound));
                mark_pos = throw_pos.add(away.scale(2.75));
                mark_pos.x = mark_pos.x.clamp(-PITCH_HALF_X + 2.0, PITCH_HALF_X - 2.0);
                mark_pos.z = mark_pos.z.clamp(-PITCH_HALF_Z + 1.8, PITCH_HALF_Z - 1.8);
            }
            mark_pos.y = 0.0;
            let p_pos = sim.players[d_idx].pos;
            let delta = mark_pos.sub(p_pos);
            let dist = delta.xz_len();
            let spd = sim.players[d_idx].move_speed_cap(dist > 4.5, false) * 0.90;
            let look_throw = if dist < 2.2 {
                let to_t = throw_pos.sub(p_pos);
                if to_t.xz_len() > 0.2 {
                    Some(to_t.z.atan2(to_t.x))
                } else {
                    None
                }
            } else {
                None
            };
            if dist > 0.25 {
                sim.players[d_idx].steer_with_inertia(delta, spd, dt, look_throw);
            } else {
                sim.players[d_idx].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_throw);
            }
        }
    }

    // 1 名发球线封堵者（距离发球点 >= 3.0m）
    let screen_pos = Vec3::new(
        (throw_pos.x + atk * 2.0).clamp(-PITCH_HALF_X + 3.0, PITCH_HALF_X - 3.0),
        0.0,
        (throw_pos.z + inbound * 3.6).clamp(-PITCH_HALF_Z + 2.2, PITCH_HALF_Z - 2.2),
    );
    let mut best_screen = None;
    let mut best_sd = f32::MAX;
    for d_slot in 1..11 {
        if used[d_slot] {
            continue;
        }
        let d_idx = opp * 11 + d_slot;
        if !sim.players[d_idx].is_available() {
            continue;
        }
        let d = sim.players[d_idx].pos.dist_xz(screen_pos);
        if d < best_sd {
            best_sd = d;
            best_screen = Some(d_slot);
        }
    }
    if let Some(d_slot) = best_screen {
        used[d_slot] = true;
        let d_idx = opp * 11 + d_slot;
        let p_pos = sim.players[d_idx].pos;
        let delta = screen_pos.sub(p_pos);
        let dist = delta.xz_len();
        let spd = sim.players[d_idx].move_speed_cap(dist > 4.5, false) * 0.88;
        let to_t = throw_pos.sub(p_pos);
        let look_throw = if dist < 2.2 && to_t.xz_len() > 0.2 {
            Some(to_t.z.atan2(to_t.x))
        } else {
            None
        };
        if dist > 0.25 {
            sim.players[d_idx].steer_with_inertia(delta, spd, dt, look_throw);
        } else {
            sim.players[d_idx].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_throw);
        }
    }

    // 防守方其余队员向发球侧紧凑保护并维持防线高度
    let def_block = build_team_block(sim, opp, false);
    for d_slot in 1..11 {
        if used[d_slot] {
            continue;
        }
        let d_idx = opp * 11 + d_slot;
        if !sim.players[d_idx].is_available() {
            continue;
        }
        let anchor = def_block.zonal_anchor(sim.players[d_idx].home_anchor, sim.players[d_idx].role, bp);
        let mut target = Vec3::new(
            anchor.x,
            0.0,
            lerp(anchor.z, throw_pos.z + inbound * 18.0, 0.30)
                .clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5),
        );
        if target.dist_xz(throw_pos) < 2.6 {
            let away = target.sub(throw_pos).normalize_or(Vec3::new(0.0, 0.0, inbound));
            target = throw_pos.add(away.scale(2.75));
            target.x = target.x.clamp(-PITCH_HALF_X + 2.5, PITCH_HALF_X - 2.5);
            target.z = target.z.clamp(-PITCH_HALF_Z + 2.5, PITCH_HALF_Z - 2.5);
        }
        target.y = 0.0;
        let p_pos = sim.players[d_idx].pos;
        let delta = target.sub(p_pos);
        let dist = delta.xz_len();
        let look_throw = if dist < 1.8 {
            let to_t = throw_pos.sub(p_pos);
            if to_t.xz_len() > 0.2 {
                Some(to_t.z.atan2(to_t.x))
            } else {
                None
            }
        } else {
            None
        };
        let spd = sim.players[d_idx].move_speed_cap(false, false) * 0.80;
        if dist > 0.35 {
            sim.players[d_idx].steer_with_inertia(delta, spd, dt, look_throw);
        } else {
            sim.players[d_idx].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_throw);
        }
    }
    update_goalkeeper(sim, opp * 11, dt, diff);
}

fn move_gk_toward(sim: &mut MatchSim, gk_idx: usize, target: Vec3, speed: f32, dt: f32) {
    let delta = target.sub(sim.players[gk_idx].pos);
    let dist = delta.xz_len();
    let look = sim.ball.pos.sub(sim.players[gk_idx].pos);
    let look_ang = if look.xz_len() > 0.2 {
        Some(look.z.atan2(look.x))
    } else {
        None
    };
    if dist > 0.15 {
        sim.players[gk_idx].steer_with_inertia(delta, speed, dt, look_ang);
    } else {
        sim.players[gk_idx].steer_with_inertia(Vec3::ZERO, 0.0, dt, look_ang);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{self, BallTuning};
    use crate::sim::{MatchConfig, BALL_RADIUS};

    #[test]
    fn loose_ball_roles_have_no_press_or_intercept_duplicates() {
        use crate::sim::{MatchPhase, PlayerAction};
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        cfg.offside_enabled = false;
        let mut sim = MatchSim::new(cfg, 9601);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].pos = Vec3::new(30.0, 0.0, -20.0 + i as f32 * 1.8);
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
        }
        sim.players[7].pos = Vec3::new(-4.0, 0.0, 0.5);
        sim.players[8].pos = Vec3::new(-5.0, 0.0, -2.0);
        sim.players[9].pos = Vec3::new(-7.0, 0.0, 3.0);
        sim.ball.owner = None;
        sim.ball.pass_team = None;
        sim.ball.was_shot = false;
        sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 0.0);
        sim.ball.vel = Vec3::ZERO;
        sim.ball.last_touch_team = 1;
        let team = 0usize;
        let blk = build_team_block(&sim, team, false);
        let mut anchors = [Vec3::ZERO; 11];
        for slot in 1..11 {
            let p = &sim.players[team * 11 + slot];
            anchors[slot] = blk.zonal_anchor(p.home_anchor, p.role, sim.ball.pos);
        }
        // 松球：防守分工里不再出现额外的 Press / Intercept（避免 Press + loose_chaser 多人同抢）
        let roles = assign_def_roles(&sim, team, &blk, &anchors, true);
        let press_n = roles.iter().filter(|r| matches!(r, DefRole::Press)).count();
        let intercept_n = roles.iter().filter(|r| matches!(r, DefRole::Intercept)).count();
        assert_eq!(press_n, 0, "松球时防守分工不应再指派 Press");
        assert_eq!(intercept_n, 0, "松球时防守分工不应再指派 Intercept");
        // 且唯一追球者就是最近的 7 号
        let chaser = select_loose_chaser(&sim, team, sim.ball.pos);
        assert_eq!(chaser, Some(7), "松球唯一追球者应为最近的非门将球员 7 号: {chaser:?}");

        // 传球飞行中（pass_team 有、owner 无）：最多一个 Intercept 或一个兜底 Press，不同时出现
        let mut sim2 = sim;
        sim2.ball.pass_team = Some(1);
        sim2.ball.vel = Vec3::new(-14.0, 0.0, 0.0);
        let blk2 = build_team_block(&sim2, team, false);
        let roles2 = assign_def_roles(&sim2, team, &blk2, &anchors, false);
        let has_intercept = roles2.iter().any(|r| matches!(r, DefRole::Intercept));
        let press2 = roles2.iter().filter(|r| matches!(r, DefRole::Press)).count();
        assert!(press2 <= 1, "传球飞行中也只允许一个主追球者");
        if has_intercept {
            assert_eq!(press2, 0, "已有拦截者时不应再叠加 Press");
        }
    }

    #[test]
    fn loose_chaser_always_picks_nearest_even_when_far() {
        use crate::sim::{MatchPhase, PlayerAction};
        let mut cfg = MatchConfig::default();
        cfg.ai_home = true;
        let mut sim = MatchSim::new(cfg, 9602);
        sim.phase = MatchPhase::Playing;
        for i in 0..22 {
            sim.players[i].pos = Vec3::new(45.0, 0.0, -20.0 + i as f32 * 1.8);
            sim.players[i].vel = Vec3::ZERO;
            sim.players[i].action = PlayerAction::Normal;
            sim.players[i].action_timer = 0.0;
        }
        sim.players[6].pos = Vec3::new(20.0, 0.0, 0.0);
        sim.players[9].pos = Vec3::new(14.0, 0.0, 0.0);
        sim.ball.pos = Vec3::new(0.0, BALL_RADIUS, 0.0);
        // 最近者 9 号距球 14m（旧版 > 1.10s ≈ 8.3m 被上限滤掉 → 没人追）
        assert_eq!(select_loose_chaser(&sim, 0, sim.ball.pos), Some(9));
        // 最近者受伤/滑铲状态时仍会选下一名最近者，而不是没人
        sim.players[9].action = PlayerAction::Sliding;
        sim.players[9].action_timer = 0.4;
        assert_eq!(select_loose_chaser(&sim, 0, sim.ball.pos), Some(6));
    }

    #[test]
    fn gk_read_error_scales_with_ability_difficulty_and_distance() {
        let weak = gk_read_error(0.55, 0.7, 28.0);
        let strong = gk_read_error(0.95, 0.7, 28.0);
        assert!(weak > strong * 3.0, "弱门将读球误差应显著大于强门将: {weak} vs {strong}");
        let far = gk_read_error(0.6, 0.6, 28.0);
        let near = gk_read_error(0.6, 0.6, 9.0);
        assert!(far > near, "远距离门将读球误差应更大: far={far} near={near}");
        let hard = gk_read_error(0.6, 0.4, 20.0);
        let easy = gk_read_error(0.6, 0.9, 20.0);
        assert!(hard > easy, "低难度下门将误差应更大: hard={hard} easy={easy}");
    }

    #[test]
    fn keeper_cross_prediction_matches_physics_kernel_with_spin() {
        let tuning = BallTuning::v2();
        // 带侧旋+后旋的射门：预测过门将平面点必须与真实物理积分逐帧一致（同一内核）
        let bp = Vec3::new(20.0, BALL_RADIUS, -2.0);
        let bv = Vec3::new(27.0, 7.0, 3.5);
        let spin = Vec3::new(0.0, 9.0, 3.0);
        let gk_x = 44.9f32;
        let (t_pred, hit, _v) =
            predict_ball_cross_x(bp, bv, spin, gk_x, 1.35, &tuning).expect("应有过平面预测");
        let _ = t_pred;
        // 用真实比赛同一调用（step_ball_free + 含旋）核对交点
        let mut b = physics::free_ball_at(bp, bv, spin);
        let mut cross = None;
        for _ in 0..90 {
            let prev = b.pos;
            physics::step_ball_free(&mut b, 1.0 / 60.0, &tuning);
            if (prev.x - gk_x) * (b.pos.x - gk_x) <= 0.0 && (b.pos.x - prev.x).abs() > 1e-5 {
                let frac = (gk_x - prev.x) / (b.pos.x - prev.x);
                cross = Some((prev.y + (b.pos.y - prev.y) * frac, prev.z + (b.pos.z - prev.z) * frac));
                break;
            }
        }
        let (y, z) = cross.expect("真实飞行应越过门将平面");
        // 关闭无旋扰动后两者逐位一致（该球旋转 9+ rad/s 本就不触发扰动）
        assert!((hit.y - y).abs() < 1e-3, "预测高度应与真实飞行一致: pred={} actual={y}", hit.y);
        assert!((hit.z - z).abs() < 1e-3, "预测横向应与真实飞行一致: pred={} actual={z}", hit.z);
        assert!(hit.y.is_finite() && hit.z.is_finite());
    }

    #[test]
    fn adapt_params_shift_team_block_anchors() {
        let mut cfg = crate::sim::MatchConfig::default();
        cfg.fast_headless = true;
        cfg.use_chacha_rng = true;
        let mut sim = MatchSim::new_chacha(cfg, 55, 0);
        sim.phase = crate::sim::MatchPhase::Playing;
        sim.ball.owner = Some(5); // 主队持球 -> 客队处于防守态
        sim.ball.pos = Vec3::new(10.0, 0.22, 0.0);

        let base_anchors = compute_team_anchors(&sim, 1);
        let atk1 = sim.attack_dir(1);

        sim.adapt_params[1] = crate::command::TacticalAdaptParams {
            def_line_offset_m: -5.0,
            compactness_offset_m: -4.0,
            width_bias: 0.0,
            flank_shift_z: 4.0,
            press_radius_offset_m: 0.0,
            slider_press_bias: 0.0,
        };
        let adj_anchors = compute_team_anchors(&sim, 1);
        let du = (adj_anchors[2].x - base_anchors[2].x) * atk1;
        let dz = adj_anchors[2].z - base_anchors[2].z;
        assert!(du < -3.0, "def_line_offset=-5 should drop backline: du={du:.2}");
        assert!((dz - 4.0).abs() < 0.5, "flank_shift_z=+4 should shift anchor z: dz={dz:.2}");
    }
}
