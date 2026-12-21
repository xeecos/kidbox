//! 统一球体飞行动力学内核（见 `docs/SOCCER_PHYSICS_PLAN.md` 阶段 0/1）。
//!
//! 设计目标：真实积分、传球/射门初速反推、落点预测全部走这里，同一套
//! `BallTuning` + 同一个逐步积分内核，避免 `sim.rs` 里同一组公式被抄写多份、
//! 改一处漏一处（旧版搓射加旋后仍按无旋弹道瞄准、落点预测忽略旋转）。
//!
//! 模型保持本项目的街机量纲（`GRAVITY = 13.0`、`BALL_RADIUS = 0.22`），
//! 只把"形状"换成真实足球物理：
//! - 二次空气阻力 + 阻力危机 `C_d(v)`（高速超临界低阻、减速穿越临界区后阻力骤增）
//! - 马格努斯力 `ω × v` 与旋转指数衰减
//! - 无旋高速球（电梯球）的确定性随机侧向扰动
//! - 法向恢复弹跳 + 草皮滚动阻力（与旧版逐位一致的 `legacy()` 保留用于回归对比）

use crate::math::{Quat, Vec3};
use crate::sim::{Ball, BALL_RADIUS, GRAVITY};

/// 速度采样步长：所有求解/预测与真实积分共用 1/60 s 固定步长。
pub const STEP_DT: f32 = 1.0 / 60.0;

/// 阻力危机参数：`v_lo..v_hi` 为临界速度带（游戏速度量纲 m/s）。
///
/// 高速（大于 `v_hi`）为超临界湍流，阻力系数低（`k_high_speed`）；
/// 低速（小于 `v_lo`）为亚临界层流，阻力系数高（`k_low_speed`）。
/// 一脚大力射门出手时处于低阻区，减速穿越临界带后阻力骤增，产生末段急坠。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragCrisis {
    pub v_lo: f32,
    pub v_hi: f32,
    pub k_high_speed: f32,
    pub k_low_speed: f32,
}

/// 球体物理全部可调参数。`Default` 为阶段 1 新模型，`legacy()` 为重构前旧手感。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallTuning {
    pub gravity: f32,
    /// 无阻力危机时的二次阻力系数（1/m），`Δv = -k·|v|·v·dt`。
    pub drag_k: f32,
    /// 单步阻力比例上限（防极端速度下数值爆炸）。
    pub drag_cap_per_step: f32,
    /// 马格努斯系数：`Δv = magnus_k·(ω × v)·dt`。
    pub magnus_k: f32,
    /// 旋转指数衰减率（1/s）：`ω *= exp(-spin_decay·dt)`。
    pub spin_decay: f32,
    /// 地面弹跳法向恢复系数。
    pub bounce_e: f32,
    /// 弹跳时切向速度保留比例（仅旧版模型使用）。
    pub bounce_tangent_keep: f32,
    /// 草皮切向摩擦系数 μ（阶段 2 弹跳冲量模型）：
    /// `> 0` 时用库仑摩擦冲量耦合平动与自转（滑动/粘着/滚动自动切换）；
    /// `0` 退回旧版固定切向保留系数（`legacy()` 金样）。
    pub bounce_friction_mu: f32,
    /// 法向入射速度低于该值时不再弹起，转入滚动/静止。
    pub bounce_min_vn: f32,
    /// 滚动/贴地段的指数阻尼（1/s）。
    pub roll_damp_exp: f32,
    /// 草皮滚动阻力减速度（m/s²）。
    pub roll_decel: f32,
    /// 阻力危机模型；`None` 时使用恒定 `drag_k`。
    pub drag_crisis: Option<DragCrisis>,
    /// 无旋球随机侧向扰动加速度幅度（m/s²）；0 关闭。
    pub knuckle_accel: f32,
    /// 触发无旋扰动的自转阈值（rad/s）。
    pub knuckle_spin_thresh: f32,
    /// 触发无旋扰动的最低飞行速度（m/s）。
    pub knuckle_v_min: f32,
    /// 子步长度（m）：单步位移超过它时自动拆子步；0 关闭（旧行为）。
    pub substep_len: f32,
}

impl BallTuning {
    /// 与重构前 `sim.rs` 旧公式逐位等价的参数（用于 A/B 与金样回归）。
    pub const fn legacy() -> Self {
        Self {
            gravity: GRAVITY,
            drag_k: 0.016,
            drag_cap_per_step: 0.45,
            magnus_k: 0.032,
            spin_decay: 0.72,
            bounce_e: 0.58,
            bounce_tangent_keep: 0.90,
            bounce_friction_mu: 0.0,
            bounce_min_vn: 1.1,
            roll_damp_exp: 0.72,
            roll_decel: 0.45,
            drag_crisis: None,
            knuckle_accel: 0.0,
            knuckle_spin_thresh: 4.0,
            knuckle_v_min: 22.0,
            substep_len: 0.0,
        }
    }

    /// 新模型：阶段 1（阻力危机 + 无旋球扰动 + 高速子步）+ 阶段 2（自转耦合弹跳与滚动）。
    pub const fn v2() -> Self {
        Self {
            gravity: GRAVITY,
            drag_k: 0.016,
            drag_cap_per_step: 0.45,
            magnus_k: 0.032,
            spin_decay: 0.65,
            bounce_e: 0.58,
            bounce_tangent_keep: 0.90,
            bounce_friction_mu: 0.42,
            bounce_min_vn: 1.1,
            roll_damp_exp: 0.72,
            roll_decel: 0.45,
            drag_crisis: Some(DragCrisis {
                v_lo: 20.0,
                v_hi: 27.0,
                k_high_speed: 0.0140,
                k_low_speed: 0.0180,
            }),
            knuckle_accel: 0.55,
            knuckle_spin_thresh: 4.0,
            knuckle_v_min: 22.0,
            substep_len: 0.18,
        }
    }
}

impl Default for BallTuning {
    fn default() -> Self {
        Self::v2()
    }
}

/// 速度相关的二次阻力系数（含可选的阻力危机平滑过渡）。
#[inline]
pub fn drag_coeff(speed: f32, t: &BallTuning) -> f32 {
    match t.drag_crisis {
        None => t.drag_k,
        Some(dc) => {
            let s = smoothstep(dc.v_lo, dc.v_hi, speed);
            dc.k_low_speed + (dc.k_high_speed - dc.k_low_speed) * s
        }
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let u = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn next_u32(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *seed
}

#[inline]
fn unit01(seed: &mut u32) -> f32 {
    (next_u32(seed) >> 8) as f32 / 16_777_216.0
}

/// 单个子步的飞行积分：空气阻力（含阻力危机）→ 马格努斯 → 无旋扰动 → 重力 → 旋减 → 位移。
///
/// 不做地面碰撞，便于求解器逐帧读取自由飞行轨迹；地面接触由 [`ground_contact`] 处理。
#[inline]
pub fn step_flight(ball: &mut Ball, dt: f32, t: &BallTuning) {
    let speed = ball.vel.len();
    let k = drag_coeff(speed, t);
    let drag = (-k * speed * dt).max(-t.drag_cap_per_step);
    ball.vel = ball.vel.add(ball.vel.scale(drag));
    let magnus = ball.spin.cross(ball.vel).scale(t.magnus_k * dt);
    ball.vel = ball.vel.add(magnus);
    if t.knuckle_accel > 0.0 && ball.knuckle_accel.xz_len() > 1e-6 {
        ball.vel = ball.vel.add(ball.knuckle_accel.scale(dt));
    }
    ball.vel.y -= t.gravity * dt;
    ball.spin = ball.spin.scale((-dt * t.spin_decay).exp());
    ball.pos = ball.pos.add(ball.vel.scale(dt));
}

/// 地面接触（弹跳 + 滚动）。
///
/// 新模型（`bounce_friction_mu > 0`）：
/// - **弹跳**：法向恢复 `e`；切向用库仑摩擦冲量，接触点水平滑移速度
///   `u = v_xz + ω×r`（`r = (0, -R, 0)`，故 `u = (v_x + ω_z·R, v_z - ω_x·R)`）。
///   使 `u` 归零所需冲量 `|J_stick| = |u| / 3.5`（实心球 `I = 2/5·mR²`，滑移对外力响应系数 1+2.5），
///   上限 `μ·J_n`（`J_n = (1+e)·|v_y|`）：所需 ≤ 上限则粘着停滑，否则按上限滑动。
///   冲量同时更新平动与自转（`Δω_x = -J_z/(0.4R)`、`Δω_z = J_x/(0.4R)`），
///   所以**回旋球落地会减速/倒转、上旋球落地会前窜**；侧旋 `ω_y` 在草皮上快速衰减。
/// - **滚动**：施加草皮滚动阻力后把自转锁定为纯滚动 `ω = (v_z/R, 0, -v_x/R)`（满足 `v = ω×r`）。
///
/// `bounce_friction_mu == 0` 时完全退回阶段 1 的旧公式（`legacy()` 金样用）。
#[inline]
pub fn ground_contact(ball: &mut Ball, dt: f32, t: &BallTuning) {
    if ball.pos.y >= BALL_RADIUS {
        return;
    }
    ball.pos.y = BALL_RADIUS;
    if ball.vel.y < -t.bounce_min_vn {
        let jn = (1.0 + t.bounce_e) * (-ball.vel.y);
        if t.bounce_friction_mu > 0.0 {
            let ux = ball.vel.x + ball.spin.z * BALL_RADIUS;
            let uz = ball.vel.z - ball.spin.x * BALL_RADIUS;
            let us = (ux * ux + uz * uz).sqrt();
            let mut jx = 0.0f32;
            let mut jz = 0.0f32;
            if us > 1e-5 {
                let stick = us / 3.5;
                let mag = stick.min(t.bounce_friction_mu * jn);
                jx = -ux / us * mag;
                jz = -uz / us * mag;
            }
            ball.vel.x += jx;
            ball.vel.z += jz;
            ball.spin.x += -jz / (0.4 * BALL_RADIUS);
            ball.spin.z += jx / (0.4 * BALL_RADIUS);
            ball.spin.y *= (-dt * 6.0).exp();
        } else {
            ball.vel.x *= t.bounce_tangent_keep;
            ball.vel.z *= t.bounce_tangent_keep;
        }
        ball.vel.y = -ball.vel.y * t.bounce_e;
    } else {
        ball.vel.y = 0.0;
        let fric = (-dt * t.roll_damp_exp).exp();
        ball.vel.x *= fric;
        ball.vel.z *= fric;
        let hs = ball.vel.xz_len();
        if hs > 0.01 {
            let decel = (hs - t.roll_decel * dt).max(0.0) / hs;
            ball.vel.x *= decel;
            ball.vel.z *= decel;
        }
        if t.bounce_friction_mu > 0.0 {
            // 纯滚动约束：ω = (v_z/R, 0, -v_x/R)（由 v = ω×r 解出）
            ball.spin = Vec3::new(ball.vel.z / BALL_RADIUS, 0.0, -ball.vel.x / BALL_RADIUS);
        }
    }
}

/// 滚动视觉姿态积分（球体按水平速度绕垂直于速度的轴转动）。
#[inline]
pub fn roll_visual(ball: &mut Ball, dt: f32) {
    let horiz = ball.vel.xz_len();
    if horiz > 0.05 {
        let axis = Vec3::new(ball.vel.z, 0.0, -ball.vel.x).normalize_or(Vec3::X);
        ball.rot = Quat::axis_angle(axis, horiz * dt / BALL_RADIUS)
            .mul(ball.rot)
            .normalize();
    }
}

/// 无旋高速球（电梯球）的确定性随机扰动：每 0.18–0.30 s 换一次侧向加速度目标。
///
/// 只依赖球自带的 `knuckle_seed`（由 `kick_ball` 播种），不消耗 `MatchSim::rng`，
/// 因此不会改变既有比赛流程的随机序列；同一场比赛可完全复现。
fn update_knuckle(ball: &mut Ball, dt: f32, t: &BallTuning) {
    let active = t.knuckle_accel > 0.0
        && ball.spin.len() < t.knuckle_spin_thresh
        && ball.vel.len() > t.knuckle_v_min
        && ball.pos.y > BALL_RADIUS + 0.35;
    if !active {
        ball.knuckle_accel = Vec3::ZERO;
        ball.knuckle_timer = 0.0;
        return;
    }
    ball.knuckle_timer -= dt;
    if ball.knuckle_timer <= 0.0 {
        let hx = ball.vel.x;
        let hz = ball.vel.z;
        let hl = (hx * hx + hz * hz).sqrt();
        let perp = if hl > 0.5 {
            Vec3::new(-hz / hl, 0.0, hx / hl)
        } else {
            Vec3::X
        };
        let lateral = unit01(&mut ball.knuckle_seed) * 2.0 - 1.0;
        let vertical = unit01(&mut ball.knuckle_seed) * 2.0 - 1.0;
        ball.knuckle_accel = perp
            .scale(lateral * t.knuckle_accel)
            .add(Vec3::new(0.0, vertical * t.knuckle_accel * 0.22, 0.0));
        ball.knuckle_timer = 0.18 + 0.12 * unit01(&mut ball.knuckle_seed);
    }
}

/// 自由球一步积分：飞行（可拆子步，每子步后做地面接触）+ 滚动视觉旋转。
///
/// 子步数量仅由 `substep_len` 与当前速度决定，最大 8 步；`legacy()`（`substep_len = 0`）
/// 时与旧版 `step_ball_physics` 的飞行/弹跳/滚动块逐位一致。
pub fn step_ball_free(ball: &mut Ball, dt: f32, t: &BallTuning) {
    update_knuckle(ball, dt, t);
    let n = if t.substep_len > 0.0 {
        let travel = ball.vel.len() * dt;
        ((travel / t.substep_len).ceil() as usize).clamp(1, 8)
    } else {
        1
    };
    if n == 1 {
        step_flight(ball, dt, t);
        ground_contact(ball, dt, t);
    } else {
        let sub_dt = dt / n as f32;
        for _ in 0..n {
            step_flight(ball, sub_dt, t);
            ground_contact(ball, sub_dt, t);
        }
    }
    roll_visual(ball, dt);
}

/// 关闭无旋扰动与子步的确定性副本，用于求解/预测。
fn deterministic(t: &BallTuning) -> BallTuning {
    let mut d = *t;
    d.knuckle_accel = 0.0;
    d
}

/// 以球当前位置/速度/旋转构造一个干净的自由球副本（无归属、无历史）。
pub fn free_ball_at(pos: Vec3, vel: Vec3, spin: Vec3) -> Ball {
    Ball {
        pos,
        vel,
        spin,
        ..Default::default()
    }
}

/// 沿自由飞行轨迹前进，直到越过 x = `plane_x` 平面，返回 (交点, 用时)。
fn trace_to_plane(from: Vec3, vel: Vec3, spin: Vec3, plane_x: f32, t: &BallTuning) -> (Vec3, f32) {
    let dt = STEP_DT;
    let mut b = free_ball_at(from, vel, spin);
    let sign = if plane_x >= from.x { 1.0 } else { -1.0 };
    let mut elapsed = 0.0f32;
    for _ in 0..360 {
        let prev = b.pos;
        step_ball_free(&mut b, dt, t);
        elapsed += dt;
        if (b.pos.x - plane_x) * sign >= 0.0 {
            let denom = b.pos.x - prev.x;
            let f = if denom.abs() > 1e-6 {
                ((plane_x - prev.x) / denom).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let cross = prev.add(b.pos.sub(prev).scale(f));
            return (cross, (elapsed - dt + f * dt).max(dt * 0.25));
        }
        if b.pos.y <= BALL_RADIUS + 0.002 && b.vel.y == 0.0 && b.vel.xz_len() < 0.25 {
            break;
        }
    }
    (b.pos, elapsed.max(dt))
}

/// 带旋转与阻力危机的瞄准求解：给定出手点、目标点与水平初速，迭代修正 `vy` 与侧向速度，
/// 使球飞抵 `target.x` 平面时落在 `(target.y, target.z)` 附近。
///
/// 初值与旧版闭式公式一致（`t = 水平距离 / speed`，忽略空气与旋转），
/// 之后用与真实飞行完全相同的积分内核修正 3 轮，因此瞄准点即落点。
pub fn solve_shot_velocity(from: Vec3, target: Vec3, speed: f32, spin: Vec3, t: &BallTuning) -> Vec3 {
    let tuning = deterministic(t);
    let dx = target.x - from.x;
    let dz = target.z - from.z;
    let dist = (dx * dx + dz * dz).sqrt().max(0.5);
    let dirx = dx / dist;
    let dirz = dz / dist;
    let t_guess = (dist / speed.max(1.0)).max(0.12);
    let mut vy = (target.y - from.y + 0.5 * tuning.gravity * t_guess * t_guess) / t_guess;
    let vx = dirx * speed;
    let mut vz = dirz * speed;

    for _ in 0..3 {
        let (end, tt) = trace_to_plane(from, Vec3::new(vx, vy, vz), spin, target.x, &tuning);
        if tt <= 0.02 || !end.is_finite() {
            break;
        }
        let ey = target.y - end.y;
        let ez = target.z - end.z;
        vy += ey / tt;
        vz += ez / tt;
        if ey.abs() < 0.01 && ez.abs() < 0.01 {
            break;
        }
    }
    Vec3::new(vx, vy.clamp(0.4, 15.5), vz)
}

/// 预测从当前位置出手、给定初速与旋转的球首个落地点（y 回到球底）与用时。
/// 目前主要供物理单测与后续落点提示使用。
#[allow(dead_code)]
pub fn predict_landing(from: Vec3, vel: Vec3, spin: Vec3, t: &BallTuning) -> (Vec3, f32) {
    let tuning = deterministic(t);
    let dt = STEP_DT;
    let mut b = free_ball_at(from, vel, spin);
    let mut elapsed = 0.0f32;
    let mut had_air = from.y > BALL_RADIUS + 0.01;
    for _ in 0..360 {
        let prev_y = b.pos.y;
        step_flight(&mut b, dt, &tuning);
        elapsed += dt;
        if b.pos.y > BALL_RADIUS + 0.02 {
            had_air = true;
        }
        if had_air && b.pos.y <= BALL_RADIUS && b.vel.y < 0.0 {
            let denom = (prev_y - b.pos.y).abs().max(1e-5);
            let f = ((prev_y - BALL_RADIUS) / denom).clamp(0.0, 1.0);
            let land = Vec3::new(
                b.pos.x - b.vel.x * dt * (1.0 - f),
                BALL_RADIUS,
                b.pos.z - b.vel.z * dt * (1.0 - f),
            );
            return (land, (elapsed - dt + f * dt).max(dt * 0.25));
        }
    }
    (b.pos, elapsed)
}

/// 反推高球水平初速：给定落点水平距离与竖直初速，二分求解使球在该距离附近落地。
pub fn air_pass_vh_for(dist: f32, vy0: f32, t: &BallTuning) -> f32 {
    let tuning = deterministic(t);
    let dt = STEP_DT;
    let mut lo = 4.0f32;
    let mut hi = 48.0f32;
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        let mut b = free_ball_at(Vec3::new(0.0, BALL_RADIUS, 0.0), Vec3::new(mid, vy0, 0.0), Vec3::ZERO);
        let mut land = None;
        for _ in 0..360 {
            step_flight(&mut b, dt, &tuning);
            if b.pos.y <= BALL_RADIUS && b.vel.y < 0.0 {
                land = Some(b.pos.x);
                break;
            }
        }
        if land.map_or(false, |lx| lx >= dist) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// 反推带空气阻力的高球初速（给定出球仰角），返回 (水平初速, 竖直初速)。
///
/// `spin` 参与飞行积分（回旋球的马格努斯升力会改变落点），二分求解会把旋转一并算进去。
pub fn lofted_pass_velocity_for(dist: f32, angle_deg: f32, spin: Vec3, t: &BallTuning) -> (f32, f32) {
    let tuning = deterministic(t);
    let dt = STEP_DT;
    let th = angle_deg.to_radians();
    let (sin_t, cos_t) = (th.sin(), th.cos());
    let land_x = |v: f32| -> f32 {
        let mut b = free_ball_at(
            Vec3::new(0.0, BALL_RADIUS, 0.0),
            Vec3::new(v * cos_t, v * sin_t, 0.0),
            spin,
        );
        for _ in 0..480 {
            step_flight(&mut b, dt, &tuning);
            if b.pos.y <= BALL_RADIUS && b.vel.y < 0.0 {
                return b.pos.x;
            }
        }
        b.pos.x
    };
    let mut lo = 6.0f32;
    let mut hi = 64.0f32;
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if land_x(mid) >= dist {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let v = 0.5 * (lo + hi);
    (v * cos_t, v * sin_t)
}

/// 反推地滚短传初速：给定目标距离与期望到达球速，二分求解与真实积分一致的初速。
pub fn ground_pass_v0_for(dist: f32, arrive_v: f32, t: &BallTuning) -> f32 {
    let tuning = deterministic(t);
    let dt = STEP_DT;
    let mut lo = 1.0f32;
    let mut hi = 64.0f32;
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        let mut b = free_ball_at(Vec3::new(0.0, BALL_RADIUS, 0.0), Vec3::new(mid, 0.35, 0.0), Vec3::ZERO);
        let mut ok = false;
        for _ in 0..480 {
            step_ball_free(&mut b, dt, &tuning);
            if b.pos.x >= dist {
                ok = b.vel.x.abs() >= arrive_v;
                break;
            }
            if b.vel.x.abs() < 0.03 {
                break;
            }
        }
        if ok {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 旧版 `sim.rs` 的飞行/弹跳/滚动循环逐行复刻，用来自动验证 `legacy()` 未改变手感。
    fn legacy_reference(pos: Vec3, vel: Vec3, spin: Vec3, frames: usize) -> (Vec3, Vec3, Vec3) {
        let dt = 1.0 / 60.0;
        let (mut p, mut v, mut w) = (pos, vel, spin);
        for _ in 0..frames {
            let speed = v.len();
            let drag = (-0.016 * speed * dt).max(-0.45);
            v = v.add(v.scale(drag));
            let magnus = w.cross(v).scale(0.032 * dt);
            v = v.add(magnus);
            v.y -= GRAVITY * dt;
            w = w.scale((-dt * 0.72).exp());
            p = p.add(v.scale(dt));
            if p.y < BALL_RADIUS {
                p.y = BALL_RADIUS;
                if v.y < -1.1 {
                    v.y = -v.y * 0.58;
                    v.x *= 0.90;
                    v.z *= 0.90;
                } else {
                    v.y = 0.0;
                    let fric = (-dt * 0.72).exp();
                    v.x *= fric;
                    v.z *= fric;
                    let hs = v.xz_len();
                    if hs > 0.01 {
                        let decel = (hs - 0.45 * dt).max(0.0) / hs;
                        v.x *= decel;
                        v.z *= decel;
                    }
                }
            }
        }
        (p, v, w)
    }

    #[test]
    fn legacy_tuning_matches_old_step_bit_for_bit() {
        let t = BallTuning::legacy();
        let start = Vec3::new(0.0, 1.5, 0.0);
        let vel = Vec3::new(24.0, 6.0, -3.0);
        let spin = Vec3::new(0.0, 9.0, 0.0);
        let (rp, rv, rw) = legacy_reference(start, vel, spin, 150);
        let mut b = free_ball_at(start, vel, spin);
        for _ in 0..150 {
            step_ball_free(&mut b, 1.0 / 60.0, &t);
        }
        assert!((b.pos.x - rp.x).abs() < 1e-4, "x {} vs {}", b.pos.x, rp.x);
        assert!((b.pos.y - rp.y).abs() < 1e-4, "y {} vs {}", b.pos.y, rp.y);
        assert!((b.pos.z - rp.z).abs() < 1e-4, "z {} vs {}", b.pos.z, rp.z);
        assert!((b.vel.x - rv.x).abs() < 1e-4);
        assert!((b.vel.y - rv.y).abs() < 1e-4);
        assert!((b.vel.z - rv.z).abs() < 1e-4);
        assert!((b.spin.y - rw.y).abs() < 1e-4);
    }

    #[test]
    fn drag_crisis_changes_drag_by_speed_region() {
        let legacy = BallTuning::legacy();
        let v2 = BallTuning::v2();
        // 超临界（高速）阻力系数更低 → 射门出手更"冲"
        assert!(drag_coeff(32.0, &v2) < drag_coeff(32.0, &legacy));
        // 亚临界（低速）阻力系数更高 → 减速穿越临界区后被额外拖慢、下坠
        assert!(drag_coeff(15.0, &v2) > drag_coeff(15.0, &legacy));
        assert!(drag_coeff(32.0, &v2) < drag_coeff(15.0, &v2));

        // 整条轨迹上确实产生可测量的差异（不是数值噪声）
        let launch = (Vec3::new(0.0, BALL_RADIUS, 0.0), Vec3::new(36.0, 9.0, 0.0));
        let run = |t: &BallTuning| -> (f32, f32) {
            let mut b = free_ball_at(launch.0, launch.1, Vec3::ZERO);
            let mut bounce_x = None;
            for _ in 0..200 {
                let prev_y = b.pos.y;
                step_ball_free(&mut b, STEP_DT, t);
                if prev_y > BALL_RADIUS + 0.01 && b.pos.y <= BALL_RADIUS + 0.04 && bounce_x.is_none() {
                    bounce_x = Some(b.pos.x);
                }
            }
            (bounce_x.unwrap_or(b.pos.x), b.pos.x)
        };
        let (bounce_legacy, rest_legacy) = run(&legacy);
        let (bounce_v2, rest_v2) = run(&v2);
        assert!(
            (bounce_v2 - bounce_legacy).abs() > 0.5 || (rest_v2 - rest_legacy).abs() > 0.5,
            "阻力危机应明显改变弹道: legacy bounce={bounce_legacy:.2} rest={rest_legacy:.2}; v2 bounce={bounce_v2:.2} rest={rest_v2:.2}"
        );
    }

    #[test]
    fn knuckleball_wobbles_only_when_spin_is_low() {
        let t = BallTuning::v2();
        let run = |spin_y: f32, seed: u32| -> Vec3 {
            let mut b = free_ball_at(Vec3::new(0.0, BALL_RADIUS, 0.0), Vec3::new(30.0, 6.0, 0.0), Vec3::new(0.0, spin_y, 0.0));
            b.knuckle_seed = seed;
            for _ in 0..75 {
                step_ball_free(&mut b, STEP_DT, &t);
            }
            b.pos
        };
        let low_a = run(0.5, 11);
        let low_b = run(0.5, 9999);
        assert!(
            (low_a.z - low_b.z).abs() > 0.05,
            "低旋高速球应随种子产生不同侧向漂移: {} vs {}",
            low_a.z,
            low_b.z
        );
        let high_a = run(12.0, 11);
        let high_b = run(12.0, 9999);
        assert!((high_a.z - high_b.z).abs() < 1e-4, "高旋球不应触发无旋扰动");
        // 无旋扰动应是"摆"而不是单向大弧线：横向偏移量级有限
        assert!(low_a.z.abs() < 2.5, "无旋扰动幅度过大: {}", low_a.z);
    }

    #[test]
    fn spin_aim_solver_hits_target_with_magnus() {
        let t = BallTuning::v2();
        let start = Vec3::new(14.0, BALL_RADIUS, 1.0);
        let target = Vec3::new(41.5, 1.4, 3.1);
        let spin = Vec3::new(0.0, 14.0, 0.0);
        let vel = solve_shot_velocity(start, target, 31.0, spin, &t);
        let (end, tt) = trace_to_plane(start, vel, spin, target.x, &t);
        assert!(tt > 0.3 && tt < 2.5, "飞行时间异常: {tt}");
        assert!((end.z - target.z).abs() < 0.25, "横向落点误差过大: end.z={} target={}", end.z, target.z);
        assert!((end.y - target.y).abs() < 0.25, "纵向落点误差过大: end.y={} target={}", end.y, target.y);

        // 同一初速若按无旋闭式解直接踢，必然偏离目标（证明求解器的必要性）
        let naive_t = (41.5f32 - start.x) / 31.0;
        let naive_vy = (target.y - start.y + 0.5 * t.gravity * naive_t * naive_t) / naive_t;
        let (naive_end, _) = trace_to_plane(start, Vec3::new(31.0, naive_vy, 0.0), spin, target.x, &t);
        assert!(
            (naive_end.z - target.z).abs() > 0.6,
            "旧无旋闭式解应明显偏离旋转球目标: {} vs {}",
            naive_end.z,
            target.z
        );
    }

    #[test]
    fn predict_landing_matches_actual_free_flight() {
        let t = BallTuning::v2();
        let start = Vec3::new(0.0, BALL_RADIUS, 0.0);
        let vel = Vec3::new(21.0, 7.5, 2.0);
        let spin = Vec3::new(0.0, 6.0, 0.0);
        let (pred, pt) = predict_landing(start, vel, spin, &t);
        let mut b = free_ball_at(start, vel, spin);
        let mut actual = b.pos;
        for _ in 0..360 {
            let prev_y = b.pos.y;
            let prev = b.pos;
            step_flight(&mut b, STEP_DT, &t);
            if prev_y > BALL_RADIUS && b.pos.y <= BALL_RADIUS {
                let f = ((prev_y - BALL_RADIUS) / (prev_y - b.pos.y).abs().max(1e-5)).clamp(0.0, 1.0);
                actual = prev.add(b.pos.sub(prev).scale(f));
                break;
            }
        }
        assert!(b.pos.y <= BALL_RADIUS + 0.05);
        assert!(
            pred.dist_xz(actual) < 0.35,
            "预测落点应贴近真实自由飞行: pred={:?} actual={:?}",
            pred,
            actual
        );
        assert!(pt > 0.5 && pt < 4.0, "预测用时异常: {pt}");
    }

    #[test]
    fn pass_distance_solvers_stay_close_to_target() {
        let t = BallTuning::v2();
        // 高球：给定 vy 反推水平初速，落点应≈目标
        for dist in [18.0f32, 36.0, 50.0] {
            let vy = 7.0 + dist * 0.09;
            let vh = air_pass_vh_for(dist, vy, &t);
            let (land, _) = predict_landing(Vec3::new(0.0, BALL_RADIUS, 0.0), Vec3::new(vh, vy, 0.0), Vec3::ZERO, &t);
            assert!((land.x - dist).abs() < 1.5, "高球反推落点偏差: dist={dist} land={}", land.x);
        }
        // 地滚：给定距离与到达速度反推初速，滚到 dist 处应仍有速度
        for dist in [8.0f32, 18.0, 32.0] {
            let v0 = ground_pass_v0_for(dist, 4.0, &t);
            let mut b = free_ball_at(Vec3::new(0.0, BALL_RADIUS, 0.0), Vec3::new(v0, 0.35, 0.0), Vec3::ZERO);
            let mut hit = false;
            for _ in 0..480 {
                step_ball_free(&mut b, STEP_DT, &t);
                if b.pos.x >= dist {
                    hit = true;
                    break;
                }
            }
            assert!(hit, "地滚反推未能到达目标距离: dist={dist} v0={v0}");
        }
    }
    #[test]
    fn bounce_friction_couples_translation_and_spin() {
        // 旧模型（bounce_friction_mu = 0）：切向只乘 0.90，不产生自转
        let legacy = BallTuning::legacy();
        let mut a = free_ball_at(
            Vec3::new(0.0, BALL_RADIUS - 0.02, 0.0),
            Vec3::new(10.0, -4.0, 0.0),
            Vec3::ZERO,
        );
        ground_contact(&mut a, STEP_DT, &legacy);
        assert!((a.vel.x - 9.0).abs() < 1e-4, "旧模型切向应保持 ×0.90: {}", a.vel.x);
        assert!(a.vel.y > 0.0);
        assert!(a.spin.len() < 1e-6, "旧模型不应产生自转");

        // 新模型：摩擦冲量同时削减滑移平动并产生前滚自转（ω_z < 0）
        let v2 = BallTuning::v2();
        let mut b = free_ball_at(
            Vec3::new(0.0, BALL_RADIUS - 0.02, 0.0),
            Vec3::new(10.0, -4.0, 0.0),
            Vec3::ZERO,
        );
        ground_contact(&mut b, STEP_DT, &v2);
        assert!(b.vel.y > 0.0, "仍应弹起");
        assert!(b.vel.x < 9.0, "切向摩擦应比旧模型减速更多: vx={}", b.vel.x);
        assert!(b.spin.z < -1.0, "应产生前滚自转 ω_z<0: {:?}", b.spin);
        let u_after = b.vel.x + b.spin.z * BALL_RADIUS;
        assert!(u_after.abs() < 10.0 * 0.6, "接触点滑移应显著减小: 10 → {u_after}");
    }

    #[test]
    fn backspin_slows_bounce_more_than_topspin() {
        let v2 = BallTuning::v2();
        let bounce_vx = |spin_z: f32| -> f32 {
            let mut b = free_ball_at(
                Vec3::new(0.0, BALL_RADIUS - 0.02, 0.0),
                Vec3::new(8.0, -5.0, 0.0),
                Vec3::new(0.0, 0.0, spin_z),
            );
            ground_contact(&mut b, STEP_DT, &v2);
            b.vel.x
        };
        let back = bounce_vx(22.0); // 回旋：接触点向前滑 → 摩擦向后
        let flat = bounce_vx(0.0);
        let top = bounce_vx(-22.0); // 上旋：接触点向后滑 → 摩擦向前
        assert!(back < flat - 0.3, "回旋落地应明显减速: back={back} flat={flat}");
        assert!(top > flat + 0.3, "上旋落地应更前窜: top={top} flat={flat}");
    }

    #[test]
    fn rolling_locks_spin_to_velocity() {
        let v2 = BallTuning::v2();
        let mut b = free_ball_at(
            Vec3::new(0.0, BALL_RADIUS, 0.0),
            Vec3::new(6.0, 0.0, -2.0),
            Vec3::new(1.0, 9.0, -3.0),
        );
        step_ball_free(&mut b, STEP_DT, &v2);
        assert!(b.vel.y.abs() < 1e-4, "滚动时 vy 应为 0");
        assert!(
            (b.spin.z + b.vel.x / BALL_RADIUS).abs() < 1e-3,
            "ω_z 应等于 -v_x/R: spin={:?} vel={:?}",
            b.spin,
            b.vel
        );
        assert!((b.spin.x - b.vel.z / BALL_RADIUS).abs() < 1e-3, "ω_x 应等于 v_z/R");
        assert!(b.spin.y.abs() < 1e-4, "滚动时侧旋应被草皮摩擦清零");
        step_ball_free(&mut b, STEP_DT, &v2);
        assert!((b.spin.z + b.vel.x / BALL_RADIUS).abs() < 1e-3);
        assert!(b.vel.x < 6.0 && b.vel.x > 5.0, "滚动阻力下速度应缓慢下降: {}", b.vel.x);
    }

    #[test]
    fn lofted_pass_with_backspin_lands_on_target() {
        let v2 = BallTuning::v2();
        let spin = Vec3::new(0.0, 0.0, 3.5);
        for dist in [24.0f32, 40.0, 52.0] {
            let (vh, vy) = lofted_pass_velocity_for(dist, 35.0, spin, &v2);
            let mut b = free_ball_at(Vec3::new(0.0, BALL_RADIUS, 0.0), Vec3::new(vh, vy, 0.0), spin);
            let mut land = None;
            for _ in 0..480 {
                step_flight(&mut b, STEP_DT, &v2);
                if b.pos.y <= BALL_RADIUS && b.vel.y < 0.0 {
                    land = Some(b.pos.x);
                    break;
                }
            }
            let lx = land.expect("回旋高球应落地");
            assert!((lx - dist).abs() < 2.0, "带旋高球落点偏差过大: dist={dist} land={lx}");
        }
    }

}
