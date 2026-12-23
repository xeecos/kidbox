//! 纯 Rust 后台 CMA-ES 局内自适应战术参数演化引擎（M4.4，零外部依赖，无 `unsafe`）。
//!
//! 工作流：
//! 1. **热区追踪（`AttackHeatmap`）**：主线程每 12 帧（5Hz）O(1) 零堆分配记录对手近期进攻区域
//!    （3×3 网格 + 边路/中路/纵深 EMA）。
//! 2. **后台微仿真演化（`SepCmaEs`）**：在独立低开销线程上使用可分离 CMA-ES（6 维，种群 8，
//!    `football-core` 无头微推演 96 帧 = 1.6 s）针对热区演化更稳固的 `TeamBlock` 防线与压迫参数。
//! 3. **无锁原子双缓冲（`AtomicAdaptBuffer`）**：演化结果打包进单个 `AtomicU64`（`Release/Acquire`），
//!    主线程每帧单指令读取，绝不阻塞、绝不掉帧、零内存抖动。

use football_core::command::{TacticalAdaptParams, ADAPT_DIM};
use football_core::input::FrameInput;
use football_core::math::Vec3;
use football_core::reward::xt_at;
use football_core::rng::ChaCha8Rng;
use football_core::sim::{
    MatchConfig, MatchPhase, MatchSim, BALL_RADIUS, FIXED_DT, PITCH_HALF_X, PITCH_HALF_Z,
};
use football_core::teams::PlayerRole;
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

pub const CMA_POP_SIZE: usize = 8;
pub const CMA_MU: usize = 4;

/// 零堆分配对手进攻热区追踪器（3 纵深 × 3 宽度通道，攻击方归一化 `(u, v)`）。
#[derive(Clone, Copy, Debug)]
pub struct AttackHeatmap {
    pub grid: [[f32; 3]; 3],
    pub wing_bias: f32,
    pub central_share: f32,
    pub deep_rate: f32,
    pub samples: u32,
}

impl Default for AttackHeatmap {
    fn default() -> Self {
        Self {
            grid: [[0.0; 3]; 3],
            wing_bias: 0.0,
            central_share: 0.33,
            deep_rate: 0.0,
            samples: 0,
        }
    }
}

impl AttackHeatmap {
    /// 记录对手（`opp_team`）在进攻半场（`u > -8 m`）的一次球位采样。
    pub fn record(&mut self, sim: &MatchSim, opp_team: usize) {
        if opp_team >= 2 {
            return;
        }
        let owner_is_opp = sim.ball.owner.map(|o| o / 11 == opp_team).unwrap_or(false);
        let active_opp = owner_is_opp || sim.ball.last_touch_team == opp_team;
        if !active_opp {
            return;
        }
        let atk = sim.attack_dir(opp_team);
        let u = sim.ball.pos.x * atk;
        let v = sim.ball.pos.z * atk;
        if u < -8.0 {
            return;
        }
        self.record_uv(u, v);
    }

    /// 直接以进攻方归一化 `(u, v)` 更新 EMA 热区（便于单测与离线分析）。
    pub fn record_uv(&mut self, u: f32, v: f32) {
        const DECAY: f32 = 0.985;
        for row in &mut self.grid {
            for cell in row {
                *cell *= DECAY;
            }
        }
        let r = if u < 14.0 {
            0
        } else if u < 34.0 {
            1
        } else {
            2
        };
        let c = if v < -11.0 {
            0
        } else if v <= 11.0 {
            1
        } else {
            2
        };
        self.grid[r][c] += 1.0;

        let nv = (v / PITCH_HALF_Z).clamp(-1.0, 1.0);
        let is_center = if c == 1 { 1.0 } else { 0.0 };
        let is_deep = if u >= 30.0 { 1.0 } else { 0.0 };
        let alpha = 0.08;
        self.wing_bias = self.wing_bias * (1.0 - alpha) + nv * alpha;
        self.central_share = self.central_share * (1.0 - alpha) + is_center * alpha;
        self.deep_rate = self.deep_rate * (1.0 - alpha) + is_deep * alpha;
        self.samples = self.samples.saturating_add(1);
    }

    /// 返回当前最热单元格的代表进攻坐标 `(u, v)`。
    pub fn hot_spot_uv(&self) -> (f32, f32) {
        const U_CENTERS: [f32; 3] = [6.0, 24.0, 38.0];
        const V_CENTERS: [f32; 3] = [-21.0, 0.0, 21.0];
        let mut best_r = 1usize;
        let mut best_c = 1usize;
        let mut best_w = -1.0f32;
        for r in 0..3 {
            for c in 0..3 {
                if self.grid[r][c] > best_w {
                    best_w = self.grid[r][c];
                    best_r = r;
                    best_c = c;
                }
            }
        }
        (U_CENTERS[best_r], V_CENTERS[best_c])
    }

    /// 生成面向 HUD 徽标的简洁中文应对标签。
    pub fn summary_tag_zh(&self) -> &'static str {
        if self.deep_rate > 0.45 {
            "防纵深"
        } else if self.wing_bias > 0.25 {
            "封右路"
        } else if self.wing_bias < -0.25 {
            "封左路"
        } else if self.central_share > 0.55 {
            "锁中路"
        } else {
            "稳阵型"
        }
    }
}

/// 纯 Rust 可分离 CMA-ES（`D = 6`, `λ = 8`, `μ = 4`，最大化适应度）。
#[derive(Clone, Debug)]
pub struct SepCmaEs {
    pub mean: [f32; ADAPT_DIM],
    pub sigma: f32,
    pub diag_c: [f32; ADAPT_DIM],
    p_sigma: [f32; ADAPT_DIM],
    p_c: [f32; ADAPT_DIM],
    weights: [f32; CMA_MU],
    mu_eff: f32,
    c_sigma: f32,
    d_sigma: f32,
    c_c: f32,
    c_1: f32,
    c_mu: f32,
    chi_n: f32,
    pub gen: u32,
    pub best_x: [f32; ADAPT_DIM],
    pub best_fitness: f32,
}

impl Default for SepCmaEs {
    fn default() -> Self {
        Self::new(0.32)
    }
}

impl SepCmaEs {
    pub fn new(init_sigma: f32) -> Self {
        let d = ADAPT_DIM as f32;
        let mut weights = [0.0f32; CMA_MU];
        let mut sum_w = 0.0f32;
        for (i, w) in weights.iter_mut().enumerate() {
            *w = ((CMA_MU as f32 + 0.5).ln() - ((i + 1) as f32).ln()).max(0.0);
            sum_w += *w;
        }
        let mut sum_w2 = 0.0f32;
        for w in &mut weights {
            *w /= sum_w.max(1e-6);
            sum_w2 += *w * *w;
        }
        let mu_eff = 1.0 / sum_w2.max(1e-6);
        let c_sigma = (mu_eff + 2.0) / (d + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (d + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / d) / (d + 4.0 + 2.0 * mu_eff / d);
        let c_1 = 2.0 / ((d + 1.3).powi(2) + mu_eff);
        let c_mu = (1.0 - c_1).min(
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((d + 2.0).powi(2) + mu_eff),
        );
        // sep-CMA-ES 加速学习率缩放（对角近似）
        let sep_scale = (d + 2.0) / 3.0;
        let c_1_sep = (c_1 * sep_scale).min(0.4);
        let c_mu_sep = (c_mu * sep_scale).min(1.0 - c_1_sep);
        let chi_n = d.sqrt() * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d));

        Self {
            mean: [0.0; ADAPT_DIM],
            sigma: init_sigma.clamp(0.05, 0.8),
            diag_c: [1.0; ADAPT_DIM],
            p_sigma: [0.0; ADAPT_DIM],
            p_c: [0.0; ADAPT_DIM],
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1: c_1_sep,
            c_mu: c_mu_sep,
            chi_n,
            gen: 0,
            best_x: [0.0; ADAPT_DIM],
            best_fitness: f32::NEG_INFINITY,
        }
    }

    #[inline]
    fn sample_normal(rng: &mut ChaCha8Rng) -> f32 {
        let u1 = rng.f32().clamp(1e-6, 1.0 - 1e-6);
        let u2 = rng.f32();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }

    /// 采样 `λ = 8` 个候选参数向量（钳位至 `[-1, 1]^6`）。
    pub fn ask(&mut self, rng: &mut ChaCha8Rng) -> [[f32; ADAPT_DIM]; CMA_POP_SIZE] {
        let mut pop = [[0.0f32; ADAPT_DIM]; CMA_POP_SIZE];
        for cand in &mut pop {
            for j in 0..ADAPT_DIM {
                let z = Self::sample_normal(rng);
                cand[j] = (self.mean[j] + self.sigma * self.diag_c[j].sqrt() * z).clamp(-1.0, 1.0);
            }
        }
        pop
    }

    /// 根据适应度（越大越好）更新均值、步长与对角协方差。
    pub fn tell(&mut self, candidates: &[[f32; ADAPT_DIM]; CMA_POP_SIZE], fitnesses: &[f32; CMA_POP_SIZE]) {
        let mut order: [usize; CMA_POP_SIZE] = [0, 1, 2, 3, 4, 5, 6, 7];
        order.sort_by(|&a, &b| fitnesses[b].total_cmp(&fitnesses[a]));

        let best_idx = order[0];
        if fitnesses[best_idx].is_finite() && fitnesses[best_idx] > self.best_fitness {
            self.best_fitness = fitnesses[best_idx];
            self.best_x = candidates[best_idx];
        }

        let old_mean = self.mean;
        let mut new_mean = [0.0f32; ADAPT_DIM];
        for (rank, &idx) in order.iter().take(CMA_MU).enumerate() {
            let w = self.weights[rank];
            for j in 0..ADAPT_DIM {
                new_mean[j] += w * candidates[idx][j];
            }
        }
        for j in 0..ADAPT_DIM {
            new_mean[j] = new_mean[j].clamp(-1.0, 1.0);
        }

        let inv_sigma = 1.0 / self.sigma.max(1e-5);
        let mut y_mean = [0.0f32; ADAPT_DIM];
        let mut inv_sqrt_c_y = [0.0f32; ADAPT_DIM];
        for j in 0..ADAPT_DIM {
            y_mean[j] = (new_mean[j] - old_mean[j]) * inv_sigma;
            inv_sqrt_c_y[j] = y_mean[j] / self.diag_c[j].sqrt().max(1e-4);
        }

        let c_s_scale = (self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff).sqrt();
        let mut p_sigma_norm_sq = 0.0f32;
        for j in 0..ADAPT_DIM {
            self.p_sigma[j] = (1.0 - self.c_sigma) * self.p_sigma[j] + c_s_scale * inv_sqrt_c_y[j];
            p_sigma_norm_sq += self.p_sigma[j] * self.p_sigma[j];
        }
        let p_sigma_norm = p_sigma_norm_sq.sqrt();

        self.gen = self.gen.saturating_add(1);
        let gen_f = self.gen as f32;
        let h_thresh = (1.4 + 2.0 / (ADAPT_DIM as f32 + 1.0)) * self.chi_n;
        let denom = (1.0 - (1.0 - self.c_sigma).powf(2.0 * gen_f)).sqrt().max(1e-4);
        let h_sigma = if p_sigma_norm / denom < h_thresh { 1.0 } else { 0.0 };

        let c_c_scale = (self.c_c * (2.0 - self.c_c) * self.mu_eff).sqrt();
        for j in 0..ADAPT_DIM {
            self.p_c[j] = (1.0 - self.c_c) * self.p_c[j] + h_sigma * c_c_scale * y_mean[j];
        }

        let delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c);
        for j in 0..ADAPT_DIM {
            let mut rank_mu = 0.0f32;
            for (rank, &idx) in order.iter().take(CMA_MU).enumerate() {
                let y = (candidates[idx][j] - old_mean[j]) * inv_sigma;
                rank_mu += self.weights[rank] * y * y;
            }
            let c_new = (1.0 - self.c_1 - self.c_mu) * self.diag_c[j]
                + self.c_1 * (self.p_c[j] * self.p_c[j] + delta_h * self.diag_c[j])
                + self.c_mu * rank_mu;
            self.diag_c[j] = c_new.clamp(0.04, 4.0);
        }

        self.sigma = (self.sigma
            * ((self.c_sigma / self.d_sigma) * (p_sigma_norm / self.chi_n - 1.0)).exp())
        .clamp(0.05, 0.8);
        self.mean = new_mean;
    }
}

/// 零 `unsafe`、无锁无等待双缓冲：单指令 `AtomicU64` 原子发布 `(TacticalAdaptParams, generation)`。
#[derive(Debug)]
pub struct AtomicAdaptBuffer {
    bits: AtomicU64,
}

impl Default for AtomicAdaptBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicAdaptBuffer {
    pub const fn new() -> Self {
        Self {
            bits: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn load(&self) -> (TacticalAdaptParams, u16) {
        TacticalAdaptParams::unpack_u64(self.bits.load(Ordering::Acquire))
    }

    #[inline]
    pub fn store(&self, params: TacticalAdaptParams, generation: u16) {
        self.bits.store(params.pack_u64(generation), Ordering::Release);
    }
}

/// CMA-ES 后台演化配置。
#[derive(Clone, Copy, Debug)]
pub struct CmaEsConfig {
    pub enabled: bool,
    pub generations_per_cycle: usize,
    pub eval_frames: u32,
    pub min_samples: u32,
    pub interval_secs: f32,
}

impl Default for CmaEsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            generations_per_cycle: 3,
            eval_frames: 96, // 1.6s @ 60Hz per candidate
            min_samples: 20,
            interval_secs: 24.0,
        }
    }
}

/// 单次自适应演化周期结果摘要。
#[derive(Clone, Copy, Debug)]
pub struct AdaptReport {
    pub generation: u16,
    pub base_fitness: f32,
    pub best_fitness: f32,
    pub elapsed_ms: f32,
    pub params: TacticalAdaptParams,
    pub tag_zh: &'static str,
}

/// 在无头 `football-core` 微推演中针对对手热区评估单个防守参数候选。
pub fn evaluate_candidate(
    params: &TacticalAdaptParams,
    heatmap: &AttackHeatmap,
    defend_team: usize,
    eval_frames: u32,
    seed: u64,
) -> f32 {
    let opp_team = 1 - defend_team;
    let mut cfg = MatchConfig::default();
    cfg.auto_play = true;
    cfg.ai_home = true;
    cfg.fast_headless = true;
    cfg.skip_replays = true;
    cfg.use_chacha_rng = true;
    cfg.match_mins_real = 4.0;

    let mut sim = MatchSim::new_chacha(cfg, seed, 0);
    sim.phase = MatchPhase::Playing;
    sim.adapt_params[defend_team] = params.clamped();

    let (hot_u, hot_v) = heatmap.hot_spot_uv();
    let atk_opp = sim.attack_dir(opp_team);
    let hot_x = (hot_u * atk_opp).clamp(-PITCH_HALF_X + 10.0, PITCH_HALF_X - 10.0);
    let hot_z = (hot_v * atk_opp).clamp(-PITCH_HALF_Z + 4.0, PITCH_HALF_Z - 4.0);
    let hot_world = Vec3::new(hot_x, 0.0, hot_z);

    // 将球交给对手最靠近热区的外场球员，逼真测试防线针对性
    let opp_base = opp_team * 11;
    let mut carrier = opp_base + 7;
    let mut best_d = f32::MAX;
    for s in 1..11 {
        let idx = opp_base + s;
        if sim.players[idx].is_available() && sim.players[idx].role != PlayerRole::Gk {
            let d = sim.players[idx].pos.dist_xz(hot_world);
            if d < best_d {
                best_d = d;
                carrier = idx;
            }
        }
    }
    sim.players[carrier].pos = hot_world;
    sim.players[carrier].vel = Vec3::ZERO;
    sim.ball.pos = Vec3::new(hot_x, BALL_RADIUS, hot_z);
    sim.ball.vel = Vec3::ZERO;
    sim.ball.owner = Some(carrier);
    sim.ball.last_touch_team = opp_team;
    sim.ball.last_touch_player = Some(carrier);

    let start_score_opp = sim.score[opp_team];
    let start_shots_opp = sim.stats[opp_team].shots;
    let mut recovered_ticks = 0u32;
    let mut max_opp_xt = 0.0f32;
    let empty = FrameInput::default();
    let frames = eval_frames.max(12);

    for _ in 0..frames {
        sim.step(FIXED_DT, &empty);
        if sim.ball.owner.map(|o| o / 11) == Some(defend_team) {
            recovered_ticks += 1;
        }
        let bx_u = sim.ball.pos.x * atk_opp;
        let bz_v = sim.ball.pos.z * atk_opp;
        let cur_xt = xt_at(bx_u, bz_v);
        if cur_xt > max_opp_xt {
            max_opp_xt = cur_xt;
        }
    }

    let goals_conceded = sim.score[opp_team].saturating_sub(start_score_opp) as f32;
    let shots_conceded = sim.stats[opp_team].shots.saturating_sub(start_shots_opp) as f32;
    let recovery_frac = recovered_ticks as f32 / frames as f32;
    let end_opp_xt = xt_at(sim.ball.pos.x * atk_opp, sim.ball.pos.z * atk_opp);
    let u = params.to_unit();
    let l2_sq: f32 = u.iter().map(|v| v * v).sum();

    -8.0 * goals_conceded - 1.6 * shots_conceded + 0.9 * recovery_frac
        - 1.5 * max_opp_xt - 0.8 * end_opp_xt - 0.06 * l2_sq
}

fn run_evolution_cycle(
    optimizer: &mut SepCmaEs,
    heatmap: AttackHeatmap,
    defend_team: usize,
    cfg: CmaEsConfig,
    base_seed: u64,
    prev_gen: u16,
    shared: &AtomicAdaptBuffer,
) -> AdaptReport {
    let t0 = Instant::now();
    let eval_seed = base_seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let base_fitness = evaluate_candidate(
        &TacticalAdaptParams::default(),
        &heatmap,
        defend_team,
        cfg.eval_frames,
        eval_seed,
    );
    let mut best_fit = base_fitness;
    let mut best_params = TacticalAdaptParams::default();
    let mut improved = false;

    let mut rng = ChaCha8Rng::from_seed_stream(base_seed, 0xC14A_E501);
    for _ in 0..cfg.generations_per_cycle.max(1) {
        let cands = optimizer.ask(&mut rng);
        let mut fits = [0.0f32; CMA_POP_SIZE];
        for k in 0..CMA_POP_SIZE {
            let p = TacticalAdaptParams::from_unit(&cands[k]);
            let f = evaluate_candidate(&p, &heatmap, defend_team, cfg.eval_frames, eval_seed);
            fits[k] = f;
            if f.is_finite() && f > best_fit + 1e-4 {
                best_fit = f;
                best_params = p;
                improved = true;
            }
        }
        optimizer.tell(&cands, &fits);
    }

    let next_gen = if improved {
        let g = prev_gen.saturating_add(1);
        shared.store(best_params, g);
        g
    } else {
        prev_gen
    };

    AdaptReport {
        generation: next_gen,
        base_fitness,
        best_fitness: best_fit,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        params: if improved {
            best_params
        } else {
            shared.load().0
        },
        tag_zh: heatmap.summary_tag_zh(),
    }
}

/// 局内自适应战术管理器（主线程 O(1) 采样与无锁读取，后台线程运行 CMA-ES）。
pub struct AdaptiveTacticsEngine {
    shared: Arc<AtomicAdaptBuffer>,
    busy: Arc<AtomicBool>,
    optimizer: Arc<Mutex<SepCmaEs>>,
    pub heatmap: AttackHeatmap,
    report_rx: Option<Receiver<AdaptReport>>,
    pub last_report: Option<AdaptReport>,
    pub cfg: CmaEsConfig,
    pub defend_team: usize,
    sample_ticks: u32,
    elapsed_since_evolve: f32,
    seed_counter: u64,
}

impl AdaptiveTacticsEngine {
    pub fn new(defend_team: usize, cfg: CmaEsConfig) -> Self {
        Self {
            shared: Arc::new(AtomicAdaptBuffer::new()),
            busy: Arc::new(AtomicBool::new(false)),
            optimizer: Arc::new(Mutex::new(SepCmaEs::default())),
            heatmap: AttackHeatmap::default(),
            report_rx: None,
            last_report: None,
            cfg,
            defend_team: defend_team.min(1),
            sample_ticks: 0,
            elapsed_since_evolve: 0.0,
            seed_counter: 1,
        }
    }

    /// 新比赛/重置时清空热区与自适应参数（零分配）。
    pub fn reset(&mut self) {
        self.heatmap = AttackHeatmap::default();
        self.sample_ticks = 0;
        self.elapsed_since_evolve = 0.0;
        self.last_report = None;
        self.report_rx = None;
        self.shared.store(TacticalAdaptParams::default(), 0);
        if let Ok(mut opt) = self.optimizer.lock() {
            *opt = SepCmaEs::default();
        }
    }

    /// 每 12 帧（5Hz）O(1) 采样对手进攻热区。
    pub fn observe_frame(&mut self, sim: &MatchSim, dt: f32) {
        if !self.cfg.enabled || sim.phase != MatchPhase::Playing {
            return;
        }
        self.elapsed_since_evolve += dt.max(0.0);
        self.sample_ticks += 1;
        if self.sample_ticks >= 12 {
            self.sample_ticks = 0;
            self.heatmap.record(sim, 1 - self.defend_team);
        }
    }

    #[inline]
    pub fn current_params(&self) -> TacticalAdaptParams {
        self.shared.load().0
    }

    #[inline]
    pub fn generation(&self) -> u16 {
        self.shared.load().1
    }

    #[inline]
    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// 到达触发间隔且后台空闲时异步启动 CMA-ES 演化（永不阻塞渲染线程）。
    pub fn maybe_trigger_evolve(&mut self, sim: &MatchSim) {
        if !self.cfg.enabled
            || sim.phase != MatchPhase::Playing
            || self.heatmap.samples < self.cfg.min_samples
            || self.elapsed_since_evolve < self.cfg.interval_secs
        {
            return;
        }
        if self
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        self.elapsed_since_evolve = 0.0;
        let base_seed = self.seed_counter;
        self.seed_counter = self.seed_counter.wrapping_add(1);
        let prev_gen = self.shared.load().1;
        let heatmap = self.heatmap;
        let defend_team = self.defend_team;
        let cfg = self.cfg;
        let shared = Arc::clone(&self.shared);
        let busy = Arc::clone(&self.busy);
        let optimizer = Arc::clone(&self.optimizer);
        let (tx, rx) = mpsc::channel();
        self.report_rx = Some(rx);

        thread::spawn(move || {
            let rep = if let Ok(mut opt) = optimizer.lock() {
                Some(run_evolution_cycle(
                    &mut opt,
                    heatmap,
                    defend_team,
                    cfg,
                    base_seed,
                    prev_gen,
                    &shared,
                ))
            } else {
                None
            };
            busy.store(false, Ordering::Release);
            if let Some(r) = rep {
                let _ = tx.send(r);
            }
        });
    }

    /// 同步执行一次演化（供单测与 `--headless --cmaes` 确定性验证使用）。
    pub fn evolve_sync(&mut self) -> Option<AdaptReport> {
        if !self.cfg.enabled || self.heatmap.samples < self.cfg.min_samples {
            return None;
        }
        self.elapsed_since_evolve = 0.0;
        let base_seed = self.seed_counter;
        self.seed_counter = self.seed_counter.wrapping_add(1);
        let prev_gen = self.shared.load().1;
        let mut opt = self.optimizer.lock().ok()?;
        let rep = run_evolution_cycle(
            &mut opt,
            self.heatmap,
            self.defend_team,
            self.cfg,
            base_seed,
            prev_gen,
            &self.shared,
        );
        self.last_report = Some(rep);
        Some(rep)
    }

    /// 非阻塞轮询后台演化报告。
    pub fn poll_report(&mut self) -> Option<AdaptReport> {
        let rep = match &self.report_rx {
            Some(rx) => match rx.try_recv() {
                Ok(r) => r,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.report_rx = None;
                    return None;
                }
            },
            None => return None,
        };
        self.report_rx = None;
        self.last_report = Some(rep);
        Some(rep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sep_cmaes_minimizes_shifted_6d_ellipsoid() {
        let target = [0.45f32, -0.35, 0.25, -0.50, 0.30, -0.20];
        let scales = [1.0f32, 2.0, 3.0, 4.0, 2.5, 1.5];
        let eval = |x: &[f32; ADAPT_DIM]| -> f32 {
            let mut s = 0.0f32;
            for j in 0..ADAPT_DIM {
                let d = x[j] - target[j];
                s += scales[j] * d * d;
            }
            -s
        };
        let init_err = -eval(&[0.0; ADAPT_DIM]);
        let mut opt = SepCmaEs::new(0.35);
        let mut rng = ChaCha8Rng::from_seed_stream(20261223, 7);
        for _ in 0..60 {
            let cands = opt.ask(&mut rng);
            let mut fits = [0.0f32; CMA_POP_SIZE];
            for k in 0..CMA_POP_SIZE {
                fits[k] = eval(&cands[k]);
            }
            opt.tell(&cands, &fits);
        }
        let final_err = -opt.best_fitness;
        assert!(
            final_err < init_err * 0.05,
            "CMA-ES should reduce 6D ellipsoid error by >95%: init={init_err:.4}, final={final_err:.4}"
        );
    }

    #[test]
    fn heatmap_tracks_wing_and_central_attack_bias() {
        let mut hm_right = AttackHeatmap::default();
        for _ in 0..30 {
            hm_right.record_uv(24.0, 22.0);
        }
        assert!(hm_right.wing_bias > 0.25);
        assert_eq!(hm_right.summary_tag_zh(), "封右路");
        assert!(hm_right.hot_spot_uv().1 > 10.0);

        let mut hm_center = AttackHeatmap::default();
        for _ in 0..30 {
            hm_center.record_uv(20.0, 0.0);
        }
        assert!(hm_center.central_share > 0.55);
        assert_eq!(hm_center.summary_tag_zh(), "锁中路");
    }

    #[test]
    fn atomic_adapt_buffer_wait_free_concurrent_read_write() {
        let buf = Arc::new(AtomicAdaptBuffer::new());
        let wbuf = Arc::clone(&buf);
        let writer = thread::spawn(move || {
            for g in 1u16..=500 {
                let p = TacticalAdaptParams {
                    def_line_offset_m: ((g % 16) as f32) - 8.0,
                    compactness_offset_m: 0.0,
                    width_bias: 0.1,
                    flank_shift_z: 2.0,
                    press_radius_offset_m: 1.0,
                    slider_press_bias: 0.1,
                };
                wbuf.store(p, g);
            }
        });
        let mut last_gen = 0u16;
        for _ in 0..500 {
            let (p, g) = buf.load();
            assert!(g >= last_gen);
            last_gen = g;
            assert!(p.def_line_offset_m.is_finite() && p.def_line_offset_m.abs() <= 8.0);
        }
        writer.join().unwrap();
        assert_eq!(buf.load().1, 500);
    }

    #[test]
    fn adaptive_engine_evolve_sync_runs_headless_and_publishes_finite_params() {
        let mut cfg = CmaEsConfig::default();
        cfg.generations_per_cycle = 2;
        cfg.eval_frames = 48;
        cfg.min_samples = 10;
        let mut engine = AdaptiveTacticsEngine::new(1, cfg);
        for _ in 0..15 {
            engine.heatmap.record_uv(26.0, 20.0);
        }
        let rep = engine.evolve_sync().expect("should produce adapt report");
        assert!(rep.base_fitness.is_finite() && rep.best_fitness.is_finite());
        assert!(rep.elapsed_ms < 1500.0, "evolve_sync too slow: {:.1} ms", rep.elapsed_ms);
        assert_eq!(rep.tag_zh, "封右路");
        let cur = engine.current_params();
        assert!(cur.def_line_offset_m.is_finite() && cur.flank_shift_z.is_finite());
    }
}
