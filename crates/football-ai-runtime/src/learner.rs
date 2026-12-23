//! 纯 Rust 端侧局间自学习进化引擎（零外部依赖，无 C++，RK3528 通用）。
//!
//! 工作流：
//! 1. 比赛进行中：`ExperienceCollector` 在每次 10Hz 决策时记录活跃外场球员的
//!    `(h2, action_mask, action, old_log_prob)`，并用 `football_core::reward` 计算真实
//!    PBRS + xG + 进球奖励（零堆分配、零卡顿）。
//! 2. 比赛终场（或返回主菜单时）：后台低优先级线程运行 `evolve_from_match`，
//!    只对 4 个轻量输出头（3,870 参数）做多轮带 PPO Clip + L2 锚定 + 漂移限幅 + 熵正则
//!    的解析策略梯度上升。
//! 3. 安全门禁：校验权重有限、平均熵 > 0.30、且 120 帧（2s）无头冒烟比赛零 NaN/Inf。
//! 4. 通过门禁后原子写入 `evolved.kbm`（写 `.tmp` 后 `rename`）并在 `evolution.log` 追加一行记录；
//!    主线程非阻塞轮询结果后热替换，绝不掉帧。

use crate::controller::AgentTrace;
use crate::nn::{log_softmax_probs, ActorNet};
use football_core::action_exec::{FLAG_SPRINT, NUM_ACTION_KINDS};
use football_core::input::FrameInput;
use football_core::reward::{compute_step_rewards, RewardConfig, RewardSnapshot};
use football_core::sim::{MatchConfig, MatchPhase, MatchSim, FIXED_DT};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MASKED_LOGIT: f32 = -1e9;
const MIN_SAFE_ENTROPY: f32 = 0.30;

#[derive(Clone, Copy, Debug)]
pub struct Transition {
    pub h2: [f32; 128],
    pub action_mask: [u8; NUM_ACTION_KINDS],
    pub action: [u8; 4],
    pub old_log_prob: f32,
    pub reward: f32,
    pub team: u8,
    pub player_idx: u8,
    pub done: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct OnlineLearnConfig {
    pub gamma: f32,
    pub ppo_epochs: usize,
    pub lr: f32,
    pub clip_eps: f32,
    pub ent_coef: f32,
    pub anchor_l2: f32,
    pub max_weight_drift: f32,
    pub max_grad_norm: f32,
    pub min_transitions: usize,
    pub max_buffer: usize,
    pub sample_temp: f32,
}

impl Default for OnlineLearnConfig {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            ppo_epochs: 4,
            lr: 6.0e-3,
            clip_eps: 0.15,
            ent_coef: 0.003,
            anchor_l2: 0.005,
            max_weight_drift: 0.45,
            max_grad_norm: 1.5,
            min_transitions: 120,
            max_buffer: 8192,
            sample_temp: 0.45,
        }
    }
}

/// 单场比赛经验采集器（预分配环形上限，避免长时间比赛内存增长）。
pub struct ExperienceCollector {
    max_buffer: usize,
    buf: Vec<Transition>,
    pending_range: Vec<(usize /* buf idx */, usize /* player idx */)>,
    prev_snap: Option<RewardSnapshot>,
    reward_cfg: RewardConfig,
}

impl ExperienceCollector {
    pub fn new(max_buffer: usize) -> Self {
        let reward_cfg = RewardConfig {
            gamma: 0.99,
            shaping_scale: 1.0,
            team_spirit: 0.50,
            ..RewardConfig::default()
        };
        Self {
            max_buffer: max_buffer.max(64),
            buf: Vec::with_capacity(max_buffer.min(4096)),
            pending_range: Vec::with_capacity(22),
            prev_snap: None,
            reward_cfg,
        }
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.pending_range.clear();
        self.prev_snap = None;
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// 在每次决策步调用：先结算上一决策步的真实奖励，再记录本步活跃轨迹。
    pub fn record_step(&mut self, sim: &MatchSim, traces: &[AgentTrace]) {
        if let Some(prev) = self.prev_snap.take() {
            let rewards = compute_step_rewards(&prev, sim, &self.reward_cfg);
            let scored = sim.score != prev.score;
            for &(bi, pi) in &self.pending_range {
                if bi < self.buf.len() && pi < 22 {
                    self.buf[bi].reward = rewards[pi];
                    if scored {
                        self.buf[bi].done = true;
                    }
                }
            }
            self.pending_range.clear();
        }

        if traces.is_empty() {
            self.prev_snap = Some(RewardSnapshot::capture(sim));
            return;
        }

        let snap = RewardSnapshot::capture(sim);
        if self.buf.len() + traces.len() > self.max_buffer {
            let drop_n = (self.buf.len() / 4).max(traces.len()).min(self.buf.len());
            self.buf.drain(..drop_n);
        }
        let remaining = self.max_buffer.saturating_sub(self.buf.len());
        if remaining == 0 {
            self.prev_snap = Some(snap);
            return;
        }
        for tr in traces.iter().take(remaining) {
            let bi = self.buf.len();
            self.buf.push(Transition {
                h2: tr.h2,
                action_mask: tr.action_mask,
                action: tr.action,
                old_log_prob: tr.log_prob,
                reward: 0.0,
                team: (tr.player_idx / 11) as u8,
                player_idx: tr.player_idx as u8,
                done: false,
            });
            self.pending_range.push((bi, tr.player_idx));
        }
        self.prev_snap = Some(snap);
    }

    /// 比赛结束时调用：结算最终奖励、标记终止位并取出全部经验。
    pub fn finish_match(&mut self, sim: &MatchSim) -> Vec<Transition> {
        if let Some(prev) = self.prev_snap.take() {
            let rewards = compute_step_rewards(&prev, sim, &self.reward_cfg);
            for &(bi, pi) in &self.pending_range {
                if bi < self.buf.len() && pi < 22 {
                    self.buf[bi].reward = rewards[pi];
                    self.buf[bi].done = true;
                }
            }
            self.pending_range.clear();
        }
        std::mem::take(&mut self.buf)
    }
}

#[derive(Clone, Debug)]
pub struct LearnOutcome {
    pub generation: u64,
    pub matches_learned: u64,
    pub total_steps: u64,
    pub transitions_used: usize,
    pub mean_reward: f32,
    pub avg_entropy: f32,
    pub max_drift: f32,
    pub elapsed_ms: f32,
    pub promoted: bool,
}

/// 从 `.kbm` 元数据中解析 `(generation, matches_learned, total_steps)`。
pub fn parse_evolution_meta(meta: &str) -> (u64, u64, u64) {
    let mut gen = 0u64;
    let mut matches = 0u64;
    let mut steps = 0u64;
    for line in meta.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "gen" => gen = v.trim().parse().unwrap_or(0),
                "matches" => matches = v.trim().parse().unwrap_or(0),
                "steps" => steps = v.trim().parse().unwrap_or(0),
                _ => {}
            }
        }
    }
    (gen, matches, steps)
}

/// 保留原有非进化元数据行，并更新 `gen/matches/steps`。
pub fn format_evolution_meta(old_meta: &str, gen: u64, matches: u64, total_steps: u64) -> String {
    let mut lines: Vec<String> = old_meta
        .lines()
        .filter(|l| {
            let k = l.split_once('=').map(|(k, _)| k.trim()).unwrap_or("");
            !l.trim().is_empty() && !matches!(k, "gen" | "matches" | "steps")
        })
        .map(|l| l.to_string())
        .collect();
    lines.push(format!("gen={gen}"));
    lines.push(format!("matches={matches}"));
    lines.push(format!("steps={total_steps}"));
    lines.join("\n")
}

/// 解析默认进化权重保存路径：
/// `$KIDBOX_SOCCER_DATA_DIR/models/evolved.kbm` -> `$HOME/kidbox_data/soccer/models/evolved.kbm` -> `./kidbox_data/soccer/models/evolved.kbm`
pub fn default_evolved_model_path() -> PathBuf {
    if let Ok(dir) = std::env::var("KIDBOX_SOCCER_DATA_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir).join("models").join("evolved.kbm");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join("kidbox_data")
                .join("soccer")
                .join("models")
                .join("evolved.kbm");
        }
    }
    PathBuf::from("kidbox_data")
        .join("soccer")
        .join("models")
        .join("evolved.kbm")
}

/// 根据基准路径或目录解析指定配置（`profile_id`）的独立进化权重路径 `evolved_<profile_id>.kbm`。
pub fn profile_evolved_model_path(base_path: &Path, profile_id: &str) -> PathBuf {
    let is_kbm = base_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("kbm"))
        .unwrap_or(false);
    let dir = if is_kbm {
        match base_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        }
    } else {
        base_path
    };
    dir.join(format!("evolved_{profile_id}.kbm"))
}

/// 原子写入进化权重文件并追加一行 `evolution.log`。
pub fn save_evolved_atomic(net: &ActorNet, path: &Path, outcome: &LearnOutcome) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let bytes = net.to_kbm(net.meta.clone()).to_bytes();
    let tmp_path = path.with_extension("kbm.tmp");
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;

    let log_dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let mut profile_tag: Option<&str> = None;
    let mut name_tag: Option<&str> = None;
    for line in net.meta.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "profile" if !v.trim().is_empty() => profile_tag = Some(v.trim()),
                "name" if !v.trim().is_empty() => name_tag = Some(v.trim()),
                _ => {}
            }
        }
    }
    let tag = profile_tag.or(name_tag).unwrap_or("default");
    let log_path = log_dir.join("evolution.log");
    if let Ok(mut log) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(
            log,
            "profile={} gen={} matches={} steps={} n={} mean_r={:+.4} ent={:.3} drift={:.4} ms={:.1}",
            tag,
            outcome.generation,
            outcome.matches_learned,
            outcome.total_steps,
            outcome.transitions_used,
            outcome.mean_reward,
            outcome.avg_entropy,
            outcome.max_drift,
            outcome.elapsed_ms,
        );
    }
    Ok(())
}

/// 计算单头线性层 `logits = x @ W^T + b`（行主序）并应用可选掩码。
#[inline]
fn head_forward(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    out: &mut [f32],
    mask: Option<&[u8]>,
) {
    let in_dim = x.len();
    for (row_idx, (dst, &bias)) in out.iter_mut().zip(b.iter()).enumerate() {
        let w_row = &w[row_idx * in_dim..(row_idx + 1) * in_dim];
        let mut s = bias;
        for j in 0..in_dim {
            s += w_row[j] * x[j];
        }
        *dst = s;
    }
    if let Some(m) = mask {
        let any_legal = m.iter().any(|&v| v != 0);
        for (k, dst) in out.iter_mut().enumerate() {
            let legal = if any_legal { m[k] != 0 } else { k == 0 };
            if !legal {
                *dst = MASKED_LOGIT;
            }
        }
    }
}

/// 基于单场比赛经验执行纯 Rust PPO-Clipped 输出头微调与安全门禁验证（默认计入 1 场完赛）。
pub fn evolve_from_match(
    current: &ActorNet,
    base: &ActorNet,
    transitions: &[Transition],
    cfg: &OnlineLearnConfig,
) -> Option<(ActorNet, LearnOutcome)> {
    evolve_from_match_opts(current, base, transitions, cfg, true)
}

/// 基于经验批次执行纯 Rust PPO-Clipped 输出头微调；`count_match=false` 用于中场阶段进化
/// （递增 `generation` 但不额外累计完赛场次 `matches_learned`）。
pub fn evolve_from_match_opts(
    current: &ActorNet,
    base: &ActorNet,
    transitions: &[Transition],
    cfg: &OnlineLearnConfig,
    count_match: bool,
) -> Option<(ActorNet, LearnOutcome)> {
    let t0 = Instant::now();
    if current.arch_name() != base.arch_name()
        || current.hidden_dim != 128
        || base.hidden_dim != 128
    {
        return None;
    }
    let n = transitions.len();
    if n < cfg.min_transitions {
        return None;
    }

    // 1) 按球员独立槽位倒序计算折现回报（避免同 tick 内队友回报互相串扰）并归一化优势
    let mut returns = vec![0.0f32; n];
    let mut running = [0.0f32; 22];
    let mut mean_reward = 0.0f32;
    for i in (0..n).rev() {
        let tr = &transitions[i];
        let pi = (tr.player_idx as usize).min(21);
        let g = if tr.done {
            tr.reward
        } else {
            tr.reward + cfg.gamma * running[pi]
        };
        running[pi] = g;
        returns[i] = g;
        mean_reward += tr.reward;
    }
    mean_reward /= n as f32;

    let ret_mean = returns.iter().sum::<f32>() / n as f32;
    let ret_var = returns
        .iter()
        .map(|&r| {
            let d = r - ret_mean;
            d * d
        })
        .sum::<f32>()
        / n as f32;
    let ret_std = ret_var.sqrt().max(1e-4);
    let advantages: Vec<f32> = returns
        .iter()
        .map(|&r| ((r - ret_mean) / ret_std).clamp(-3.0, 3.0))
        .collect();

    // 2) 拷贝候选网络与梯度缓冲（仅更新 4 个输出头 = 3,870 参数）
    let mut cand = current.clone();
    let (base_ws, base_bs) = base.heads();
    let mut gw: [Vec<f32>; 4] = [
        vec![0.0; base_ws[0].len()],
        vec![0.0; base_ws[1].len()],
        vec![0.0; base_ws[2].len()],
        vec![0.0; base_ws[3].len()],
    ];
    let mut gb: [Vec<f32>; 4] = [
        vec![0.0; base_bs[0].len()],
        vec![0.0; base_bs[1].len()],
        vec![0.0; base_bs[2].len()],
        vec![0.0; base_bs[3].len()],
    ];

    let hd = cand.hidden_dim;
    let mut logits_buf = [
        vec![0.0f32; cand.num_kinds],
        vec![0.0f32; cand.num_dirs],
        vec![0.0f32; cand.num_sprint],
        vec![0.0f32; cand.num_power],
    ];
    let mut probs_buf = [
        vec![0.0f32; cand.num_kinds],
        vec![0.0f32; cand.num_dirs],
        vec![0.0f32; cand.num_sprint],
        vec![0.0f32; cand.num_power],
    ];
    let inv_n = 1.0 / n as f32;
    let mut last_entropy = 0.0f32;

    for _epoch in 0..cfg.ppo_epochs.max(1) {
        for h in 0..4 {
            gw[h].fill(0.0);
            gb[h].fill(0.0);
        }
        let mut ent_acc = 0.0f32;

        {
            let (cand_ws, cand_bs) = cand.heads();
            for (i, tr) in transitions.iter().enumerate() {
                let x = &tr.h2;
                let kind = (tr.action[0] as usize).min(cand_bs[0].len() - 1);
                let move_dir = (tr.action[1] as usize).min(cand_bs[1].len() - 1);
                let sprint = ((tr.action[2] & FLAG_SPRINT) as usize).min(cand_bs[2].len() - 1);
                let power = ((tr.action[3] & 0x03) as usize).min(cand_bs[3].len() - 1);

                let use_sprint = kind == 0 || kind == 5;
                let use_power = (1..=4).contains(&kind);
                let active_h = [true, true, use_sprint, use_power];
                let chosen = [kind, move_dir, sprint, power];

                // 前向计算 4 个头与条件联合 log_prob
                let mut new_lp = 0.0f32;
                let mut sample_ent = 0.0f32;
                for h in 0..4 {
                    let mask = if h == 0 {
                        Some(&tr.action_mask[..])
                    } else {
                        None
                    };
                    head_forward(x, cand_ws[h], cand_bs[h], &mut logits_buf[h], mask);
                    log_softmax_probs(&logits_buf[h], 1.0, &mut probs_buf[h]);
                    if active_h[h] {
                        let p_c = probs_buf[h][chosen[h]].max(1e-12);
                        new_lp += p_c.ln();
                        let mut eh = 0.0f32;
                        for &p in &probs_buf[h] {
                            if p > 1e-12 {
                                eh -= p * p.ln();
                            }
                        }
                        sample_ent += eh;
                    }
                }
                ent_acc += sample_ent;

                // PPO-Clipped surrogate 上升系数（未越出裁剪边界时为 adv * ratio）
                let log_ratio = (new_lp - tr.old_log_prob).clamp(-10.0, 10.0);
                let ratio = log_ratio.exp();
                let adv = advantages[i];
                let pg_coeff = if (adv >= 0.0 && ratio > 1.0 + cfg.clip_eps)
                    || (adv < 0.0 && ratio < 1.0 - cfg.clip_eps)
                {
                    0.0
                } else {
                    adv * ratio
                };

                // 解析梯度：∂(pg_coeff * log π_h + ent_coef * H_h) / ∂z_{h,k}
                for h in 0..4 {
                    if !active_h[h] {
                        continue;
                    }
                    let c = chosen[h];
                    let dim = probs_buf[h].len();
                    let mut ent = 0.0f32;
                    for &p in &probs_buf[h] {
                        if p > 1e-12 {
                            ent -= p * p.ln();
                        }
                    }
                    let mask_row = if h == 0 {
                        Some(&tr.action_mask[..])
                    } else {
                        None
                    };
                    let any_legal = mask_row.map(|m| m.iter().any(|&v| v != 0)).unwrap_or(true);
                    for k in 0..dim {
                        if let Some(m) = mask_row {
                            let legal = if any_legal { m[k] != 0 } else { k == 0 };
                            if !legal {
                                continue;
                            }
                        }
                        let pk = probs_buf[h][k];
                        let d_lp = (if k == c { 1.0 } else { 0.0 }) - pk;
                        let d_ent = if pk > 1e-12 {
                            -pk * (pk.ln() + ent)
                        } else {
                            0.0
                        };
                        let dz = (pg_coeff * d_lp + cfg.ent_coef * d_ent) * inv_n;
                        gb[h][k] += dz;
                        let gw_row = &mut gw[h][k * hd..(k + 1) * hd];
                        for j in 0..hd {
                            gw_row[j] += dz * x[j];
                        }
                    }
                }
            }
        }
        last_entropy = ent_acc * inv_n;

        // L2 锚定拉回 base（防止多场自进化后遗忘基础技能）
        {
            let (cand_ws, cand_bs) = cand.heads();
            for h in 0..4 {
                for j in 0..gw[h].len() {
                    gw[h][j] -= cfg.anchor_l2 * (cand_ws[h][j] - base_ws[h][j]);
                }
                for j in 0..gb[h].len() {
                    gb[h][j] -= cfg.anchor_l2 * (cand_bs[h][j] - base_bs[h][j]);
                }
            }
        }

        // 全局梯度 L2 范数裁剪
        let mut norm2 = 0.0f32;
        for h in 0..4 {
            for &g in &gw[h] {
                norm2 += g * g;
            }
            for &g in &gb[h] {
                norm2 += g * g;
            }
        }
        let norm = norm2.sqrt();
        if !norm.is_finite() {
            return None;
        }
        let scale = if norm > cfg.max_grad_norm {
            cfg.max_grad_norm / norm
        } else {
            1.0
        };

        // 梯度上升更新并按 max_weight_drift 钳位在 base 邻域内
        let (cand_ws, cand_bs) = cand.heads_mut();
        for h in 0..4 {
            for j in 0..cand_ws[h].len() {
                let w_new = cand_ws[h][j] + cfg.lr * scale * gw[h][j];
                let lo = base_ws[h][j] - cfg.max_weight_drift;
                let hi = base_ws[h][j] + cfg.max_weight_drift;
                cand_ws[h][j] = w_new.clamp(lo, hi);
            }
            for j in 0..cand_bs[h].len() {
                let b_new = cand_bs[h][j] + cfg.lr * scale * gb[h][j];
                let lo = base_bs[h][j] - cfg.max_weight_drift;
                let hi = base_bs[h][j] + cfg.max_weight_drift;
                cand_bs[h][j] = b_new.clamp(lo, hi);
            }
        }
    }

    // 3) 安全门禁：有限性 + 熵下限 + 120 帧（2s）无头冒烟检查
    let mut max_drift = 0.0f32;
    {
        let (cand_ws, cand_bs) = cand.heads();
        for h in 0..4 {
            for j in 0..cand_ws[h].len() {
                let v = cand_ws[h][j];
                if !v.is_finite() {
                    return None;
                }
                let d = (v - base_ws[h][j]).abs();
                if d > max_drift {
                    max_drift = d;
                }
            }
            for j in 0..cand_bs[h].len() {
                let v = cand_bs[h][j];
                if !v.is_finite() {
                    return None;
                }
                let d = (v - base_bs[h][j]).abs();
                if d > max_drift {
                    max_drift = d;
                }
            }
        }
    }
    if !last_entropy.is_finite() || last_entropy < MIN_SAFE_ENTROPY {
        return None;
    }
    if !sanity_check_sim(&cand) {
        return None;
    }

    let (old_gen, old_matches, old_steps) = parse_evolution_meta(&current.meta);
    let generation = old_gen + 1;
    let matches_learned = old_matches + if count_match { 1 } else { 0 };
    let total_steps = old_steps + n as u64;
    cand.meta = format_evolution_meta(&current.meta, generation, matches_learned, total_steps);

    let outcome = LearnOutcome {
        generation,
        matches_learned,
        total_steps,
        transitions_used: n,
        mean_reward,
        avg_entropy: last_entropy,
        max_drift,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
        promoted: true,
    };
    Some((cand, outcome))
}

fn sanity_check_sim(net: &ActorNet) -> bool {
    let mut cfg = MatchConfig::default();
    cfg.auto_play = true;
    cfg.fast_headless = true;
    cfg.skip_replays = true;
    cfg.external_outfield_ai = [true, false];
    let mut sim = MatchSim::new_chacha(cfg, 0xE701_2026, 0);
    sim.phase = MatchPhase::Playing;
    let mut ctrl = crate::controller::NeuralController::new(net.clone(), 0);
    let empty = FrameInput::default();
    let mut ticks = 0u32;
    let mut acts = [football_core::action_exec::SemanticAction::idle(); 22];
    for _ in 0..120 {
        if ticks == 0 || ticks >= 6 {
            ticks = 0;
            acts = *ctrl.decide(&sim);
        }
        let k = ticks;
        sim.step_with_hook(FIXED_DT, &empty, |s, dt| {
            football_core::action_exec::apply_semantic_actions(s, &acts, k, dt);
        });
        ticks += 1;
        if !sim.ball.pos.is_finite() || !sim.ball.vel.is_finite() {
            return false;
        }
        for p in &sim.players {
            if !p.pos.is_finite() || !p.vel.is_finite() {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::ActorScratch;
    use football_core::obs::{EGO_OBS_DIM, ENTITY_DIM, MAX_ENTITIES};

    const TEST_MODEL: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/actor_m2_3v3.kbm"
    );

    #[test]
    fn to_kbm_roundtrip_matches_original_logits_bit_for_bit() {
        let net = ActorNet::from_path(TEST_MODEL).unwrap();
        let bytes = net.to_kbm("name=rt\ngen=3\nmatches=2\nsteps=1000".to_string()).to_bytes();
        let reloaded = ActorNet::from_kbm(&crate::weights::KbmFile::parse(&bytes).unwrap()).unwrap();
        assert_eq!(parse_evolution_meta(&reloaded.meta), (3, 2, 1000));

        let ego = vec![0.25f32; EGO_OBS_DIM];
        let ent = vec![0.1f32; MAX_ENTITIES * ENTITY_DIM];
        let em = vec![1u8; MAX_ENTITIES];
        let am = vec![1u8; NUM_ACTION_KINDS];
        let mut out_a = vec![0.0f32; net.out_dim()];
        let mut out_b = vec![0.0f32; reloaded.out_dim()];
        let mut sc = ActorScratch::new();
        net.forward_batch(&ego, &ent, &em, &am, 1, &mut out_a, &mut sc);
        reloaded.forward_batch(&ego, &ent, &em, &am, 1, &mut out_b, &mut sc);
        for (a, b) in out_a.iter().zip(out_b.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn evolve_from_match_updates_heads_within_drift_and_persists_generation() {
        let base = ActorNet::from_path(TEST_MODEL).unwrap();
        let mut h2 = [0.0f32; 128];
        for (i, v) in h2.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin() * 0.5;
        }
        let transitions: Vec<Transition> = (0..160)
            .map(|i| {
                let good = i % 2 == 0;
                Transition {
                    h2,
                    action_mask: [1; NUM_ACTION_KINDS],
                    action: if good { [4, 2, 0, 1] } else { [7, 16, 0, 1] },
                    old_log_prob: -3.0,
                    reward: if good { 1.0 } else { -1.0 },
                    team: 0,
                    player_idx: 0,
                    done: i == 159,
                }
            })
            .collect();

        let cfg = OnlineLearnConfig {
            min_transitions: 64,
            max_weight_drift: 0.25,
            lr: 0.01,
            ppo_epochs: 3,
            ..OnlineLearnConfig::default()
        };
        let (evolved, outcome) = evolve_from_match(&base, &base, &transitions, &cfg).unwrap();
        assert_eq!(outcome.generation, 1);
        assert_eq!(outcome.matches_learned, 1);
        assert_eq!(outcome.transitions_used, 160);
        assert!(outcome.max_drift > 0.0 && outcome.max_drift <= cfg.max_weight_drift + 1e-6);
        assert_eq!(parse_evolution_meta(&evolved.meta), (1, 1, 160));
    }

    #[test]
    fn evolve_from_match_increases_prob_of_high_advantage_action() {
        let base = ActorNet::from_path(TEST_MODEL).unwrap();
        let mut h2 = [0.0f32; 128];
        for (i, v) in h2.iter_mut().enumerate() {
            *v = ((i as f32) * 0.21).cos() * 0.4;
        }
        let target_act = [1u8, 3, 0, 1]; // ShortPass dir=3
        let am = [1u8; NUM_ACTION_KINDS];
        let eval_lp = |net: &ActorNet| -> f32 {
            let (ws, bs) = net.heads();
            let mut l0 = vec![0.0f32; net.num_kinds];
            let mut l1 = vec![0.0f32; net.num_dirs];
            let mut p0 = vec![0.0f32; net.num_kinds];
            let mut p1 = vec![0.0f32; net.num_dirs];
            head_forward(&h2, ws[0], bs[0], &mut l0, Some(&am));
            head_forward(&h2, ws[1], bs[1], &mut l1, None);
            log_softmax_probs(&l0, 1.0, &mut p0);
            log_softmax_probs(&l1, 1.0, &mut p1);
            p0[target_act[0] as usize].max(1e-12).ln()
                + p1[target_act[1] as usize].max(1e-12).ln()
        };
        let lp_before = eval_lp(&base);
        let transitions: Vec<Transition> = (0..128)
            .map(|i| {
                let good = i % 2 == 0;
                Transition {
                    h2,
                    action_mask: am,
                    action: if good { target_act } else { [7, 16, 0, 1] },
                    old_log_prob: -4.0,
                    reward: if good { 2.0 } else { -2.0 },
                    team: 0,
                    player_idx: 0,
                    done: i == 127,
                }
            })
            .collect();
        let cfg = OnlineLearnConfig {
            min_transitions: 64,
            lr: 0.02,
            ppo_epochs: 3,
            ..OnlineLearnConfig::default()
        };
        let (evolved, _) = evolve_from_match(&base, &base, &transitions, &cfg).unwrap();
        let lp_after = eval_lp(&evolved);
        assert!(
            lp_after > lp_before,
            "high-advantage action log_prob should increase: before={lp_before:.4} after={lp_after:.4}"
        );
    }

    fn make_dummy_attn_gru() -> ActorNet {
        use crate::weights::{KbmFile, Tensor};
        let (eg, ed, dm, f1, hd) = (48usize, 12usize, 32usize, 64usize, 128usize);
        let mk = |name: &str, dims: Vec<u32>, seed: u32| -> Tensor {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n);
            for i in 0..n {
                data.push((((i as u32).wrapping_mul(17).wrapping_add(seed)) % 100) as f32 * 0.002 - 0.1);
            }
            Tensor::new(name, dims, data)
        };
        let tensors = vec![
            mk("ego_proj.weight", vec![dm as u32, eg as u32], 1),
            mk("ego_proj.bias", vec![dm as u32], 2),
            mk("ent_proj.weight", vec![dm as u32, ed as u32], 3),
            mk("ent_proj.bias", vec![dm as u32], 4),
            mk("attn_qkv.weight", vec![(3 * dm) as u32, dm as u32], 5),
            mk("attn_qkv.bias", vec![(3 * dm) as u32], 6),
            mk("attn_out.weight", vec![dm as u32, dm as u32], 7),
            mk("attn_out.bias", vec![dm as u32], 8),
            Tensor::new("attn_ln.weight", vec![dm as u32], vec![1.0; dm]),
            Tensor::new("attn_ln.bias", vec![dm as u32], vec![0.0; dm]),
            mk("fc1.weight", vec![f1 as u32, (eg + 3 * dm) as u32], 9),
            mk("fc1.bias", vec![f1 as u32], 10),
            Tensor::new("ln1.weight", vec![f1 as u32], vec![1.0; f1]),
            Tensor::new("ln1.bias", vec![f1 as u32], vec![0.0; f1]),
            mk("gru.weight_ih", vec![(3 * hd) as u32, f1 as u32], 11),
            mk("gru.weight_hh", vec![(3 * hd) as u32, hd as u32], 12),
            mk("gru.bias_ih", vec![(3 * hd) as u32], 13),
            mk("gru.bias_hh", vec![(3 * hd) as u32], 14),
            mk("head_kind.weight", vec![8, hd as u32], 15),
            mk("head_kind.bias", vec![8], 16),
            mk("head_dir.weight", vec![17, hd as u32], 17),
            mk("head_dir.bias", vec![17], 18),
            mk("head_sprint.weight", vec![2, hd as u32], 19),
            mk("head_sprint.bias", vec![2], 20),
            mk("head_power.weight", vec![3, hd as u32], 21),
            mk("head_power.bias", vec![3], 22),
        ];
        let kbm = KbmFile::new("name=dummy_attn_gru\narch=attn_gru\nnum_heads=4", tensors);
        ActorNet::from_kbm(&kbm).unwrap()
    }

    #[test]
    fn attn_gru_to_kbm_roundtrip_and_evolve_from_match() {
        use crate::weights::KbmFile;
        let base = make_dummy_attn_gru();
        assert_eq!(base.arch_name(), "attn_gru");
        assert!(base.is_recurrent());
        assert_eq!(base.param_count(), 94_046);

        let bytes = base.to_kbm(base.meta.clone()).to_bytes();
        let reloaded = ActorNet::from_kbm(&KbmFile::parse(&bytes).unwrap()).unwrap();
        assert_eq!(reloaded.arch_name(), "attn_gru");
        assert_eq!(reloaded.num_heads, 4);

        let mut h_in = vec![0.05f32; base.hidden_dim];
        let ego = vec![0.1f32; base.ego_dim];
        let ent = vec![0.02f32; 21 * base.entity_dim];
        let em = vec![1u8; 21];
        let am = vec![1u8; NUM_ACTION_KINDS];
        let mut out_a = vec![0.0f32; base.out_dim()];
        let mut out_b = vec![0.0f32; base.out_dim()];
        let mut h_a = vec![0.0f32; base.hidden_dim];
        let mut h_b = vec![0.0f32; base.hidden_dim];
        let mut sa = ActorScratch::for_net(&base);
        let mut sb = ActorScratch::for_net(&reloaded);
        base.forward_batch_recurrent(&ego, &ent, &em, &am, Some(&h_in), 1, &mut out_a, Some(&mut h_a), &mut sa);
        reloaded.forward_batch_recurrent(&ego, &ent, &em, &am, Some(&h_in), 1, &mut out_b, Some(&mut h_b), &mut sb);
        assert_eq!(out_a, out_b);
        assert_eq!(h_a, h_b);

        h_in[0] = 0.2;
        let mut h2 = [0.0f32; 128];
        h2.copy_from_slice(&h_a);
        let transitions: Vec<Transition> = (0..96)
            .map(|i| Transition {
                h2,
                action_mask: [1; NUM_ACTION_KINDS],
                action: if i % 2 == 0 { [4, 2, 0, 1] } else { [7, 16, 0, 1] },
                old_log_prob: -3.0,
                reward: if i % 2 == 0 { 1.0 } else { -1.0 },
                team: 0,
                player_idx: 0,
                done: i == 95,
            })
            .collect();
        let cfg = OnlineLearnConfig {
            min_transitions: 64,
            ..OnlineLearnConfig::default()
        };
        let (evolved, outcome) = evolve_from_match(&base, &base, &transitions, &cfg).unwrap();
        assert_eq!(evolved.arch_name(), "attn_gru");
        assert_eq!(outcome.generation, 1);
    }

    #[test]
    fn collector_rolling_compaction_retains_recent_and_marks_goal_done() {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        let mut sim = MatchSim::new_chacha(cfg, 42, 0);
        sim.phase = MatchPhase::Playing;

        let mut collector = ExperienceCollector::new(64);
        let mk_trace = |pi: usize, k: u8| AgentTrace {
            player_idx: pi,
            h2: [0.1; 128],
            action_mask: [1; NUM_ACTION_KINDS],
            action: [k, 0, 0, 1],
            log_prob: -2.0,
        };

        // 写入超过 max_buffer=64 的轨迹，并模拟一次进球
        for step in 0..10u8 {
            if step == 5 {
                sim.score[0] = 1;
            }
            let traces: Vec<AgentTrace> = (1..=10).map(|pi| mk_trace(pi, step % 8)).collect();
            collector.record_step(&sim, &traces);
        }
        let finished = collector.finish_match(&sim);
        assert!(
            finished.len() <= 64,
            "collector must stay bounded: len={}",
            finished.len()
        );
        assert!(
            finished.iter().any(|t| t.done),
            "goal or finish_match must mark done transitions"
        );
        assert_eq!(
            finished.last().unwrap().action[0],
            9 % 8,
            "compaction must retain the most recent transitions"
        );
        assert_eq!(finished.last().unwrap().player_idx, 10);
    }

    #[test]
    fn evolve_opts_per_player_returns_and_halftime_match_credit() {
        let base = ActorNet::from_path(TEST_MODEL).unwrap();
        let mut h2 = [0.0f32; 128];
        for (i, v) in h2.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin() * 0.4;
        }
        let transitions: Vec<Transition> = (0..120)
            .map(|i| {
                let p = (i % 10) + 1;
                Transition {
                    h2,
                    action_mask: [1; NUM_ACTION_KINDS],
                    action: if p <= 5 { [4, 2, 0, 1] } else { [7, 16, 0, 1] },
                    old_log_prob: -3.0,
                    reward: if p <= 5 { 1.0 } else { -1.0 },
                    team: 0,
                    player_idx: p as u8,
                    done: i >= 110,
                }
            })
            .collect();
        let cfg = OnlineLearnConfig {
            min_transitions: 64,
            ..OnlineLearnConfig::default()
        };
        let (ht_net, ht_out) =
            evolve_from_match_opts(&base, &base, &transitions, &cfg, false).unwrap();
        assert_eq!(ht_out.generation, 1);
        assert_eq!(ht_out.matches_learned, 0);
        assert_eq!(parse_evolution_meta(&ht_net.meta), (1, 0, 120));

        let (ft_net, ft_out) =
            evolve_from_match_opts(&ht_net, &base, &transitions, &cfg, true).unwrap();
        assert_eq!(ft_out.generation, 2);
        assert_eq!(ft_out.matches_learned, 1);
        assert_eq!(parse_evolution_meta(&ft_net.meta), (2, 1, 240));

        assert_eq!(
            profile_evolved_model_path(Path::new("models/evolved.kbm"), "pro_balanced"),
            PathBuf::from("models/evolved_pro_balanced.kbm")
        );
        assert_eq!(
            profile_evolved_model_path(Path::new("models"), "amateur_balanced"),
            PathBuf::from("models/evolved_amateur_balanced.kbm")
        );
    }
}
