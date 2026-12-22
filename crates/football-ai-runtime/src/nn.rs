//! 纯 Rust 零分配批量前向推理核（DeepSets Actor：Entity MLP + 掩码均值池化 + LN/MLP 主干 + 4 头）。
//!
//! 与 `training/models/baseline_actor_critic.py::DeepSetsActor` 逐算子对齐：
//! ```text
//! h_ent      = relu(ent_fc(entities)) * entity_mask
//! mate_pool  = sum(h_ent[:10]) / max(sum(entity_mask[:10]), 1)
//! opp_pool   = sum(h_ent[10:]) / max(sum(entity_mask[10:]), 1)
//! x          = tanh(ln1(fc1([ego, mate_pool, opp_pool])))
//! x          = tanh(ln2(fc2(x)))
//! logits     = (head_kind(x) masked by action_mask, head_dir(x), head_sprint(x), head_power(x))
//! ```
//!
//! 热路径（`ActorNet::forward_batch`）：
//! - 不分配堆内存（scratch 由调用方复用，按需预热后容量恒定）；
//! - 批量维度为 `n`（22 人/帧），行主序扁平 f32 缓冲，便于 SIMD 自动向量化。

use crate::weights::{KbmFile, Tensor, WeightError};
use football_core::action_exec::FLAG_SPRINT;
use football_core::obs::MAX_ENTITIES;

/// 队友实体槽位数（`MAX_ENTITIES` 的前 10 槽为队友，其余 11 槽为对手）。
pub const MATE_SLOTS: usize = 10;

const LN_EPS: f32 = 1e-5;
const MASKED_LOGIT: f32 = -1e9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadOffsets {
    pub kind: usize,
    pub dir: usize,
    pub sprint: usize,
    pub power: usize,
    pub out_dim: usize,
}

/// 已加载的纯 Rust Actor 网络权重。
#[derive(Debug, Clone)]
pub struct ActorNet {
    pub ego_dim: usize,
    pub entity_dim: usize,
    pub ent_hidden: usize,
    pub hidden_dim: usize,
    pub num_kinds: usize,
    pub num_dirs: usize,
    pub num_sprint: usize,
    pub num_power: usize,
    pub meta: String,
    simd: bool,

    ent_fc_w: Vec<f32>,
    ent_fc_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    head_kind_w: Vec<f32>,
    head_kind_b: Vec<f32>,
    head_dir_w: Vec<f32>,
    head_dir_b: Vec<f32>,
    head_sprint_w: Vec<f32>,
    head_sprint_b: Vec<f32>,
    head_power_w: Vec<f32>,
    head_power_b: Vec<f32>,
}

#[inline]
fn shape_err(tensor: &'static str, expected: String, t: &Tensor) -> WeightError {
    WeightError::ShapeMismatch { tensor, expected, got: t.dims.clone() }
}

fn expect_vec(t: &Tensor, name: &'static str, len: usize) -> Result<(), WeightError> {
    if t.dims != [len as u32] {
        return Err(shape_err(name, format!("[{len}]"), t));
    }
    Ok(())
}

fn expect_matrix(t: &Tensor, name: &'static str, rows: usize, cols: usize) -> Result<(), WeightError> {
    if t.dims != [rows as u32, cols as u32] {
        return Err(shape_err(name, format!("[{rows}, {cols}]"), t));
    }
    Ok(())
}

impl ActorNet {
    /// 从 `.kbm` 文件解析 Actor 权重并校验全部张量形状。
    pub fn from_kbm(file: &KbmFile) -> Result<Self, WeightError> {
        file.validate()?;
        let ent_fc_w = file.require_tensor("ent_fc.weight")?;
        let ent_fc_b = file.require_tensor("ent_fc.bias")?;
        let fc1_w = file.require_tensor("fc1.weight")?;
        let fc1_b = file.require_tensor("fc1.bias")?;
        let ln1_w = file.require_tensor("ln1.weight")?;
        let ln1_b = file.require_tensor("ln1.bias")?;
        let fc2_w = file.require_tensor("fc2.weight")?;
        let fc2_b = file.require_tensor("fc2.bias")?;
        let ln2_w = file.require_tensor("ln2.weight")?;
        let ln2_b = file.require_tensor("ln2.bias")?;
        let head_kind_w = file.require_tensor("head_kind.weight")?;
        let head_kind_b = file.require_tensor("head_kind.bias")?;
        let head_dir_w = file.require_tensor("head_dir.weight")?;
        let head_dir_b = file.require_tensor("head_dir.bias")?;
        let head_sprint_w = file.require_tensor("head_sprint.weight")?;
        let head_sprint_b = file.require_tensor("head_sprint.bias")?;
        let head_power_w = file.require_tensor("head_power.weight")?;
        let head_power_b = file.require_tensor("head_power.bias")?;

        if ent_fc_w.dims.len() != 2 {
            return Err(shape_err("ent_fc.weight", "2D [ent_hidden, entity_dim]".into(), ent_fc_w));
        }
        let ent_hidden = ent_fc_w.dims[0] as usize;
        let entity_dim = ent_fc_w.dims[1] as usize;
        expect_vec(ent_fc_b, "ent_fc.bias", ent_hidden)?;

        if fc1_w.dims.len() != 2 {
            return Err(shape_err("fc1.weight", "2D [hidden, ego+2*ent_hidden]".into(), fc1_w));
        }
        let hidden_dim = fc1_w.dims[0] as usize;
        let fc1_in = fc1_w.dims[1] as usize;
        if fc1_in <= 2 * ent_hidden || ent_hidden == 0 || hidden_dim == 0 || entity_dim == 0 {
            return Err(shape_err("fc1.weight", "in_features > 2*ent_hidden".into(), fc1_w));
        }
        let ego_dim = fc1_in - 2 * ent_hidden;
        expect_vec(fc1_b, "fc1.bias", hidden_dim)?;
        expect_vec(ln1_w, "ln1.weight", hidden_dim)?;
        expect_vec(ln1_b, "ln1.bias", hidden_dim)?;
        expect_matrix(fc2_w, "fc2.weight", hidden_dim, hidden_dim)?;
        expect_vec(fc2_b, "fc2.bias", hidden_dim)?;
        expect_vec(ln2_w, "ln2.weight", hidden_dim)?;
        expect_vec(ln2_b, "ln2.bias", hidden_dim)?;

        let head_rows = |w: &'static str, b: &'static str, wt: &Tensor, bt: &Tensor| -> Result<usize, WeightError> {
            if wt.dims.len() != 2 {
                return Err(shape_err(w, "2D [out, hidden]".into(), wt));
            }
            let out = wt.dims[0] as usize;
            if out == 0 {
                return Err(shape_err(w, "out > 0".into(), wt));
            }
            expect_matrix(wt, w, out, hidden_dim)?;
            expect_vec(bt, b, out)?;
            Ok(out)
        };
        let num_kinds = head_rows("head_kind.weight", "head_kind.bias", head_kind_w, head_kind_b)?;
        let num_dirs = head_rows("head_dir.weight", "head_dir.bias", head_dir_w, head_dir_b)?;
        let num_sprint =
            head_rows("head_sprint.weight", "head_sprint.bias", head_sprint_w, head_sprint_b)?;
        let num_power = head_rows("head_power.weight", "head_power.bias", head_power_w, head_power_b)?;

        Ok(Self {
            ego_dim,
            entity_dim,
            ent_hidden,
            hidden_dim,
            num_kinds,
            num_dirs,
            num_sprint,
            num_power,
            meta: file.meta.clone(),
            simd: has_fast_dot(),
            ent_fc_w: ent_fc_w.data.clone(),
            ent_fc_b: ent_fc_b.data.clone(),
            fc1_w: fc1_w.data.clone(),
            fc1_b: fc1_b.data.clone(),
            ln1_w: ln1_w.data.clone(),
            ln1_b: ln1_b.data.clone(),
            fc2_w: fc2_w.data.clone(),
            fc2_b: fc2_b.data.clone(),
            ln2_w: ln2_w.data.clone(),
            ln2_b: ln2_b.data.clone(),
            head_kind_w: head_kind_w.data.clone(),
            head_kind_b: head_kind_b.data.clone(),
            head_dir_w: head_dir_w.data.clone(),
            head_dir_b: head_dir_b.data.clone(),
            head_sprint_w: head_sprint_w.data.clone(),
            head_sprint_b: head_sprint_b.data.clone(),
            head_power_w: head_power_w.data.clone(),
            head_power_b: head_power_b.data.clone(),
        })
    }

    /// 从磁盘 `.kbm` 文件加载。
    pub fn from_path(path: impl AsRef<std::path::Path>) -> Result<Self, WeightError> {
        let file = KbmFile::read_file(path)?;
        Self::from_kbm(&file)
    }

    pub fn out_offsets(&self) -> HeadOffsets {
        let kind = 0;
        let dir = kind + self.num_kinds;
        let sprint = dir + self.num_dirs;
        let power = sprint + self.num_sprint;
        HeadOffsets { kind, dir, sprint, power, out_dim: power + self.num_power }
    }

    pub fn out_dim(&self) -> usize {
        self.num_kinds + self.num_dirs + self.num_sprint + self.num_power
    }

    /// 当前是否启用平台 SIMD 点积核（x86_64 AVX2+FMA 运行时探测 / aarch64 NEON 基线）。
    pub fn simd_accelerated(&self) -> bool {
        self.simd
    }

    /// 强制开启/关闭 SIMD 点积核（仅用于标量对齐回归与基准对比）。
    pub fn set_simd_accelerated(&mut self, enabled: bool) {
        self.simd = enabled && has_fast_dot();
    }

    /// 权重参数量（不含缓冲）。
    pub fn param_count(&self) -> usize {
        self.ent_fc_w.len()
            + self.ent_fc_b.len()
            + self.fc1_w.len()
            + self.fc1_b.len()
            + self.ln1_w.len()
            + self.ln1_b.len()
            + self.fc2_w.len()
            + self.fc2_b.len()
            + self.ln2_w.len()
            + self.ln2_b.len()
            + self.head_kind_w.len()
            + self.head_kind_b.len()
            + self.head_dir_w.len()
            + self.head_dir_b.len()
            + self.head_sprint_w.len()
            + self.head_sprint_b.len()
            + self.head_power_w.len()
            + self.head_power_b.len()
    }

    /// 批量前向：`n` 个球员并行推理，输出拼接 logits（kind 已按 action_mask 掩码为 -1e9）。
    ///
    /// - `ego`: `[n, ego_dim]`
    /// - `entities`: `[n, MAX_ENTITIES, entity_dim]`
    /// - `entity_mask`: `[n, MAX_ENTITIES]`（非 0 有效）
    /// - `action_mask`: `[n, num_kinds]`（非 0 合法；整行全 0 时回退仅 kind 0 合法，与训练端一致）
    /// - `out`: `[n, out_dim]`
    ///
    /// 热路径零堆分配：`scratch` 首次调用按需扩容，之后容量恒定。
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &self,
        ego: &[f32],
        entities: &[f32],
        entity_mask: &[u8],
        action_mask: &[u8],
        n: usize,
        out: &mut [f32],
        scratch: &mut ActorScratch,
    ) {
        let o = self.out_offsets();
        let ent_stride = MAX_ENTITIES * self.entity_dim;
        assert_eq!(ego.len(), n * self.ego_dim, "ego buffer length mismatch");
        assert_eq!(entities.len(), n * ent_stride, "entities buffer length mismatch");
        assert_eq!(entity_mask.len(), n * MAX_ENTITIES, "entity_mask buffer length mismatch");
        assert_eq!(action_mask.len(), n * self.num_kinds, "action_mask buffer length mismatch");
        assert_eq!(out.len(), n * o.out_dim, "out buffer length mismatch");
        scratch.prepare(self);

        for i in 0..n {
            let ego_row = &ego[i * self.ego_dim..(i + 1) * self.ego_dim];
            let ent_base = i * ent_stride;
            let mask_row = &entity_mask[i * MAX_ENTITIES..(i + 1) * MAX_ENTITIES];
            let am_row = &action_mask[i * self.num_kinds..(i + 1) * self.num_kinds];
            let out_row = &mut out[i * o.out_dim..(i + 1) * o.out_dim];

            // 1) Entity MLP + 分组均值池化（写入 trunk[ego_dim..] 作为累加器）
            let (trunk_ego, trunk_pool) = scratch.trunk.split_at_mut(self.ego_dim);
            trunk_ego.copy_from_slice(ego_row);
            trunk_pool.fill(0.0);
            let (mate_pool, opp_pool) = trunk_pool.split_at_mut(self.ent_hidden);

            let mut mate_cnt = 0f32;
            let mut opp_cnt = 0f32;
            for e in 0..MAX_ENTITIES {
                if mask_row[e] == 0 {
                    continue;
                }
                let row = &entities[ent_base + e * self.entity_dim
                    ..ent_base + (e + 1) * self.entity_dim];
                dense_relu(row, &self.ent_fc_w, &self.ent_fc_b, &mut scratch.tmp_ent, self.simd);
                if e < MATE_SLOTS {
                    for (acc, &v) in mate_pool.iter_mut().zip(scratch.tmp_ent.iter()) {
                        *acc += v;
                    }
                    mate_cnt += 1.0;
                } else {
                    for (acc, &v) in opp_pool.iter_mut().zip(scratch.tmp_ent.iter()) {
                        *acc += v;
                    }
                    opp_cnt += 1.0;
                }
            }
            let mate_denom = mate_cnt.max(1.0);
            let opp_denom = opp_cnt.max(1.0);
            for v in mate_pool.iter_mut() {
                *v /= mate_denom;
            }
            for v in opp_pool.iter_mut() {
                *v /= opp_denom;
            }

            // 2) 主干：fc1 + LN + tanh → fc2 + LN + tanh
            let simd = self.simd;
            dense(&scratch.trunk, &self.fc1_w, &self.fc1_b, &mut scratch.hidden, simd);
            layer_norm(&mut scratch.hidden, &self.ln1_w, &self.ln1_b);
            for v in scratch.hidden.iter_mut() {
                *v = v.tanh();
            }
            dense(&scratch.hidden, &self.fc2_w, &self.fc2_b, &mut scratch.h2, simd);
            layer_norm(&mut scratch.h2, &self.ln2_w, &self.ln2_b);
            for v in scratch.h2.iter_mut() {
                *v = v.tanh();
            }

            // 3) 四个因子化头
            dense(&scratch.h2, &self.head_dir_w, &self.head_dir_b, &mut out_row[o.dir..o.sprint], simd);
            dense(&scratch.h2, &self.head_sprint_w, &self.head_sprint_b, &mut out_row[o.sprint..o.power], simd);
            dense(&scratch.h2, &self.head_power_w, &self.head_power_b, &mut out_row[o.power..o.out_dim], simd);
            dense(&scratch.h2, &self.head_kind_w, &self.head_kind_b, &mut out_row[o.kind..o.dir], simd);

            // 4) kind 动作掩码（与 Python 端一致：整行全非法时回退 kind 0 合法）
            let any_legal = am_row.iter().any(|&m| m != 0);
            let kind_logits = &mut out_row[o.kind..o.dir];
            for (k, logit) in kind_logits.iter_mut().enumerate() {
                let legal = if any_legal { am_row[k] != 0 } else { k == 0 };
                if !legal {
                    *logit = MASKED_LOGIT;
                }
            }
        }
    }
}

/// 单层全连接输出缓冲（复用，零分配）。
#[derive(Debug, Clone, Default)]
pub struct ActorScratch {
    tmp_ent: Vec<f32>,
    trunk: Vec<f32>,
    hidden: Vec<f32>,
    h2: Vec<f32>,
}

impl ActorScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn for_net(net: &ActorNet) -> Self {
        let mut s = Self::default();
        s.prepare(net);
        s
    }

    fn prepare(&mut self, net: &ActorNet) {
        let _ = net;
        if self.tmp_ent.len() != net.ent_hidden {
            self.tmp_ent.resize(net.ent_hidden, 0.0);
        }
        let trunk_len = net.ego_dim + 2 * net.ent_hidden;
        if self.trunk.len() != trunk_len {
            self.trunk.resize(trunk_len, 0.0);
        }
        if self.hidden.len() != net.hidden_dim {
            self.hidden.resize(net.hidden_dim, 0.0);
        }
        if self.h2.len() != net.hidden_dim {
            self.h2.resize(net.hidden_dim, 0.0);
        }
    }

    /// 当前缓冲容量快照（用于验证热路径零再分配）。
    pub fn capacities(&self) -> [usize; 4] {
        [self.tmp_ent.capacity(), self.trunk.capacity(), self.hidden.capacity(), self.h2.capacity()]
    }
}

#[inline]
fn dot(w: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n = x.len();
    while i + 4 <= n {
        s0 += w[i] * x[i];
        s1 += w[i + 1] * x[i + 1];
        s2 += w[i + 2] * x[i + 2];
        s3 += w[i + 3] * x[i + 3];
        i += 4;
    }
    while i < n {
        s0 += w[i] * x[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

/// 平台 SIMD 点积可用性探测。
#[inline]
fn has_fast_dot() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        return std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    }
    #[cfg(target_arch = "aarch64")]
    {
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// `out = x @ W^T + b`（`W` 行主序 `[out_dim, in_dim]`）。
#[inline]
fn dense(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], simd: bool) {
    let in_dim = x.len();
    debug_assert_eq!(w.len(), out.len() * in_dim);
    debug_assert_eq!(b.len(), out.len());
    for (row, (dst, &bias)) in w.chunks_exact(in_dim).zip(out.iter_mut().zip(b.iter())) {
        *dst = bias + dot_dispatch(row, x, simd);
    }
}

/// `out = relu(x @ W^T + b)`。
#[inline]
fn dense_relu(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], simd: bool) {
    dense(x, w, b, out, simd);
    for v in out.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

#[inline(always)]
fn dot_dispatch(w: &[f32], x: &[f32], simd: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd {
            // SAFETY: 调用方仅在运行时探测到 avx2+fma 时令 `simd == true`。
            return unsafe { dot_avx2_fma(w, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if simd {
            // SAFETY: NEON 为 aarch64 基线指令集，指针范围由切片长度保证。
            return unsafe { dot_neon(w, x) };
        }
    }
    let _ = simd;
    dot(w, x)
}

/// x86_64 AVX2 + FMA 点积核（8 路 f32 FMA，双累加器掩盖延迟）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2_fma(w: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    debug_assert_eq!(w.len(), n);
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(wp.add(i + 8)),
            _mm256_loadu_ps(xp.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(xp.add(i)), acc0);
        i += 8;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
    let mut s = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    while i < n {
        s += *wp.add(i) * *xp.add(i);
        i += 1;
    }
    s
}

/// aarch64 NEON 点积核（4 路 f32 FMA，双累加器）。
#[cfg(target_arch = "aarch64")]
unsafe fn dot_neon(w: &[f32], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    debug_assert_eq!(w.len(), n);
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(wp.add(i)), vld1q_f32(xp.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(wp.add(i + 4)), vld1q_f32(xp.add(i + 4)));
        i += 8;
    }
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(wp.add(i)), vld1q_f32(xp.add(i)));
        i += 4;
    }
    let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        s += *wp.add(i) * *xp.add(i);
        i += 1;
    }
    s
}

#[inline]
fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f32;
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum / n;
    let mut var = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / (var / n + LN_EPS).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// 与训练端 `actions_u8` 完全一致的 4 字节策略动作 `[kind, move_dir, flags, param]`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PolicyAction {
    pub kind: u8,
    pub move_dir: u8,
    pub flags: u8,
    pub param: u8,
}

impl Default for PolicyAction {
    fn default() -> Self {
        Self::IDLE
    }
}

impl PolicyAction {
    pub const IDLE: Self = Self { kind: 0, move_dir: 16, flags: 0, param: 1 };

    pub const fn from_bytes(b: [u8; 4]) -> Self {
        Self { kind: b[0], move_dir: b[1], flags: b[2], param: b[3] }
    }

    pub const fn to_bytes(self) -> [u8; 4] {
        [self.kind, self.move_dir, self.flags, self.param]
    }

    /// 与 `DeepSetsActor.sample_and_logprob(deterministic=True)` 等价的贪心解码：
    /// 各头取 argmax，并只对 Move/Press 保留冲刺位、对传球/射门保留力度位。
    pub fn from_logits(net: &ActorNet, logits: &[f32]) -> Self {
        let o = net.out_offsets();
        debug_assert_eq!(logits.len(), o.out_dim);
        let kind = argmax(&logits[o.kind..o.dir]) as u8;
        let move_dir = argmax(&logits[o.dir..o.sprint]) as u8;
        let sprint = argmax(&logits[o.sprint..o.power]) as u8;
        let power = argmax(&logits[o.power..o.out_dim]) as u8;

        let use_sprint = kind == 0 || kind == 5;
        let use_power = (1..=4).contains(&kind);
        let flags = if use_sprint && sprint == 1 { FLAG_SPRINT } else { 0 };
        let param = if use_power { power } else { 1 };
        Self { kind, move_dir, flags, param }
    }
}

#[inline]
fn argmax(xs: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best = xs[0];
    for (i, &v) in xs.iter().enumerate().skip(1) {
        if v > best {
            best = v;
            best_i = i;
        }
    }
    best_i
}
