//! 纯 Rust 零分配批量前向推理核（支持 M2 `DeepSets` 与 M3.1 `Entity Self-Attention + GRU`）。
//!
//! ## 架构 1：`DeepSets` (`arch = "deepsets"`，兼容全部 M2 `.kbm`)
//! ```text
//! h_ent      = relu(ent_fc(entities)) * entity_mask
//! mate_pool  = sum(h_ent[:10]) / max(sum(entity_mask[:10]), 1)
//! opp_pool   = sum(h_ent[10:]) / max(sum(entity_mask[10:]), 1)
//! x          = tanh(ln1(fc1([ego, mate_pool, opp_pool])))
//! x          = tanh(ln2(fc2(x)))
//! logits     = (head_kind masked by action_mask, head_dir, head_sprint, head_power)
//! ```
//!
//! ## 架构 2：`AttnGru` (`arch = "attn_gru"`，M3.1，与 `training/models/attention_gru.py` 逐算子对齐)
//! ```text
//! t_0        = relu(ego_proj(ego))
//! t_{1+e}    = relu(ent_proj(entities[e]))    (仅活跃实体进入注意力集合 S，1 <= |S| <= 22)
//! ctx        = MultiHeadSelfAttn(Q, K, V)     (H heads, d_k = d_model/H, scale = 1/sqrt(d_k))
//! T_out      = attn_ln(T + attn_out(ctx))
//! trunk_in   = [ego, T_out[0], mate_pool, opp_pool]
//! x1         = tanh(ln1(fc1(trunk_in)))
//! h_next     = GRUCell(x1, h_in)              (PyTorch 门序 r, z, n; b_hn 在乘 r 之前相加)
//! logits     = (head_kind(h_next) masked, head_dir, head_sprint, head_power)
//! ```
//!
//! 热路径（`forward_batch` / `forward_batch_recurrent`）：
//! - 不分配堆内存（scratch 由调用方复用，按需预热后容量恒定）；
//! - 批量维度为 `n`（22 人/帧），行主序扁平 f32 缓冲，支持 x86_64 AVX2+FMA / aarch64 NEON。

use crate::weights::{KbmFile, Tensor, WeightError};
use football_core::action_exec::FLAG_SPRINT;
use football_core::obs::MAX_ENTITIES;
use football_core::rng::ChaCha8Rng;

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

#[derive(Debug, Clone)]
struct DeepSetsWeights {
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
}

#[derive(Debug, Clone)]
struct AttnGruWeights {
    ego_proj_w: Vec<f32>,
    ego_proj_b: Vec<f32>,
    ent_proj_w: Vec<f32>,
    ent_proj_b: Vec<f32>,
    attn_qkv_w: Vec<f32>,
    attn_qkv_b: Vec<f32>,
    attn_out_w: Vec<f32>,
    attn_out_b: Vec<f32>,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    gru_w_ih: Vec<f32>,
    gru_w_hh: Vec<f32>,
    gru_b_ih: Vec<f32>,
    gru_b_hh: Vec<f32>,
}

#[derive(Debug, Clone)]
enum ActorArch {
    DeepSets(DeepSetsWeights),
    AttnGru(AttnGruWeights),
}

/// 已加载的纯 Rust Actor 网络权重。
#[derive(Debug, Clone)]
pub struct ActorNet {
    pub ego_dim: usize,
    pub entity_dim: usize,
    /// `DeepSets` 为实体隐层维度；`AttnGru` 等于 `d_model`。
    pub ent_hidden: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub fc1_dim: usize,
    pub hidden_dim: usize,
    pub num_kinds: usize,
    pub num_dirs: usize,
    pub num_sprint: usize,
    pub num_power: usize,
    pub meta: String,
    simd: bool,

    arch: ActorArch,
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

fn parse_meta_usize(meta: &str, key: &str) -> Option<usize> {
    meta.lines().find_map(|line| {
        let (k, v) = line.split_once('=')?;
        if k.trim() == key {
            v.trim().parse().ok()
        } else {
            None
        }
    })
}

fn upsert_meta_kv(meta: &str, pairs: &[(&str, String)]) -> String {
    let mut lines: Vec<String> = meta
        .lines()
        .filter(|l| {
            let trimmed = l.trim();
            if trimmed.is_empty() {
                return false;
            }
            let key = trimmed.split_once('=').map(|(k, _)| k.trim()).unwrap_or("");
            !pairs.iter().any(|(pk, _)| *pk == key)
        })
        .map(|l| l.to_string())
        .collect();
    for (k, v) in pairs {
        lines.push(format!("{k}={v}"));
    }
    lines.join("\n")
}

impl ActorNet {
    /// 从 `.kbm` 文件解析 Actor 权重并校验全部张量形状（自动识别 `deepsets` / `attn_gru`）。
    pub fn from_kbm(file: &KbmFile) -> Result<Self, WeightError> {
        file.validate()?;
        let head_kind_w = file.require_tensor("head_kind.weight")?;
        let head_kind_b = file.require_tensor("head_kind.bias")?;
        let head_dir_w = file.require_tensor("head_dir.weight")?;
        let head_dir_b = file.require_tensor("head_dir.bias")?;
        let head_sprint_w = file.require_tensor("head_sprint.weight")?;
        let head_sprint_b = file.require_tensor("head_sprint.bias")?;
        let head_power_w = file.require_tensor("head_power.weight")?;
        let head_power_b = file.require_tensor("head_power.bias")?;

        let is_attn_gru =
            file.meta_value("arch") == Some("attn_gru") || file.tensor("gru.weight_ih").is_some();

        let (ego_dim, entity_dim, ent_hidden, d_model, num_heads, fc1_dim, hidden_dim, arch) =
            if is_attn_gru {
                let ego_proj_w = file.require_tensor("ego_proj.weight")?;
                let ego_proj_b = file.require_tensor("ego_proj.bias")?;
                let ent_proj_w = file.require_tensor("ent_proj.weight")?;
                let ent_proj_b = file.require_tensor("ent_proj.bias")?;
                let attn_qkv_w = file.require_tensor("attn_qkv.weight")?;
                let attn_qkv_b = file.require_tensor("attn_qkv.bias")?;
                let attn_out_w = file.require_tensor("attn_out.weight")?;
                let attn_out_b = file.require_tensor("attn_out.bias")?;
                let attn_ln_w = file.require_tensor("attn_ln.weight")?;
                let attn_ln_b = file.require_tensor("attn_ln.bias")?;
                let fc1_w = file.require_tensor("fc1.weight")?;
                let fc1_b = file.require_tensor("fc1.bias")?;
                let ln1_w = file.require_tensor("ln1.weight")?;
                let ln1_b = file.require_tensor("ln1.bias")?;
                let gru_w_ih = file.require_tensor("gru.weight_ih")?;
                let gru_w_hh = file.require_tensor("gru.weight_hh")?;
                let gru_b_ih = file.require_tensor("gru.bias_ih")?;
                let gru_b_hh = file.require_tensor("gru.bias_hh")?;

                if ego_proj_w.dims.len() != 2 {
                    return Err(shape_err(
                        "ego_proj.weight",
                        "2D [d_model, ego_dim]".into(),
                        ego_proj_w,
                    ));
                }
                let d_model = ego_proj_w.dims[0] as usize;
                let ego_dim = ego_proj_w.dims[1] as usize;
                if d_model == 0 || ego_dim == 0 {
                    return Err(shape_err("ego_proj.weight", "dims > 0".into(), ego_proj_w));
                }
                expect_vec(ego_proj_b, "ego_proj.bias", d_model)?;

                if ent_proj_w.dims.len() != 2 || ent_proj_w.dims[0] as usize != d_model {
                    return Err(shape_err(
                        "ent_proj.weight",
                        format!("[{d_model}, entity_dim]"),
                        ent_proj_w,
                    ));
                }
                let entity_dim = ent_proj_w.dims[1] as usize;
                if entity_dim == 0 {
                    return Err(shape_err("ent_proj.weight", "entity_dim > 0".into(), ent_proj_w));
                }
                expect_vec(ent_proj_b, "ent_proj.bias", d_model)?;

                let num_heads = parse_meta_usize(&file.meta, "num_heads").unwrap_or(4);
                if num_heads == 0 || d_model % num_heads != 0 {
                    return Err(shape_err(
                        "attn_qkv.weight",
                        format!("d_model={d_model} divisible by num_heads={num_heads}"),
                        attn_qkv_w,
                    ));
                }
                expect_matrix(attn_qkv_w, "attn_qkv.weight", 3 * d_model, d_model)?;
                expect_vec(attn_qkv_b, "attn_qkv.bias", 3 * d_model)?;
                expect_matrix(attn_out_w, "attn_out.weight", d_model, d_model)?;
                expect_vec(attn_out_b, "attn_out.bias", d_model)?;
                expect_vec(attn_ln_w, "attn_ln.weight", d_model)?;
                expect_vec(attn_ln_b, "attn_ln.bias", d_model)?;

                if fc1_w.dims.len() != 2 {
                    return Err(shape_err(
                        "fc1.weight",
                        "2D [fc1_dim, ego_dim+3*d_model]".into(),
                        fc1_w,
                    ));
                }
                let fc1_dim = fc1_w.dims[0] as usize;
                let trunk_in = ego_dim + 3 * d_model;
                expect_matrix(fc1_w, "fc1.weight", fc1_dim, trunk_in)?;
                expect_vec(fc1_b, "fc1.bias", fc1_dim)?;
                expect_vec(ln1_w, "ln1.weight", fc1_dim)?;
                expect_vec(ln1_b, "ln1.bias", fc1_dim)?;

                if gru_w_ih.dims.len() != 2 || gru_w_ih.dims[0] as usize % 3 != 0 {
                    return Err(shape_err(
                        "gru.weight_ih",
                        "[3*hidden, fc1_dim]".into(),
                        gru_w_ih,
                    ));
                }
                let hidden_dim = gru_w_ih.dims[0] as usize / 3;
                if hidden_dim == 0 || fc1_dim == 0 {
                    return Err(shape_err("gru.weight_ih", "dims > 0".into(), gru_w_ih));
                }
                expect_matrix(gru_w_ih, "gru.weight_ih", 3 * hidden_dim, fc1_dim)?;
                expect_matrix(gru_w_hh, "gru.weight_hh", 3 * hidden_dim, hidden_dim)?;
                expect_vec(gru_b_ih, "gru.bias_ih", 3 * hidden_dim)?;
                expect_vec(gru_b_hh, "gru.bias_hh", 3 * hidden_dim)?;

                (
                    ego_dim,
                    entity_dim,
                    d_model,
                    d_model,
                    num_heads,
                    fc1_dim,
                    hidden_dim,
                    ActorArch::AttnGru(AttnGruWeights {
                        ego_proj_w: ego_proj_w.data.clone(),
                        ego_proj_b: ego_proj_b.data.clone(),
                        ent_proj_w: ent_proj_w.data.clone(),
                        ent_proj_b: ent_proj_b.data.clone(),
                        attn_qkv_w: attn_qkv_w.data.clone(),
                        attn_qkv_b: attn_qkv_b.data.clone(),
                        attn_out_w: attn_out_w.data.clone(),
                        attn_out_b: attn_out_b.data.clone(),
                        attn_ln_w: attn_ln_w.data.clone(),
                        attn_ln_b: attn_ln_b.data.clone(),
                        fc1_w: fc1_w.data.clone(),
                        fc1_b: fc1_b.data.clone(),
                        ln1_w: ln1_w.data.clone(),
                        ln1_b: ln1_b.data.clone(),
                        gru_w_ih: gru_w_ih.data.clone(),
                        gru_w_hh: gru_w_hh.data.clone(),
                        gru_b_ih: gru_b_ih.data.clone(),
                        gru_b_hh: gru_b_hh.data.clone(),
                    }),
                )
            } else {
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

                if ent_fc_w.dims.len() != 2 {
                    return Err(shape_err(
                        "ent_fc.weight",
                        "2D [ent_hidden, entity_dim]".into(),
                        ent_fc_w,
                    ));
                }
                let ent_hidden = ent_fc_w.dims[0] as usize;
                let entity_dim = ent_fc_w.dims[1] as usize;
                expect_vec(ent_fc_b, "ent_fc.bias", ent_hidden)?;

                if fc1_w.dims.len() != 2 {
                    return Err(shape_err(
                        "fc1.weight",
                        "2D [hidden, ego+2*ent_hidden]".into(),
                        fc1_w,
                    ));
                }
                let hidden_dim = fc1_w.dims[0] as usize;
                let fc1_in = fc1_w.dims[1] as usize;
                if fc1_in <= 2 * ent_hidden || ent_hidden == 0 || hidden_dim == 0 || entity_dim == 0
                {
                    return Err(shape_err(
                        "fc1.weight",
                        "in_features > 2*ent_hidden".into(),
                        fc1_w,
                    ));
                }
                let ego_dim = fc1_in - 2 * ent_hidden;
                expect_vec(fc1_b, "fc1.bias", hidden_dim)?;
                expect_vec(ln1_w, "ln1.weight", hidden_dim)?;
                expect_vec(ln1_b, "ln1.bias", hidden_dim)?;
                expect_matrix(fc2_w, "fc2.weight", hidden_dim, hidden_dim)?;
                expect_vec(fc2_b, "fc2.bias", hidden_dim)?;
                expect_vec(ln2_w, "ln2.weight", hidden_dim)?;
                expect_vec(ln2_b, "ln2.bias", hidden_dim)?;

                (
                    ego_dim,
                    entity_dim,
                    ent_hidden,
                    0,
                    0,
                    hidden_dim,
                    hidden_dim,
                    ActorArch::DeepSets(DeepSetsWeights {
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
                    }),
                )
            };

        let head_rows =
            |w: &'static str, b: &'static str, wt: &Tensor, bt: &Tensor| -> Result<usize, WeightError> {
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
        let num_power =
            head_rows("head_power.weight", "head_power.bias", head_power_w, head_power_b)?;

        Ok(Self {
            ego_dim,
            entity_dim,
            ent_hidden,
            d_model,
            num_heads,
            fc1_dim,
            hidden_dim,
            num_kinds,
            num_dirs,
            num_sprint,
            num_power,
            meta: file.meta.clone(),
            simd: has_fast_dot(),
            arch,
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

    pub fn arch_name(&self) -> &'static str {
        match self.arch {
            ActorArch::DeepSets(_) => "deepsets",
            ActorArch::AttnGru(_) => "attn_gru",
        }
    }

    pub fn is_recurrent(&self) -> bool {
        matches!(self.arch, ActorArch::AttnGru(_))
    }

    pub fn hidden_state_dim(&self) -> usize {
        if self.is_recurrent() {
            self.hidden_dim
        } else {
            0
        }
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
        let trunk = match &self.arch {
            ActorArch::DeepSets(w) => {
                w.ent_fc_w.len()
                    + w.ent_fc_b.len()
                    + w.fc1_w.len()
                    + w.fc1_b.len()
                    + w.ln1_w.len()
                    + w.ln1_b.len()
                    + w.fc2_w.len()
                    + w.fc2_b.len()
                    + w.ln2_w.len()
                    + w.ln2_b.len()
            }
            ActorArch::AttnGru(w) => {
                w.ego_proj_w.len()
                    + w.ego_proj_b.len()
                    + w.ent_proj_w.len()
                    + w.ent_proj_b.len()
                    + w.attn_qkv_w.len()
                    + w.attn_qkv_b.len()
                    + w.attn_out_w.len()
                    + w.attn_out_b.len()
                    + w.attn_ln_w.len()
                    + w.attn_ln_b.len()
                    + w.fc1_w.len()
                    + w.fc1_b.len()
                    + w.ln1_w.len()
                    + w.ln1_b.len()
                    + w.gru_w_ih.len()
                    + w.gru_w_hh.len()
                    + w.gru_b_ih.len()
                    + w.gru_b_hh.len()
            }
        };
        trunk
            + self.head_kind_w.len()
            + self.head_kind_b.len()
            + self.head_dir_w.len()
            + self.head_dir_b.len()
            + self.head_sprint_w.len()
            + self.head_sprint_b.len()
            + self.head_power_w.len()
            + self.head_power_b.len()
    }

    /// 导出为 `.kbm` 文件结构（用于端侧自学习进化后的持久化落盘）。
    pub fn to_kbm(&self, meta: impl Into<String>) -> KbmFile {
        let meta_in = meta.into();
        let hd = self.hidden_dim as u32;
        let ed = self.entity_dim as u32;
        let (final_meta, mut tensors) = match &self.arch {
            ActorArch::DeepSets(w) => {
                let eh = self.ent_hidden as u32;
                let fc1_in = (self.ego_dim + 2 * self.ent_hidden) as u32;
                (
                    meta_in,
                    vec![
                        Tensor::new("ent_fc.weight", vec![eh, ed], w.ent_fc_w.clone()),
                        Tensor::new("ent_fc.bias", vec![eh], w.ent_fc_b.clone()),
                        Tensor::new("fc1.weight", vec![hd, fc1_in], w.fc1_w.clone()),
                        Tensor::new("fc1.bias", vec![hd], w.fc1_b.clone()),
                        Tensor::new("ln1.weight", vec![hd], w.ln1_w.clone()),
                        Tensor::new("ln1.bias", vec![hd], w.ln1_b.clone()),
                        Tensor::new("fc2.weight", vec![hd, hd], w.fc2_w.clone()),
                        Tensor::new("fc2.bias", vec![hd], w.fc2_b.clone()),
                        Tensor::new("ln2.weight", vec![hd], w.ln2_w.clone()),
                        Tensor::new("ln2.bias", vec![hd], w.ln2_b.clone()),
                    ],
                )
            }
            ActorArch::AttnGru(w) => {
                let dm = self.d_model as u32;
                let eg = self.ego_dim as u32;
                let f1 = self.fc1_dim as u32;
                let trunk_in = (self.ego_dim + 3 * self.d_model) as u32;
                let m = upsert_meta_kv(
                    &meta_in,
                    &[
                        ("arch", "attn_gru".to_string()),
                        ("num_heads", self.num_heads.to_string()),
                    ],
                );
                (
                    m,
                    vec![
                        Tensor::new("ego_proj.weight", vec![dm, eg], w.ego_proj_w.clone()),
                        Tensor::new("ego_proj.bias", vec![dm], w.ego_proj_b.clone()),
                        Tensor::new("ent_proj.weight", vec![dm, ed], w.ent_proj_w.clone()),
                        Tensor::new("ent_proj.bias", vec![dm], w.ent_proj_b.clone()),
                        Tensor::new("attn_qkv.weight", vec![3 * dm, dm], w.attn_qkv_w.clone()),
                        Tensor::new("attn_qkv.bias", vec![3 * dm], w.attn_qkv_b.clone()),
                        Tensor::new("attn_out.weight", vec![dm, dm], w.attn_out_w.clone()),
                        Tensor::new("attn_out.bias", vec![dm], w.attn_out_b.clone()),
                        Tensor::new("attn_ln.weight", vec![dm], w.attn_ln_w.clone()),
                        Tensor::new("attn_ln.bias", vec![dm], w.attn_ln_b.clone()),
                        Tensor::new("fc1.weight", vec![f1, trunk_in], w.fc1_w.clone()),
                        Tensor::new("fc1.bias", vec![f1], w.fc1_b.clone()),
                        Tensor::new("ln1.weight", vec![f1], w.ln1_w.clone()),
                        Tensor::new("ln1.bias", vec![f1], w.ln1_b.clone()),
                        Tensor::new("gru.weight_ih", vec![3 * hd, f1], w.gru_w_ih.clone()),
                        Tensor::new("gru.weight_hh", vec![3 * hd, hd], w.gru_w_hh.clone()),
                        Tensor::new("gru.bias_ih", vec![3 * hd], w.gru_b_ih.clone()),
                        Tensor::new("gru.bias_hh", vec![3 * hd], w.gru_b_hh.clone()),
                    ],
                )
            }
        };
        tensors.extend([
            Tensor::new("head_kind.weight", vec![self.num_kinds as u32, hd], self.head_kind_w.clone()),
            Tensor::new("head_kind.bias", vec![self.num_kinds as u32], self.head_kind_b.clone()),
            Tensor::new("head_dir.weight", vec![self.num_dirs as u32, hd], self.head_dir_w.clone()),
            Tensor::new("head_dir.bias", vec![self.num_dirs as u32], self.head_dir_b.clone()),
            Tensor::new("head_sprint.weight", vec![self.num_sprint as u32, hd], self.head_sprint_w.clone()),
            Tensor::new("head_sprint.bias", vec![self.num_sprint as u32], self.head_sprint_b.clone()),
            Tensor::new("head_power.weight", vec![self.num_power as u32, hd], self.head_power_w.clone()),
            Tensor::new("head_power.bias", vec![self.num_power as u32], self.head_power_b.clone()),
        ]);
        KbmFile::new(final_meta, tensors)
    }

    pub(crate) fn heads(&self) -> ([&[f32]; 4], [&[f32]; 4]) {
        (
            [&self.head_kind_w, &self.head_dir_w, &self.head_sprint_w, &self.head_power_w],
            [&self.head_kind_b, &self.head_dir_b, &self.head_sprint_b, &self.head_power_b],
        )
    }

    pub(crate) fn heads_mut(&mut self) -> ([&mut [f32]; 4], [&mut [f32]; 4]) {
        (
            [
                &mut self.head_kind_w,
                &mut self.head_dir_w,
                &mut self.head_sprint_w,
                &mut self.head_power_w,
            ],
            [
                &mut self.head_kind_b,
                &mut self.head_dir_b,
                &mut self.head_sprint_b,
                &mut self.head_power_b,
            ],
        )
    }

    /// 批量前向：`n` 个球员并行推理，输出拼接 logits（kind 已按 action_mask 掩码为 -1e9）。
    ///
    /// 循环网络（`AttnGru`）在本入口使用零初始隐状态。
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
        self.forward_batch_recurrent(
            ego, entities, entity_mask, action_mask, None, n, out, None, scratch,
        );
    }

    /// 与 `forward_batch` 相同，同时可选把每名球员的顶层隐状态（`h2` 或 `h_next`）写入 `out_h2`。
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_with_hidden(
        &self,
        ego: &[f32],
        entities: &[f32],
        entity_mask: &[u8],
        action_mask: &[u8],
        n: usize,
        out: &mut [f32],
        out_h2: Option<&mut [f32]>,
        scratch: &mut ActorScratch,
    ) {
        self.forward_batch_recurrent(
            ego, entities, entity_mask, action_mask, None, n, out, out_h2, scratch,
        );
    }

    /// 统一循环/前馈批量前向核（热路径零堆分配）。
    ///
    /// - `h_in`: `Some([n * hidden_dim])` 传入上一帧 GRU 隐状态；`None` 视作全零；`DeepSets` 忽略此项。
    /// - `out_h_next`: `Some([n * hidden_dim])` 写出本步输出头输入特征（`DeepSets` 为 `h2`，`AttnGru` 为 `h_next`）。
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_recurrent(
        &self,
        ego: &[f32],
        entities: &[f32],
        entity_mask: &[u8],
        action_mask: &[u8],
        h_in: Option<&[f32]>,
        n: usize,
        out: &mut [f32],
        mut out_h_next: Option<&mut [f32]>,
        scratch: &mut ActorScratch,
    ) {
        let o = self.out_offsets();
        let ent_stride = MAX_ENTITIES * self.entity_dim;
        assert_eq!(ego.len(), n * self.ego_dim, "ego buffer length mismatch");
        assert_eq!(entities.len(), n * ent_stride, "entities buffer length mismatch");
        assert_eq!(entity_mask.len(), n * MAX_ENTITIES, "entity_mask buffer length mismatch");
        assert_eq!(action_mask.len(), n * self.num_kinds, "action_mask buffer length mismatch");
        assert_eq!(out.len(), n * o.out_dim, "out buffer length mismatch");
        if let Some(hin) = h_in {
            assert_eq!(hin.len(), n * self.hidden_dim, "h_in buffer length mismatch");
        }
        if let Some(hbuf) = out_h_next.as_deref() {
            assert_eq!(hbuf.len(), n * self.hidden_dim, "out_h_next buffer length mismatch");
        }
        scratch.prepare(self);
        let simd = self.simd;

        for i in 0..n {
            let ego_row = &ego[i * self.ego_dim..(i + 1) * self.ego_dim];
            let ent_base = i * ent_stride;
            let mask_row = &entity_mask[i * MAX_ENTITIES..(i + 1) * MAX_ENTITIES];
            let am_row = &action_mask[i * self.num_kinds..(i + 1) * self.num_kinds];
            let out_row = &mut out[i * o.out_dim..(i + 1) * o.out_dim];

            match &self.arch {
                ActorArch::DeepSets(w) => {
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
                        dense_relu(row, &w.ent_fc_w, &w.ent_fc_b, &mut scratch.tmp_ent, simd);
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

                    dense(&scratch.trunk, &w.fc1_w, &w.fc1_b, &mut scratch.hidden, simd);
                    layer_norm(&mut scratch.hidden, &w.ln1_w, &w.ln1_b);
                    for v in scratch.hidden.iter_mut() {
                        *v = v.tanh();
                    }
                    dense(&scratch.hidden, &w.fc2_w, &w.fc2_b, &mut scratch.h2, simd);
                    layer_norm(&mut scratch.h2, &w.ln2_w, &w.ln2_b);
                    for v in scratch.h2.iter_mut() {
                        *v = v.tanh();
                    }
                }
                ActorArch::AttnGru(w) => {
                    let dm = self.d_model;
                    let nh = self.num_heads;
                    let dk = dm / nh;
                    let scale = 1.0 / (dk as f32).sqrt();

                    // 1) Tokenization（仅活跃实体，token 0 始终为 ego）
                    scratch.active_tokens.clear();
                    scratch.active_tokens.push(0);
                    dense_relu(ego_row, &w.ego_proj_w, &w.ego_proj_b, &mut scratch.tokens[..dm], simd);
                    for e in 0..MAX_ENTITIES {
                        if mask_row[e] == 0 {
                            continue;
                        }
                        let tok_idx = scratch.active_tokens.len();
                        scratch.active_tokens.push(1 + e as u8);
                        let row = &entities[ent_base + e * self.entity_dim
                            ..ent_base + (e + 1) * self.entity_dim];
                        let dst = &mut scratch.tokens[tok_idx * dm..(tok_idx + 1) * dm];
                        dense_relu(row, &w.ent_proj_w, &w.ent_proj_b, dst, simd);
                    }
                    let seq_len = scratch.active_tokens.len();
                    let qkv_stride = 3 * dm;

                    // 2) QKV 投影（4 token 分块复用权重行）
                    dense_batched(
                        &scratch.tokens[..seq_len * dm],
                        dm,
                        seq_len,
                        &w.attn_qkv_w,
                        &w.attn_qkv_b,
                        &mut scratch.qkv[..seq_len * qkv_stride],
                        qkv_stride,
                        simd,
                    );

                    // 3) Masked Multi-Head Self-Attention
                    let scores = &mut scratch.attn_scores[..seq_len];
                    for a in 0..seq_len {
                        let ctx_row = &mut scratch.ctx[a * dm..(a + 1) * dm];
                        ctx_row.fill(0.0);
                        let q_base = a * qkv_stride;
                        for h in 0..nh {
                            let q_slice = &scratch.qkv[q_base + h * dk..q_base + (h + 1) * dk];
                            let mut max_s = f32::NEG_INFINITY;
                            for b in 0..seq_len {
                                let k_base = b * qkv_stride + dm + h * dk;
                                let k_slice = &scratch.qkv[k_base..k_base + dk];
                                let s = dot_tiny(q_slice, k_slice) * scale;
                                scores[b] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for b in 0..seq_len {
                                let e = (scores[b] - max_s).exp();
                                scores[b] = e;
                                sum_e += e;
                            }
                            let inv_sum = 1.0 / sum_e.max(1e-12);
                            let out_head = &mut ctx_row[h * dk..(h + 1) * dk];
                            for b in 0..seq_len {
                                let p = scores[b] * inv_sum;
                                let v_base = b * qkv_stride + 2 * dm + h * dk;
                                let v_slice = &scratch.qkv[v_base..v_base + dk];
                                for c in 0..dk {
                                    out_head[c] += p * v_slice[c];
                                }
                            }
                        }
                    }

                    // 4) Residual + Post-LN + 置换不变读出 [ego, ego_attn, mate_pool, opp_pool]
                    // 批量投影 attn_out（复用权重行），结果暂存于 scratch.qkv[..seq_len*dm]
                    dense_batched(
                        &scratch.ctx[..seq_len * dm],
                        dm,
                        seq_len,
                        &w.attn_out_w,
                        &w.attn_out_b,
                        &mut scratch.qkv[..seq_len * dm],
                        dm,
                        simd,
                    );
                    let (trunk_ego, trunk_rest) = scratch.trunk.split_at_mut(self.ego_dim);
                    trunk_ego.copy_from_slice(ego_row);
                    trunk_rest.fill(0.0);
                    let (ego_attn_dst, pools_dst) = trunk_rest.split_at_mut(dm);
                    let (mate_pool, opp_pool) = pools_dst.split_at_mut(dm);

                    let mut mate_cnt = 0.0f32;
                    let mut opp_cnt = 0.0f32;
                    for a in 0..seq_len {
                        let proj = &scratch.qkv[a * dm..(a + 1) * dm];
                        let tok = &scratch.tokens[a * dm..(a + 1) * dm];
                        for c in 0..dm {
                            scratch.attn_out[c] = proj[c] + tok[c];
                        }
                        layer_norm(&mut scratch.attn_out, &w.attn_ln_w, &w.attn_ln_b);
                        if a == 0 {
                            ego_attn_dst.copy_from_slice(&scratch.attn_out);
                        } else {
                            let orig_e = (scratch.active_tokens[a] - 1) as usize;
                            if orig_e < MATE_SLOTS {
                                for c in 0..dm {
                                    mate_pool[c] += scratch.attn_out[c];
                                }
                                mate_cnt += 1.0;
                            } else {
                                for c in 0..dm {
                                    opp_pool[c] += scratch.attn_out[c];
                                }
                                opp_cnt += 1.0;
                            }
                        }
                    }
                    let mate_denom = mate_cnt.max(1.0);
                    let opp_denom = opp_cnt.max(1.0);
                    for c in 0..dm {
                        mate_pool[c] /= mate_denom;
                        opp_pool[c] /= opp_denom;
                    }

                    // 5) fc1 + LN + tanh -> GRUCell (exact PyTorch gate order r, z, n)
                    dense(&scratch.trunk, &w.fc1_w, &w.fc1_b, &mut scratch.hidden, simd);
                    layer_norm(&mut scratch.hidden, &w.ln1_w, &w.ln1_b);
                    for v in scratch.hidden.iter_mut() {
                        *v = v.tanh();
                    }

                    let hd = self.hidden_dim;
                    let h_prev = match h_in {
                        Some(buf) => &buf[i * hd..(i + 1) * hd],
                        None => &scratch.h_zero[..hd],
                    };
                    dense(&scratch.hidden, &w.gru_w_ih, &w.gru_b_ih, &mut scratch.gru_gi, simd);
                    dense(h_prev, &w.gru_w_hh, &w.gru_b_hh, &mut scratch.gru_gh, simd);
                    for j in 0..hd {
                        let r = sigmoid(scratch.gru_gi[j] + scratch.gru_gh[j]);
                        let z = sigmoid(scratch.gru_gi[hd + j] + scratch.gru_gh[hd + j]);
                        let n_gate =
                            (scratch.gru_gi[2 * hd + j] + r * scratch.gru_gh[2 * hd + j]).tanh();
                        scratch.h2[j] = (1.0 - z) * n_gate + z * h_prev[j];
                    }
                }
            }

            // 可选保存顶层隐层（供 GRU 记忆传递 / 端侧自学习头微调）
            if let Some(hbuf) = out_h_next.as_deref_mut() {
                hbuf[i * self.hidden_dim..(i + 1) * self.hidden_dim].copy_from_slice(&scratch.h2);
            }

            // 四个因子化头
            dense(&scratch.h2, &self.head_dir_w, &self.head_dir_b, &mut out_row[o.dir..o.sprint], simd);
            dense(&scratch.h2, &self.head_sprint_w, &self.head_sprint_b, &mut out_row[o.sprint..o.power], simd);
            dense(&scratch.h2, &self.head_power_w, &self.head_power_b, &mut out_row[o.power..o.out_dim], simd);
            dense(&scratch.h2, &self.head_kind_w, &self.head_kind_b, &mut out_row[o.kind..o.dir], simd);

            // kind 动作掩码（与 Python 端一致：整行全非法时回退 kind 0 合法）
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

/// 推理复用缓冲（热路径零分配）。
#[derive(Debug, Clone, Default)]
pub struct ActorScratch {
    tmp_ent: Vec<f32>,
    trunk: Vec<f32>,
    hidden: Vec<f32>,
    h2: Vec<f32>,
    // AttnGru 专用（DeepSets 下保持空 Vec，零额外内存）
    active_tokens: Vec<u8>,
    tokens: Vec<f32>,
    qkv: Vec<f32>,
    attn_scores: Vec<f32>,
    ctx: Vec<f32>,
    attn_out: Vec<f32>,
    gru_gi: Vec<f32>,
    gru_gh: Vec<f32>,
    h_zero: Vec<f32>,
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
        match net.arch {
            ActorArch::DeepSets(_) => {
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
            ActorArch::AttnGru(_) => {
                let max_seq = 1 + MAX_ENTITIES;
                let dm = net.d_model;
                let trunk_len = net.ego_dim + 3 * dm;
                if self.trunk.len() != trunk_len {
                    self.trunk.resize(trunk_len, 0.0);
                }
                if self.hidden.len() != net.fc1_dim {
                    self.hidden.resize(net.fc1_dim, 0.0);
                }
                if self.h2.len() != net.hidden_dim {
                    self.h2.resize(net.hidden_dim, 0.0);
                }
                if self.active_tokens.capacity() < max_seq {
                    self.active_tokens.reserve(max_seq - self.active_tokens.capacity());
                }
                if self.tokens.len() != max_seq * dm {
                    self.tokens.resize(max_seq * dm, 0.0);
                }
                if self.qkv.len() != max_seq * 3 * dm {
                    self.qkv.resize(max_seq * 3 * dm, 0.0);
                }
                if self.attn_scores.len() != max_seq {
                    self.attn_scores.resize(max_seq, 0.0);
                }
                if self.ctx.len() != max_seq * dm {
                    self.ctx.resize(max_seq * dm, 0.0);
                }
                if self.attn_out.len() != dm {
                    self.attn_out.resize(dm, 0.0);
                }
                if self.gru_gi.len() != 3 * net.hidden_dim {
                    self.gru_gi.resize(3 * net.hidden_dim, 0.0);
                }
                if self.gru_gh.len() != 3 * net.hidden_dim {
                    self.gru_gh.resize(3 * net.hidden_dim, 0.0);
                }
                if self.h_zero.len() != net.hidden_dim {
                    self.h_zero.resize(net.hidden_dim, 0.0);
                }
            }
        }
    }

    /// 当前缓冲容量快照（用于验证热路径零再分配）。
    pub fn capacities(&self) -> [usize; 4] {
        [self.tmp_ent.capacity(), self.trunk.capacity(), self.hidden.capacity(), self.h2.capacity()]
    }

    /// 全量缓冲容量快照（含 Attention + GRU 缓冲）。
    pub fn all_capacities(&self) -> [usize; 12] {
        [
            self.tmp_ent.capacity(),
            self.trunk.capacity(),
            self.hidden.capacity(),
            self.h2.capacity(),
            self.active_tokens.capacity(),
            self.tokens.capacity(),
            self.qkv.capacity(),
            self.attn_scores.capacity(),
            self.ctx.capacity(),
            self.attn_out.capacity(),
            self.gru_gi.capacity(),
            self.gru_gh.capacity(),
        ]
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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

#[inline(always)]
fn dot_tiny(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    if a.len() == 8 {
        return ((a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3]))
            + ((a[4] * b[4] + a[5] * b[5]) + (a[6] * b[6] + a[7] * b[7]));
    }
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

/// `out = x @ W^T + b`（4 行权重分块复用 `x` 加载，显著降低 L1/调度开销）。
#[inline]
fn dense(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], simd: bool) {
    let in_dim = x.len();
    let out_dim = out.len();
    debug_assert_eq!(w.len(), out_dim * in_dim);
    debug_assert_eq!(b.len(), out_dim);
    #[cfg(target_arch = "x86_64")]
    if simd && in_dim >= 8 {
        // SAFETY: 调用方仅在运行时探测到 avx2+fma 时令 `simd == true`。
        unsafe {
            dense_4w_avx2_fma(x, w, b, out);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if simd && in_dim >= 4 {
        // SAFETY: aarch64 默认支持 NEON。
        unsafe {
            dense_4w_neon(x, w, b, out);
        }
        return;
    }
    let mut r = 0usize;
    while r + 4 <= out_dim {
        let base = r * in_dim;
        let (d0, d1, d2, d3) = dot4w(
            x,
            &w[base..base + in_dim],
            &w[base + in_dim..base + 2 * in_dim],
            &w[base + 2 * in_dim..base + 3 * in_dim],
            &w[base + 3 * in_dim..base + 4 * in_dim],
            simd,
        );
        out[r] = b[r] + d0;
        out[r + 1] = b[r + 1] + d1;
        out[r + 2] = b[r + 2] + d2;
        out[r + 3] = b[r + 3] + d3;
        r += 4;
    }
    while r < out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        out[r] = b[r] + dot_dispatch(row, x, simd);
        r += 1;
    }
}

/// 批量矩阵乘：`out[b, :] = x[b, :] @ W^T + b`（4 输入行共享一次权重行读取，保持逐行精确 FMA）。
#[inline]
#[allow(clippy::too_many_arguments)]
fn dense_batched(
    x: &[f32],
    in_dim: usize,
    batch: usize,
    w: &[f32],
    b: &[f32],
    out: &mut [f32],
    out_dim: usize,
    simd: bool,
) {
    debug_assert_eq!(x.len(), batch * in_dim);
    debug_assert_eq!(w.len(), out_dim * in_dim);
    debug_assert_eq!(b.len(), out_dim);
    debug_assert_eq!(out.len(), batch * out_dim);

    #[cfg(target_arch = "x86_64")]
    if simd && in_dim >= 8 {
        // SAFETY: 调用方仅在运行时探测到 avx2+fma 时令 `simd == true`。
        unsafe {
            let mut bi = 0usize;
            while bi + 4 <= batch {
                let x0 = &x[bi * in_dim..(bi + 1) * in_dim];
                let x1 = &x[(bi + 1) * in_dim..(bi + 2) * in_dim];
                let x2 = &x[(bi + 2) * in_dim..(bi + 3) * in_dim];
                let x3 = &x[(bi + 3) * in_dim..(bi + 4) * in_dim];
                for (r, w_row) in w.chunks_exact(in_dim).enumerate() {
                    let (s0, s1, s2, s3) = dot4x_avx2_fma(w_row, x0, x1, x2, x3);
                    let bias = b[r];
                    out[bi * out_dim + r] = bias + s0;
                    out[(bi + 1) * out_dim + r] = bias + s1;
                    out[(bi + 2) * out_dim + r] = bias + s2;
                    out[(bi + 3) * out_dim + r] = bias + s3;
                }
                bi += 4;
            }
            while bi < batch {
                let xi = &x[bi * in_dim..(bi + 1) * in_dim];
                let oi = &mut out[bi * out_dim..(bi + 1) * out_dim];
                dense_4w_avx2_fma(xi, w, b, oi);
                bi += 1;
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if simd && in_dim >= 4 {
        // SAFETY: aarch64 默认支持 NEON。
        unsafe {
            let mut bi = 0usize;
            while bi + 4 <= batch {
                let x0 = &x[bi * in_dim..(bi + 1) * in_dim];
                let x1 = &x[(bi + 1) * in_dim..(bi + 2) * in_dim];
                let x2 = &x[(bi + 2) * in_dim..(bi + 3) * in_dim];
                let x3 = &x[(bi + 3) * in_dim..(bi + 4) * in_dim];
                for (r, w_row) in w.chunks_exact(in_dim).enumerate() {
                    let (s0, s1, s2, s3) = dot4x_neon(w_row, x0, x1, x2, x3);
                    let bias = b[r];
                    out[bi * out_dim + r] = bias + s0;
                    out[(bi + 1) * out_dim + r] = bias + s1;
                    out[(bi + 2) * out_dim + r] = bias + s2;
                    out[(bi + 3) * out_dim + r] = bias + s3;
                }
                bi += 4;
            }
            while bi < batch {
                let xi = &x[bi * in_dim..(bi + 1) * in_dim];
                let oi = &mut out[bi * out_dim..(bi + 1) * out_dim];
                dense_4w_neon(xi, w, b, oi);
                bi += 1;
            }
            return;
        }
    }
    for bi in 0..batch {
        dense(
            &x[bi * in_dim..(bi + 1) * in_dim],
            w,
            b,
            &mut out[bi * out_dim..(bi + 1) * out_dim],
            simd,
        );
    }
}

#[inline]
fn dot4w(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32], simd: bool) -> (f32, f32, f32, f32) {
    (
        dot_dispatch(w0, x, simd),
        dot_dispatch(w1, x, simd),
        dot_dispatch(w2, x, simd),
        dot_dispatch(w3, x, simd),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), v);
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dense_4w_avx2_fma(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let in_dim = x.len();
    let out_dim = out.len();
    let xp = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= out_dim {
        let w0 = w.as_ptr().add(r * in_dim);
        let w1 = w0.add(in_dim);
        let w2 = w1.add(in_dim);
        let w3 = w2.add(in_dim);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= in_dim {
            let xv = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(i)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(i)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(i)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(i)), xv, a3);
            i += 8;
        }
        let mut s0 = hsum256_ps(a0);
        let mut s1 = hsum256_ps(a1);
        let mut s2 = hsum256_ps(a2);
        let mut s3 = hsum256_ps(a3);
        while i < in_dim {
            let xv = *xp.add(i);
            s0 += *w0.add(i) * xv;
            s1 += *w1.add(i) * xv;
            s2 += *w2.add(i) * xv;
            s3 += *w3.add(i) * xv;
            i += 1;
        }
        out[r] = b[r] + s0;
        out[r + 1] = b[r + 1] + s1;
        out[r + 2] = b[r + 2] + s2;
        out[r + 3] = b[r + 3] + s3;
        r += 4;
    }
    while r < out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        out[r] = b[r] + dot_avx2_fma(row, x);
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4x_avx2_fma(
    w: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let n = w.len();
    let wp = w.as_ptr();
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let p3 = x3.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let wv = _mm256_loadu_ps(wp.add(i));
        a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p0.add(i)), a0);
        a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p1.add(i)), a1);
        a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p2.add(i)), a2);
        a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(p3.add(i)), a3);
        i += 8;
    }
    let mut s0 = hsum256_ps(a0);
    let mut s1 = hsum256_ps(a1);
    let mut s2 = hsum256_ps(a2);
    let mut s3 = hsum256_ps(a3);
    while i < n {
        let wv = *wp.add(i);
        s0 += wv * *p0.add(i);
        s1 += wv * *p1.add(i);
        s2 += wv * *p2.add(i);
        s3 += wv * *p3.add(i);
        i += 1;
    }
    (s0, s1, s2, s3)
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

/// aarch64 NEON 4 行分块矩阵乘（4 行权重复用同一次 `x` 向量加载，降低 Cortex-A53 带宽压力）。
#[cfg(target_arch = "aarch64")]
unsafe fn dense_4w_neon(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let in_dim = x.len();
    let out_dim = out.len();
    let xp = x.as_ptr();
    let mut r = 0usize;
    while r + 4 <= out_dim {
        let w0 = w.as_ptr().add(r * in_dim);
        let w1 = w0.add(in_dim);
        let w2 = w1.add(in_dim);
        let w3 = w2.add(in_dim);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= in_dim {
            let xv = vld1q_f32(xp.add(i));
            a0 = vfmaq_f32(a0, vld1q_f32(w0.add(i)), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(w1.add(i)), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(w2.add(i)), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(w3.add(i)), xv);
            i += 4;
        }
        let mut s0 = vaddvq_f32(a0);
        let mut s1 = vaddvq_f32(a1);
        let mut s2 = vaddvq_f32(a2);
        let mut s3 = vaddvq_f32(a3);
        while i < in_dim {
            let xv = *xp.add(i);
            s0 += *w0.add(i) * xv;
            s1 += *w1.add(i) * xv;
            s2 += *w2.add(i) * xv;
            s3 += *w3.add(i) * xv;
            i += 1;
        }
        out[r] = b[r] + s0;
        out[r + 1] = b[r + 1] + s1;
        out[r + 2] = b[r + 2] + s2;
        out[r + 3] = b[r + 3] + s3;
        r += 4;
    }
    while r < out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        out[r] = b[r] + dot_neon(row, x);
        r += 1;
    }
}

/// aarch64 NEON 4 路批量点积（4 名球员共享同一次权重行读取，大幅减少内存流式带宽）。
#[cfg(target_arch = "aarch64")]
unsafe fn dot4x_neon(
    w: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> (f32, f32, f32, f32) {
    use std::arch::aarch64::*;
    let n = w.len();
    let wp = w.as_ptr();
    let p0 = x0.as_ptr();
    let p1 = x1.as_ptr();
    let p2 = x2.as_ptr();
    let p3 = x3.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let wv = vld1q_f32(wp.add(i));
        a0 = vfmaq_f32(a0, wv, vld1q_f32(p0.add(i)));
        a1 = vfmaq_f32(a1, wv, vld1q_f32(p1.add(i)));
        a2 = vfmaq_f32(a2, wv, vld1q_f32(p2.add(i)));
        a3 = vfmaq_f32(a3, wv, vld1q_f32(p3.add(i)));
        i += 4;
    }
    let mut s0 = vaddvq_f32(a0);
    let mut s1 = vaddvq_f32(a1);
    let mut s2 = vaddvq_f32(a2);
    let mut s3 = vaddvq_f32(a3);
    while i < n {
        let wv = *wp.add(i);
        s0 += wv * *p0.add(i);
        s1 += wv * *p1.add(i);
        s2 += wv * *p2.add(i);
        s3 += wv * *p3.add(i);
        i += 1;
    }
    (s0, s1, s2, s3)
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

    /// 与 `DeepSetsActor`/`AttentionGruActor` 确定性解码等价：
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

    /// 贪心解码并返回与 Python 端条件门控一致的联合 `log_prob`。
    pub fn greedy_with_logprob(net: &ActorNet, logits: &[f32]) -> (Self, f32) {
        let act = Self::from_logits(net, logits);
        let lp = conditional_joint_logprob(net, logits, act);
        (act, lp)
    }

    /// 按温度 `temp` 从四个条件头采样动作并返回联合 `log_prob`（`temp <= 0` 回退贪心）。
    pub fn sample_from_logits(
        net: &ActorNet,
        logits: &[f32],
        temp: f32,
        rng: &mut ChaCha8Rng,
    ) -> (Self, f32) {
        if temp <= 0.0 {
            return Self::greedy_with_logprob(net, logits);
        }
        let o = net.out_offsets();
        let inv_t = 1.0 / temp.max(0.05);
        let (kind_i, lp_k) = sample_softmax(&logits[o.kind..o.dir], inv_t, rng);
        let (dir_i, lp_d) = sample_softmax(&logits[o.dir..o.sprint], inv_t, rng);
        let (spr_i, lp_s) = sample_softmax(&logits[o.sprint..o.power], inv_t, rng);
        let (pwr_i, lp_p) = sample_softmax(&logits[o.power..o.out_dim], inv_t, rng);

        let kind = kind_i as u8;
        let move_dir = dir_i as u8;
        let use_sprint = kind == 0 || kind == 5;
        let use_power = (1..=4).contains(&kind);
        let flags = if use_sprint && spr_i == 1 { FLAG_SPRINT } else { 0 };
        let param = if use_power { pwr_i as u8 } else { 1 };
        let lp = lp_k
            + lp_d
            + if use_sprint { lp_s } else { 0.0 }
            + if use_power { lp_p } else { 0.0 };
        (Self { kind, move_dir, flags, param }, lp)
    }
}

pub(crate) fn log_softmax_probs(logits: &[f32], inv_t: f32, out: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        let s = v * inv_t;
        if s > max_v {
            max_v = s;
        }
    }
    let mut sum = 0.0f32;
    for (o, &v) in out.iter_mut().zip(logits.iter()) {
        let e = (v * inv_t - max_v).exp();
        *o = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-12);
    for o in out.iter_mut() {
        *o *= inv;
    }
}

fn sample_softmax(logits: &[f32], inv_t: f32, rng: &mut ChaCha8Rng) -> (usize, f32) {
    let mut probs = [0.0f32; 32];
    debug_assert!(logits.len() <= probs.len());
    let n = logits.len();
    log_softmax_probs(logits, inv_t, &mut probs[..n]);
    let u = rng.f32();
    let mut acc = 0.0f32;
    let mut chosen = n - 1;
    for i in 0..n {
        acc += probs[i];
        if u <= acc {
            chosen = i;
            break;
        }
    }
    (chosen, probs[chosen].max(1e-12).ln())
}

fn conditional_joint_logprob(net: &ActorNet, logits: &[f32], act: PolicyAction) -> f32 {
    let o = net.out_offsets();
    let mut probs = [0.0f32; 32];
    let log_p = |slice: &[f32], idx: usize, buf: &mut [f32]| -> f32 {
        let n = slice.len();
        log_softmax_probs(slice, 1.0, &mut buf[..n]);
        buf[idx.min(n - 1)].max(1e-12).ln()
    };
    let lk = log_p(&logits[o.kind..o.dir], act.kind as usize, &mut probs);
    let ld = log_p(&logits[o.dir..o.sprint], act.move_dir as usize, &mut probs);
    let use_sprint = act.kind == 0 || act.kind == 5;
    let use_power = (1..=4).contains(&act.kind);
    let ls = if use_sprint {
        log_p(&logits[o.sprint..o.power], (act.flags & FLAG_SPRINT) as usize, &mut probs)
    } else {
        0.0
    };
    let lp = if use_power {
        log_p(&logits[o.power..o.out_dim], (act.param & 0x03) as usize, &mut probs)
    } else {
        0.0
    };
    lk + ld + ls + lp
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
