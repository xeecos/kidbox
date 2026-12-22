//! `football-ai-runtime`：纯 Rust 本地批量推理与分层控制运行时（零外部依赖，无 C++）。
//!
//! 组成：
//! - [`weights`]：`.kbm` 扁平二进制权重格式（`KBM1`：meta + 命名 f32 张量，行主序）；
//! - [`nn`]：DeepSets Actor 批量前向推理核（Entity MLP + 掩码均值池化 + LN/MLP + 4 头），
//!   热路径零堆分配，逐算子与 PyTorch `training/models/baseline_actor_critic.py` 对齐；
//! - [`controller`]：`NeuralController`，把 `MatchSim` 的 `obs_v1` 观测喂给批量推理并产出
//!   与训练端逐位一致的 `[kind, move_dir, flags, param]` 语义动作；
//! - [`roster`]：`.kbm` 资产清单/检索（为多难度与风格权重打包预留）。
//!
//! 设计约束：仅依赖纯 Rust 的 `football-core`，可直接 `cargo check --target
//! aarch64-unknown-linux-gnu -p football-ai-runtime` 面向 RK3528 交叉编译。

pub mod controller;
pub mod nn;
pub mod roster;
pub mod weights;

pub use controller::NeuralController;
pub use nn::{ActorNet, ActorScratch, HeadOffsets, PolicyAction};
pub use roster::{inspect_kbm, list_models, load_model, resolve_model, ModelInfo};
pub use weights::{KbmFile, Tensor, WeightError, KBM_MAGIC, KBM_VERSION};
