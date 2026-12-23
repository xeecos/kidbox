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

pub mod cmaes;
pub mod controller;
pub mod learner;
pub mod nn;
pub mod roster;
pub mod weights;

pub use cmaes::{
    evaluate_candidate, AdaptReport, AdaptiveTacticsEngine, AtomicAdaptBuffer, AttackHeatmap,
    CmaEsConfig, SepCmaEs, CMA_MU, CMA_POP_SIZE,
};
pub use controller::{AgentTrace, NeuralController};
pub use learner::{
    default_evolved_model_path, evolve_from_match, evolve_from_match_opts, format_evolution_meta,
    parse_evolution_meta, profile_evolved_model_path, save_evolved_atomic, ExperienceCollector,
    LearnOutcome, OnlineLearnConfig, Transition,
};
pub use nn::{ActorNet, ActorScratch, HeadOffsets, PolicyAction};
pub use roster::{
    find_profile, inspect_kbm, list_models, load_model, resolve_model, select_profile,
    select_profile_id, team_style, AiStyle, ModelInfo, RosterProfileSpec,
    COMMANDER_TEAMMATE_PROFILE_ID, ROSTER_PROFILES, TEAM_STYLES,
};
pub use weights::{KbmFile, Tensor, WeightError, KBM_MAGIC, KBM_VERSION};
