//! 神经策略控制器：`MatchSim` 观测提取 → 纯 Rust 批量推理 → 语义动作（与 PyO3 训练端逐位对齐）。

use crate::nn::{ActorNet, ActorScratch, PolicyAction};
use football_core::action_exec::{
    SemanticAction, NUM_ACTION_KINDS, NUM_MOVE_DIRS as CORE_NUM_MOVE_DIRS,
};
use football_core::obs::{extract_obs_into, EGO_OBS_DIM, ENTITY_DIM, MAX_ENTITIES};
use football_core::sim::MatchSim;
use football_core::teams::PlayerRole;

const TEAM_PLAYERS: usize = 11;

/// 单队（11 名外场/门将槽位）神经策略控制器。
///
/// - 仅对本队 **可用且非门将** 的外场球员推理（门将始终走 `football-core` 规则逻辑）；
/// - 缓冲在构造时一次性分配，`decide()` 热路径零堆分配；
/// - 动作编码与 `football-gym-pyo3` 的 `actions_u8` 4 字节布局完全一致。
pub struct NeuralController {
    net: ActorNet,
    team: usize,
    scratch: ActorScratch,
    // 22 人全量观测缓冲（extract_obs_into 一次输出）
    ego_all: Vec<f32>,
    ent_all: Vec<f32>,
    em_all: Vec<u8>,
    am_all: Vec<u8>,
    // 本队活跃外场球员的紧凑批（≤ 10 人）
    ego_sel: Vec<f32>,
    ent_sel: Vec<f32>,
    em_sel: Vec<u8>,
    am_sel: Vec<u8>,
    logits_sel: Vec<f32>,
    sel_idx: Vec<usize>,
    actions: [SemanticAction; 22],
    last_batch: usize,
}

impl NeuralController {
    pub fn new(net: ActorNet, team: usize) -> Self {
        assert!(team < 2, "team index must be 0 or 1");
        assert_eq!(net.num_kinds, NUM_ACTION_KINDS, "model action kinds mismatch");
        assert_eq!(net.num_dirs, CORE_NUM_MOVE_DIRS as usize + 1, "model move dirs mismatch");
        let scratch = ActorScratch::for_net(&net);
        let ego_all = vec![0.0; 22 * EGO_OBS_DIM];
        let ent_all = vec![0.0; 22 * MAX_ENTITIES * ENTITY_DIM];
        let em_all = vec![0u8; 22 * MAX_ENTITIES];
        let am_all = vec![0u8; 22 * NUM_ACTION_KINDS];
        let cap = TEAM_PLAYERS;
        let ego_sel = vec![0.0; cap * EGO_OBS_DIM];
        let ent_sel = vec![0.0; cap * MAX_ENTITIES * ENTITY_DIM];
        let em_sel = vec![0u8; cap * MAX_ENTITIES];
        let am_sel = vec![0u8; cap * NUM_ACTION_KINDS];
        let logits_sel = vec![0.0; cap * net.out_dim()];
        let sel_idx = Vec::with_capacity(cap);
        Self {
            net,
            team,
            scratch,
            ego_all,
            ent_all,
            em_all,
            am_all,
            ego_sel,
            ent_sel,
            em_sel,
            am_sel,
            logits_sel,
            sel_idx,
            actions: [SemanticAction::idle(); 22],
            last_batch: 0,
        }
    }

    pub fn team(&self) -> usize {
        self.team
    }

    pub fn net(&self) -> &ActorNet {
        &self.net
    }

    pub fn net_mut(&mut self) -> &mut ActorNet {
        &mut self.net
    }

    /// 最近一次决策的批量大小（本队活跃外场球员数）。
    pub fn last_batch(&self) -> usize {
        self.last_batch
    }

    pub fn actions(&self) -> &[SemanticAction; 22] {
        &self.actions
    }

    /// 将全部动作重置为空闲（新比赛/换人/暂停恢复时调用）。
    pub fn reset_actions(&mut self) {
        self.actions = [SemanticAction::idle(); 22];
        self.last_batch = 0;
    }

    /// 从当前 `MatchSim` 提取观测并批量推理，刷新本队 11 人的语义动作。
    ///
    /// 返回的 22 元素数组仅本队索引有效，其余为空闲（可与另一队控制器按队拼接）。
    pub fn decide(&mut self, sim: &MatchSim) -> &[SemanticAction; 22] {
        self.actions = [SemanticAction::idle(); 22];
        self.sel_idx.clear();

        extract_obs_into(
            sim,
            None,
            &mut self.ego_all,
            &mut self.ent_all,
            &mut self.em_all,
            &mut self.am_all,
        );

        let base = self.team * TEAM_PLAYERS;
        for slot in 0..TEAM_PLAYERS {
            let idx = base + slot;
            let p = &sim.players[idx];
            if !p.is_available() || p.role == PlayerRole::Gk {
                continue;
            }
            let k = self.sel_idx.len();
            self.sel_idx.push(idx);
            self.ego_sel[k * EGO_OBS_DIM..(k + 1) * EGO_OBS_DIM]
                .copy_from_slice(&self.ego_all[idx * EGO_OBS_DIM..(idx + 1) * EGO_OBS_DIM]);
            let ent_len = MAX_ENTITIES * ENTITY_DIM;
            self.ent_sel[k * ent_len..(k + 1) * ent_len]
                .copy_from_slice(&self.ent_all[idx * ent_len..(idx + 1) * ent_len]);
            self.em_sel[k * MAX_ENTITIES..(k + 1) * MAX_ENTITIES]
                .copy_from_slice(&self.em_all[idx * MAX_ENTITIES..(idx + 1) * MAX_ENTITIES]);
            self.am_sel[k * NUM_ACTION_KINDS..(k + 1) * NUM_ACTION_KINDS]
                .copy_from_slice(&self.am_all[idx * NUM_ACTION_KINDS..(idx + 1) * NUM_ACTION_KINDS]);
        }

        let n = self.sel_idx.len();
        self.last_batch = n;
        if n == 0 {
            return &self.actions;
        }
        let out_dim = self.net.out_dim();
        self.net.forward_batch(
            &self.ego_sel[..n * EGO_OBS_DIM],
            &self.ent_sel[..n * MAX_ENTITIES * ENTITY_DIM],
            &self.em_sel[..n * MAX_ENTITIES],
            &self.am_sel[..n * NUM_ACTION_KINDS],
            n,
            &mut self.logits_sel[..n * out_dim],
            &mut self.scratch,
        );
        for (k, &idx) in self.sel_idx.iter().enumerate() {
            let logits = &self.logits_sel[k * out_dim..(k + 1) * out_dim];
            let act = PolicyAction::from_logits(&self.net, logits);
            self.actions[idx] = SemanticAction::from_bytes(act.to_bytes());
        }
        &self.actions
    }
}
