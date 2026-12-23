//! 神经策略控制器：`MatchSim` 观测提取 → 纯 Rust 批量推理 → 语义动作（与 PyO3 训练端逐位对齐）。

use crate::nn::{ActorNet, ActorScratch, PolicyAction};
use football_core::action_exec::{
    SemanticAction, NUM_ACTION_KINDS, NUM_MOVE_DIRS as CORE_NUM_MOVE_DIRS,
};
use football_core::obs::{extract_obs_into, CMD_DIM, EGO_OBS_DIM, ENTITY_DIM, MAX_ENTITIES};
use football_core::rng::ChaCha8Rng;
use football_core::sim::MatchSim;
use football_core::teams::PlayerRole;

const TEAM_PLAYERS: usize = 11;
/// 单步推理轨迹（供端侧自学习采集使用，固定 128 维隐层）。
#[derive(Clone, Copy, Debug)]
pub struct AgentTrace {
    pub player_idx: usize,
    pub h2: [f32; 128],
    pub action_mask: [u8; NUM_ACTION_KINDS],
    pub action: [u8; 4],
    pub log_prob: f32,
}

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
    h2_sel: Vec<f32>,
    h_in_sel: Vec<f32>,
    /// 本队 11 名球员各自的 GRU 隐状态记忆（`DeepSets` 架构保持未用/零值）。
    gru_h: Vec<f32>,
    sel_idx: Vec<usize>,
    traces: Vec<AgentTrace>,
    actions: [SemanticAction; 22],
    last_batch: usize,
    /// 可选战术动作掩码：限制无球时仅最近 1–2 人可 `PressTackle`/`SlideTackle`，防止全员扎堆追球。
    tactical_mask: bool,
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
        let h2_sel = vec![0.0; cap * net.hidden_dim];
        let h_in_sel = vec![0.0; cap * net.hidden_dim];
        let gru_h = vec![0.0; TEAM_PLAYERS * net.hidden_dim];
        let sel_idx = Vec::with_capacity(cap);
        let traces = Vec::with_capacity(cap);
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
            h2_sel,
            h_in_sel,
            gru_h,
            sel_idx,
            traces,
            actions: [SemanticAction::idle(); 22],
            last_batch: 0,
            tactical_mask: false,
        }
    }

    /// 启用/关闭战术动作掩码（默认关闭以保持 `golden.rs` 逐位对齐）。
    pub fn set_tactical_mask(&mut self, enabled: bool) {
        self.tactical_mask = enabled;
    }

    pub fn tactical_mask(&self) -> bool {
        self.tactical_mask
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

    /// 局间热替换已进化的权重（要求架构与维度一致）。
    pub fn swap_net(&mut self, net: ActorNet) {
        assert_eq!(net.arch_name(), self.net.arch_name());
        assert_eq!(net.ego_dim, self.net.ego_dim);
        assert_eq!(net.entity_dim, self.net.entity_dim);
        assert_eq!(net.hidden_dim, self.net.hidden_dim);
        assert_eq!(net.out_dim(), self.net.out_dim());
        self.net = net;
        self.reset_hidden();
    }

    /// 清零本队全部球员的 GRU 隐状态（开球/新比赛/切换模型时调用）。
    pub fn reset_hidden(&mut self) {
        self.gru_h.fill(0.0);
    }

    /// 只读查看本队全部 11 槽位的 GRU 隐状态缓冲（供测试校验记忆演进与重置）。
    pub fn hidden_states(&self) -> &[f32] {
        &self.gru_h
    }

    /// 最近一次决策的批量大小（本队活跃外场球员数）。
    pub fn last_batch(&self) -> usize {
        self.last_batch
    }

    pub fn actions(&self) -> &[SemanticAction; 22] {
        &self.actions
    }

    /// 将全部动作与 GRU 隐状态重置（新比赛/换人/暂停恢复时调用）。
    pub fn reset_actions(&mut self) {
        self.actions = [SemanticAction::idle(); 22];
        self.last_batch = 0;
        self.reset_hidden();
    }

    /// 从当前 `MatchSim` 提取观测并批量推理，刷新本队 11 人的语义动作。
    ///
    /// 返回的 22 元素数组仅本队索引有效，其余为空闲（可与另一队控制器按队拼接）。
    pub fn decide(&mut self, sim: &MatchSim) -> &[SemanticAction; 22] {
        let (acts, _) = self.decide_with_trace_and_cmds(sim, None, 0.0, None);
        acts
    }

    /// 携带可选玩家指令条件向量 `cmds`（22×12，`obs_v1` 槽位 `ego[36..48]`）执行推理。
    pub fn decide_with_commands(
        &mut self,
        sim: &MatchSim,
        cmds: Option<&[[f32; CMD_DIM]; 22]>,
    ) -> &[SemanticAction; 22] {
        let (acts, _) = self.decide_with_trace_and_cmds(sim, cmds, 0.0, None);
        acts
    }

    /// 与 `decide` 相同，额外返回本队活跃球员的 `(h2, action_mask, action, log_prob)` 轨迹；
    /// 当 `temp > 0` 且提供 `rng` 时执行受控温度采样探索（端侧自学习模式）。
    pub fn decide_with_trace(
        &mut self,
        sim: &MatchSim,
        temp: f32,
        rng: Option<&mut ChaCha8Rng>,
    ) -> (&[SemanticAction; 22], &[AgentTrace]) {
        self.decide_with_trace_and_cmds(sim, None, temp, rng)
    }

    /// 携带可选玩家指令向量与自学习轨迹采样的完整推理入口（热路径零堆分配）。
    pub fn decide_with_trace_and_cmds(
        &mut self,
        sim: &MatchSim,
        cmds: Option<&[[f32; CMD_DIM]; 22]>,
        temp: f32,
        mut rng: Option<&mut ChaCha8Rng>,
    ) -> (&[SemanticAction; 22], &[AgentTrace]) {
        self.actions = [SemanticAction::idle(); 22];
        self.sel_idx.clear();
        self.traces.clear();

        extract_obs_into(
            sim,
            cmds,
            &mut self.ego_all,
            &mut self.ent_all,
            &mut self.em_all,
            &mut self.am_all,
        );

        let base = self.team * TEAM_PLAYERS;
        let hd = self.net.hidden_dim;
        for slot in 0..TEAM_PLAYERS {
            let idx = base + slot;
            let p = &sim.players[idx];
            if !p.is_available() || p.role == PlayerRole::Gk {
                self.gru_h[slot * hd..(slot + 1) * hd].fill(0.0);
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
            if self.net.is_recurrent() {
                self.h_in_sel[k * hd..(k + 1) * hd]
                    .copy_from_slice(&self.gru_h[slot * hd..(slot + 1) * hd]);
            }
        }

        let n = self.sel_idx.len();
        self.last_batch = n;
        if n == 0 {
            return (&self.actions, &self.traces);
        }
        if self.tactical_mask {
            let mut nearest_1: Option<usize> = None;
            let mut nearest_2: Option<usize> = None;
            let mut d1 = f32::MAX;
            let mut d2 = f32::MAX;
            for &idx in &self.sel_idx {
                let d = sim.players[idx].pos.dist_xz(sim.ball.pos);
                if d < d1 {
                    d2 = d1;
                    nearest_2 = nearest_1;
                    d1 = d;
                    nearest_1 = Some(idx);
                } else if d < d2 {
                    d2 = d;
                    nearest_2 = Some(idx);
                }
            }
            let owner_team = sim.ball.owner.map(|o| o / 11);
            for (k, &idx) in self.sel_idx.iter().enumerate() {
                if sim.ball.owner == Some(idx) {
                    continue;
                }
                let d_ball = sim.players[idx].pos.dist_xz(sim.ball.pos);
                let has_press_cmd = sim.cmd_state.micro[idx].kind
                    == football_core::command::MicroCommandKind::PressTarget
                    && sim.cmd_state.micro[idx].remaining_secs > 0.0;
                let allow_press = owner_team != Some(self.team)
                    && (Some(idx) == nearest_1
                        || (owner_team.is_some() && Some(idx) == nearest_2 && d_ball <= 11.0)
                        || has_press_cmd);
                let allow_slide = owner_team != Some(self.team)
                    && d_ball <= 3.6
                    && (Some(idx) == nearest_1 || Some(idx) == nearest_2);
                let am_row = &mut self.am_sel[k * NUM_ACTION_KINDS..(k + 1) * NUM_ACTION_KINDS];
                if !allow_press {
                    am_row[5] = 0;
                }
                if !allow_slide {
                    am_row[6] = 0;
                }
            }
        }
        let out_dim = self.net.out_dim();
        let is_rec = self.net.is_recurrent();
        let collect_h2 = hd == 128 && rng.is_some();
        let need_h_out = is_rec || collect_h2;
        self.net.forward_batch_recurrent(
            &self.ego_sel[..n * EGO_OBS_DIM],
            &self.ent_sel[..n * MAX_ENTITIES * ENTITY_DIM],
            &self.em_sel[..n * MAX_ENTITIES],
            &self.am_sel[..n * NUM_ACTION_KINDS],
            if is_rec {
                Some(&self.h_in_sel[..n * hd])
            } else {
                None
            },
            n,
            &mut self.logits_sel[..n * out_dim],
            if need_h_out {
                Some(&mut self.h2_sel[..n * hd])
            } else {
                None
            },
            &mut self.scratch,
        );
        if is_rec {
            for (k, &idx) in self.sel_idx.iter().enumerate() {
                let slot = idx - base;
                self.gru_h[slot * hd..(slot + 1) * hd]
                    .copy_from_slice(&self.h2_sel[k * hd..(k + 1) * hd]);
            }
        }
        for (k, &idx) in self.sel_idx.iter().enumerate() {
            let logits = &self.logits_sel[k * out_dim..(k + 1) * out_dim];
            let (act, log_prob) = match rng.as_deref_mut() {
                Some(r) if temp > 0.0 => PolicyAction::sample_from_logits(&self.net, logits, temp, r),
                Some(_) => PolicyAction::greedy_with_logprob(&self.net, logits),
                None => (PolicyAction::from_logits(&self.net, logits), 0.0),
            };
            let bytes = act.to_bytes();
            self.actions[idx] = SemanticAction::from_bytes(bytes);
            if collect_h2 {
                let mut h2 = [0.0f32; 128];
                h2.copy_from_slice(&self.h2_sel[k * 128..(k + 1) * 128]);
                let mut am = [0u8; NUM_ACTION_KINDS];
                am.copy_from_slice(&self.am_sel[k * NUM_ACTION_KINDS..(k + 1) * NUM_ACTION_KINDS]);
                self.traces.push(AgentTrace {
                    player_idx: idx,
                    h2,
                    action_mask: am,
                    action: bytes,
                    log_prob,
                });
            }
        }
        (&self.actions, &self.traces)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::ActorNet;
    use crate::weights::{KbmFile, Tensor};
    use football_core::command::{MicroCommandKind, TacticalSliders, TeamCommandState};
    use football_core::math::Vec3;
    use football_core::sim::{MatchConfig, MatchPhase};

    fn tiny_deepsets_net() -> ActorNet {
        let meta = "arch=deepsets\nego_dim=48\nentity_dim=12\nent_dim=32\nhidden_dim=128\nnum_kinds=8\nnum_dirs=17\n";
        let mut tensors = Vec::new();
        let mut add = |name: &str, shape: &[u32], val: f32| {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            tensors.push(Tensor::new(name, shape.to_vec(), vec![val; n]));
        };
        add("ent_fc.weight", &[32, 12], 0.01);
        add("ent_fc.bias", &[32], 0.0);
        add("fc1.weight", &[128, 112], 0.01);
        add("fc1.bias", &[128], 0.0);
        add("ln1.weight", &[128], 1.0);
        add("ln1.bias", &[128], 0.0);
        add("fc2.weight", &[128, 128], 0.01);
        add("fc2.bias", &[128], 0.0);
        add("ln2.weight", &[128], 1.0);
        add("ln2.bias", &[128], 0.0);
        add("head_kind.weight", &[8, 128], 0.01);
        add("head_kind.bias", &[8], 0.0);
        add("head_dir.weight", &[17, 128], 0.01);
        add("head_dir.bias", &[17], 0.0);
        add("head_sprint.weight", &[2, 128], 0.01);
        add("head_sprint.bias", &[2], 0.0);
        add("head_power.weight", &[3, 128], 0.01);
        add("head_power.bias", &[3], 0.0);
        let kf = KbmFile::new(meta, tensors);
        let net = ActorNet::from_kbm(&kf).expect("build tiny net");
        assert_eq!(net.arch_name(), "deepsets");
        net
    }

    #[test]
    fn decide_with_commands_accepts_encoded_team_commands() {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        cfg.skip_replays = true;
        cfg.use_chacha_rng = true;
        let mut sim = MatchSim::new_chacha(cfg, 101, 0);
        sim.phase = MatchPhase::Playing;

        let mut cmd_state = TeamCommandState::default();
        cmd_state.issue_micro(
            9,
            MicroCommandKind::RunInBehind,
            Vec3::new(25.0, 0.0, 4.0),
            None,
            3.5,
        );
        cmd_state.sliders[0] = TacticalSliders {
            def_line: 0.9,
            press_intensity: 0.8,
            attack_width: 0.7,
            pass_risk: 0.6,
        };
        let encoded = cmd_state.encode_obs_cmds(&sim);
        let mut ctrl = NeuralController::new(tiny_deepsets_net(), 0);
        let act9_kind = ctrl.decide_with_commands(&sim, Some(&encoded))[9].kind as u8;
        assert_eq!(ctrl.last_batch(), 10);
        assert!(act9_kind <= 7);
    }

    #[test]
    fn tactical_mask_blocks_far_press_and_own_ball_press() {
        let mut cfg = MatchConfig::default();
        cfg.auto_play = true;
        cfg.fast_headless = true;
        cfg.use_chacha_rng = true;
        let mut sim = MatchSim::new_chacha(cfg, 42, 0);
        sim.phase = MatchPhase::Playing;

        // 对方控球：距离最远的队友不能 PressTackle / SlideTackle，但 MoveOrDribble 始终合法
        sim.ball.pos = Vec3::new(0.0, 0.11, 0.0);
        sim.ball.owner = Some(15);
        for s in 1..11 {
            sim.players[s].pos = Vec3::new(-3.0 - (s as f32) * 3.0, 0.0, 0.0);
        }
        let mut ctrl = NeuralController::new(tiny_deepsets_net(), 0);
        ctrl.set_tactical_mask(true);
        assert!(ctrl.tactical_mask());
        let (_, _) = ctrl.decide_with_trace_and_cmds(&sim, None, 0.0, None);
        // slot 10 is farthest (x=-33m): index k=9 in sel_idx
        let far_row = &ctrl.am_sel[9 * NUM_ACTION_KINDS..10 * NUM_ACTION_KINDS];
        assert_eq!(far_row[0], 1, "MoveOrDribble must remain legal");
        assert_eq!(far_row[5], 0, "far teammate must not PressTackle");
        assert_eq!(far_row[6], 0, "far teammate must not SlideTackle");

        // slot 1 is nearest (x=-6m): index k=0 in sel_idx
        let near_row = &ctrl.am_sel[0..NUM_ACTION_KINDS];
        assert_eq!(near_row[5], 1, "nearest defender may PressTackle");

        // 本方控球：所有非持球队友都禁止 PressTackle / SlideTackle
        sim.ball.owner = Some(1);
        let (_, _) = ctrl.decide_with_trace_and_cmds(&sim, None, 0.0, None);
        for k in 1..10 {
            let row = &ctrl.am_sel[k * NUM_ACTION_KINDS..(k + 1) * NUM_ACTION_KINDS];
            assert_eq!(row[5], 0, "own-ball teammate must not PressTackle");
            assert_eq!(row[6], 0, "own-ball teammate must not SlideTackle");
        }

        // 关闭战术掩码后恢复原始全合法掩码
        ctrl.set_tactical_mask(false);
        let (_, _) = ctrl.decide_with_trace_and_cmds(&sim, None, 0.0, None);
        let restored_row = &ctrl.am_sel[9 * NUM_ACTION_KINDS..10 * NUM_ACTION_KINDS];
        assert_eq!(restored_row[5], 1);
    }
}
