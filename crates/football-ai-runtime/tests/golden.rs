//! Golden 张量数值对齐测试：Rust `football-ai-runtime` vs PyTorch `DeepSetsActor`（最大绝对误差 < 1e-5）。

use football_ai_runtime::{
    inspect_kbm, list_models, select_profile_id, ActorNet, ActorScratch, NeuralController,
    PolicyAction, ROSTER_PROFILES,
};
use football_core::action_exec::SemanticAction;
use football_core::sim::{MatchConfig, MatchSim, MatchPhase};

const DATA_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
const MODELS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/soccer/assets/models");

struct Golden {
    n: usize,
    dims: [usize; 9],
    ego: Vec<f32>,
    entities: Vec<f32>,
    entity_mask: Vec<u8>,
    action_mask: Vec<u8>,
    logits: Vec<f32>,
    actions: Vec<[u8; 4]>,
}

fn read_f32s(buf: &[u8], pos: &mut usize, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let b = &buf[*pos + i * 4..*pos + i * 4 + 4];
        out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    *pos += count * 4;
    out
}

fn read_u8s(buf: &[u8], pos: &mut usize, count: usize) -> Vec<u8> {
    let out = buf[*pos..*pos + count].to_vec();
    *pos += count;
    out
}

fn load_golden(path: &str) -> Golden {
    let buf = std::fs::read(path).expect("read golden");
    assert_eq!(&buf[..4], b"KBG1", "golden magic");
    let u32at = |off: usize| u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
    let version = u32at(4);
    assert_eq!(version, 1);
    let n = u32at(8) as usize;
    let ndim = u32at(12) as usize;
    assert_eq!(ndim, 9);
    let mut dims = [0usize; 9];
    for (i, d) in dims.iter_mut().enumerate() {
        *d = u32at(16 + i * 4) as usize;
    }
    let mut pos = 16 + ndim * 4;
    let ego_dim = dims[0];
    let entity_dim = dims[1];
    let max_entities = dims[2];
    let out_dim: usize = dims[5..].iter().sum();
    let ego = read_f32s(&buf, &mut pos, n * ego_dim);
    let entities = read_f32s(&buf, &mut pos, n * max_entities * entity_dim);
    let entity_mask = read_u8s(&buf, &mut pos, n * max_entities);
    let action_mask = read_u8s(&buf, &mut pos, n * dims[5]);
    let logits = read_f32s(&buf, &mut pos, n * out_dim);
    let act_bytes = read_u8s(&buf, &mut pos, n * 4);
    let actions = act_bytes
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    assert_eq!(pos, buf.len(), "golden trailing bytes");
    Golden { n, dims, ego, entities, entity_mask, action_mask, logits, actions }
}

#[test]
fn golden_tensor_parity_under_1e5_and_greedy_actions_match() {
    let model_path = format!("{DATA_DIR}/actor_m2_3v3.kbm");
    let golden_path = format!("{DATA_DIR}/golden_m2_3v3.bin");
    let net = ActorNet::from_path(&model_path).expect("load .kbm");
    let g = load_golden(&golden_path);

    assert_eq!(net.ego_dim, g.dims[0]);
    assert_eq!(net.entity_dim, g.dims[1]);
    assert_eq!(net.ent_hidden, g.dims[3]);
    assert_eq!(net.hidden_dim, g.dims[4]);
    assert_eq!(net.num_kinds, g.dims[5]);
    assert_eq!(net.num_dirs, g.dims[6]);
    assert_eq!(net.num_sprint, g.dims[7]);
    assert_eq!(net.num_power, g.dims[8]);
    assert_eq!(net.param_count(), 35774);

    let out_dim = net.out_dim();
    let mut out = vec![0.0f32; g.n * out_dim];
    let mut scratch = ActorScratch::for_net(&net);
    net.forward_batch(
        &g.ego,
        &g.entities,
        &g.entity_mask,
        &g.action_mask,
        g.n,
        &mut out,
        &mut scratch,
    );

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (a, b) in out.iter().zip(g.logits.iter()) {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        let rel = d / b.abs().max(1.0);
        if rel > max_rel {
            max_rel = rel;
        }
    }
    println!("[golden] n={} out_dim={} max_abs_err={max_abs:.3e}", g.n, out_dim);
    assert!(
        max_abs < 1e-5,
        "Rust vs PyTorch max abs error {max_abs:e} exceeds 1e-5"
    );

    // 贪心动作逐位一致
    let mut mismatch = 0usize;
    for i in 0..g.n {
        let logits = &out[i * out_dim..(i + 1) * out_dim];
        let act = PolicyAction::from_logits(&net, logits);
        if act.to_bytes() != g.actions[i] {
            eprintln!(
                "action mismatch row {i}: rust={:?} python={:?}",
                act.to_bytes(),
                g.actions[i]
            );
            mismatch += 1;
        }
    }
    assert_eq!(mismatch, 0, "greedy action mismatch count");

    // 纯标量回退路径同样需满足 < 1e-5（屏蔽 SIMD 平台差异）
    if net.simd_accelerated() {
        let mut scalar_net = net.clone();
        scalar_net.set_simd_accelerated(false);
        assert!(!scalar_net.simd_accelerated());
        let mut out_s = vec![0.0f32; g.n * out_dim];
        let mut scratch_s = ActorScratch::for_net(&scalar_net);
        scalar_net.forward_batch(
            &g.ego,
            &g.entities,
            &g.entity_mask,
            &g.action_mask,
            g.n,
            &mut out_s,
            &mut scratch_s,
        );
        let max_abs_s = out_s
            .iter()
            .zip(g.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("[golden] scalar max_abs_err={max_abs_s:.3e}");
        assert!(max_abs_s < 1e-5, "scalar path max abs error {max_abs_s:e} exceeds 1e-5");
        for i in 0..g.n {
            let act = PolicyAction::from_logits(&scalar_net, &out_s[i * out_dim..(i + 1) * out_dim]);
            assert_eq!(act.to_bytes(), g.actions[i], "scalar greedy action mismatch row {i}");
        }
    }

    // 热路径零再分配验证：第二次调用后 scratch 容量不变
    let cap_first = scratch.capacities();
    for _ in 0..4 {
        net.forward_batch(
            &g.ego,
            &g.entities,
            &g.entity_mask,
            &g.action_mask,
            g.n,
            &mut out,
            &mut scratch,
        );
    }
    assert_eq!(cap_first, scratch.capacities(), "forward_batch reallocated scratch");
}

#[test]
fn all_zero_action_mask_falls_back_to_kind_zero() {
    let net = ActorNet::from_path(format!("{DATA_DIR}/actor_m2_3v3.kbm")).unwrap();
    let o = net.out_offsets();
    let n = 2usize;
    let ego = vec![0.1f32; n * net.ego_dim];
    let entities = vec![0.0f32; n * 21 * net.entity_dim];
    let entity_mask = vec![0u8; n * 21];
    let action_mask = vec![0u8; n * net.num_kinds];
    let mut out = vec![0.0f32; n * net.out_dim()];
    let mut scratch = ActorScratch::for_net(&net);
    net.forward_batch(&ego, &entities, &entity_mask, &action_mask, n, &mut out, &mut scratch);
    for row in 0..n {
        let kind_logits = &out[row * o.out_dim + o.kind..row * o.out_dim + o.dir];
        assert!(kind_logits[0].is_finite(), "kind 0 must stay legal");
        assert!(kind_logits[1..].iter().all(|&v| v == -1e9));
    }
}

#[test]
fn roster_inspects_and_lists_exported_models() {
    let info = inspect_kbm(format!("{MODELS_DIR}/m2_3v3.kbm")).expect("inspect m2_3v3");
    assert_eq!(info.name, "m2_3v3");
    assert_eq!(info.scenario, "3v3");
    assert_eq!(info.params, 35774);
    let all = list_models(MODELS_DIR);
    let names: Vec<&str> = all.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, vec!["m2_11v11", "m2_1v0", "m2_2v1", "m2_3v3"]);
}

#[test]
fn roster_pack_contains_six_valid_profiles_under_budget() {
    use football_core::sim::Difficulty;
    use std::collections::HashSet;

    let roster_dir = format!("{MODELS_DIR}/roster");
    let mut total_bytes = 0u64;
    let mut loaded_ids = HashSet::new();
    for spec in &ROSTER_PROFILES {
        let p = format!("{roster_dir}/{}", spec.file_name);
        let meta = std::fs::metadata(&p).unwrap_or_else(|e| panic!("missing {p}: {e}"));
        let sz = meta.len();
        assert!(sz < 1_048_576, "{} exceeds 1 MB budget: {sz}", spec.file_name);
        total_bytes += sz;

        let info = inspect_kbm(&p).unwrap_or_else(|e| panic!("inspect {p}: {e}"));
        assert_eq!(info.name, spec.id);
        assert_eq!(info.style, spec.style.as_str());
        assert_eq!(info.elo, Some(spec.elo));

        // Load & run 10 decision steps on 11v11
        let net = ActorNet::from_path(&p).unwrap_or_else(|e| panic!("load {p}: {e}"));
        let mut cfg = MatchConfig::default();
        cfg.fast_headless = true;
        cfg.use_chacha_rng = true;
        cfg.external_outfield_ai = [true, false];
        cfg.auto_play = true;
        let mut sim = MatchSim::new_chacha(cfg, 13, 0);
        sim.phase = MatchPhase::Playing;
        let mut ctrl = NeuralController::new(net, 0);
        for _ in 0..10 {
            let acts = ctrl.decide(&sim);
            for a in acts.iter() {
                let b = a.to_bytes();
                assert!(b[0] < 8 && b[1] <= 16);
            }
        }
        loaded_ids.insert(spec.id);
    }
    assert!(
        total_bytes < 6_291_456,
        "roster total bytes {total_bytes} exceeds 6 MB budget"
    );

    // Every (team_idx, difficulty) pair resolves to a valid loaded profile, and all 6 are reachable
    let mut reachable = HashSet::new();
    for team_idx in 0..16 {
        for diff in Difficulty::ALL {
            let pid = select_profile_id(team_idx, diff);
            assert!(loaded_ids.contains(pid), "unknown profile id {pid}");
            reachable.insert(pid);
        }
    }
    assert_eq!(reachable.len(), ROSTER_PROFILES.len(), "all 6 profiles must be reachable");
}

#[test]
fn neural_controller_drives_only_available_outfield_players() {
    let net = ActorNet::from_path(format!("{DATA_DIR}/actor_m2_3v3.kbm")).unwrap();
    let mut cfg = MatchConfig::default();
    cfg.fast_headless = true;
    cfg.use_chacha_rng = true;
    cfg.external_outfield_ai = [true, false];
    cfg.auto_play = true;
    let mut sim = MatchSim::new_chacha(cfg, 7, 0);
    sim.phase = MatchPhase::Playing;

    let mut ctrl = NeuralController::new(net, 0);
    ctrl.decide(&sim);
    assert_eq!(ctrl.last_batch(), 10, "11 home players minus GK");
    let acts = *ctrl.actions();
    assert_eq!(acts[0], SemanticAction::idle(), "GK keeps scripted AI");
    for a in &acts[11..] {
        assert_eq!(*a, SemanticAction::idle(), "away team untouched");
    }
    // 动作字节均为合法值域
    for a in &acts[..11] {
        let b = a.to_bytes();
        assert!(b[0] < 8 && b[1] <= 16 && b[3] <= 2 || a.kind == football_core::action_exec::ActionKind::MoveOrDribble);
    }

    // 3v3 活跃槽位：home [0,6,9,10] / away [0,6,9,10] → 本队非门将仅 2 人（9/10，6 号是 Mid 非 GK）
    sim.set_active_slots(&[0, 6, 9, 10], &[0, 6, 9, 10]);
    // 覆盖 role 验证：直接以 active 槽位为准，门将保留给规则 AI
    let _ = ctrl.decide(&sim);
    assert!(ctrl.last_batch() <= 10);
    let expected = (0..11)
        .filter(|&slot| {
            let p = &sim.players[slot];
            p.is_available() && p.role != football_core::teams::PlayerRole::Gk
        })
        .count();
    assert_eq!(ctrl.last_batch(), expected);

    // 连续决策不产生 NaN / 越界
    for _ in 0..200 {
        let acts = ctrl.decide(&sim);
        for a in acts.iter() {
            let b = a.to_bytes();
            assert!(b[0] < 8);
            assert!(b[1] <= 16);
        }
    }
}

struct GoldenRecStep {
    dones_before: Vec<u8>,
    ego: Vec<f32>,
    entities: Vec<f32>,
    entity_mask: Vec<u8>,
    action_mask: Vec<u8>,
    logits: Vec<f32>,
    h_next: Vec<f32>,
    actions: Vec<[u8; 4]>,
}

struct GoldenRec {
    steps: usize,
    n: usize,
    dims: [usize; 10],
    h0: Vec<f32>,
    records: Vec<GoldenRecStep>,
}

fn load_golden_rec(path: &str) -> GoldenRec {
    let buf = std::fs::read(path).expect("read KBG2 golden");
    assert_eq!(&buf[..4], b"KBG2", "golden magic KBG2");
    let u32at = |off: usize| u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
    assert_eq!(u32at(4), 1, "KBG2 version");
    let steps = u32at(8) as usize;
    let n = u32at(12) as usize;
    let ndim = u32at(16) as usize;
    assert_eq!(ndim, 10);
    let mut dims = [0usize; 10];
    for (i, d) in dims.iter_mut().enumerate() {
        *d = u32at(20 + i * 4) as usize;
    }
    let mut pos = 20 + ndim * 4;
    let ego_dim = dims[0];
    let entity_dim = dims[1];
    let max_entities = dims[2];
    let hidden_dim = dims[5];
    let num_kinds = dims[6];
    let out_dim: usize = dims[6..].iter().sum();

    let h0 = read_f32s(&buf, &mut pos, n * hidden_dim);
    let mut records = Vec::with_capacity(steps);
    for _ in 0..steps {
        let dones_before = read_u8s(&buf, &mut pos, n);
        let ego = read_f32s(&buf, &mut pos, n * ego_dim);
        let entities = read_f32s(&buf, &mut pos, n * max_entities * entity_dim);
        let entity_mask = read_u8s(&buf, &mut pos, n * max_entities);
        let action_mask = read_u8s(&buf, &mut pos, n * num_kinds);
        let logits = read_f32s(&buf, &mut pos, n * out_dim);
        let h_next = read_f32s(&buf, &mut pos, n * hidden_dim);
        let act_bytes = read_u8s(&buf, &mut pos, n * 4);
        let actions = act_bytes.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        records.push(GoldenRecStep {
            dones_before,
            ego,
            entities,
            entity_mask,
            action_mask,
            logits,
            h_next,
            actions,
        });
    }
    assert_eq!(pos, buf.len(), "KBG2 trailing bytes");
    GoldenRec { steps, n, dims, h0, records }
}

fn check_kbg2_parity(label: &str, net: &ActorNet, g: &GoldenRec) {
    let hd = net.hidden_dim;
    let out_dim = net.out_dim();
    let mut h = g.h0.clone();
    let mut h_next = vec![0.0f32; g.n * hd];
    let mut out = vec![0.0f32; g.n * out_dim];
    let mut scratch = ActorScratch::for_net(net);
    let mut caps_ref = [0usize; 12];
    let mut max_logit_err = 0.0f32;
    let mut max_h_err = 0.0f32;
    let mut mismatches = 0usize;

    for (t, rec) in g.records.iter().enumerate() {
        for i in 0..g.n {
            if rec.dones_before[i] != 0 {
                h[i * hd..(i + 1) * hd].fill(0.0);
            }
        }
        net.forward_batch_recurrent(
            &rec.ego,
            &rec.entities,
            &rec.entity_mask,
            &rec.action_mask,
            Some(&h),
            g.n,
            &mut out,
            Some(&mut h_next),
            &mut scratch,
        );
        if t == 0 {
            caps_ref = scratch.all_capacities();
        } else {
            assert_eq!(caps_ref, scratch.all_capacities(), "AttnGru scratch reallocated at t={t}");
        }
        for (a, b) in out.iter().zip(rec.logits.iter()) {
            max_logit_err = max_logit_err.max((a - b).abs());
        }
        for (a, b) in h_next.iter().zip(rec.h_next.iter()) {
            max_h_err = max_h_err.max((a - b).abs());
        }
        for i in 0..g.n {
            let act = PolicyAction::from_logits(net, &out[i * out_dim..(i + 1) * out_dim]);
            if act.to_bytes() != rec.actions[i] {
                eprintln!(
                    "[{label}] action mismatch t={t} row={i}: rust={:?} python={:?}",
                    act.to_bytes(),
                    rec.actions[i]
                );
                mismatches += 1;
            }
        }
        std::mem::swap(&mut h, &mut h_next);
    }
    println!(
        "[golden KBG2 {label}] steps={} n={} max_logit_err={max_logit_err:.3e} max_h_err={max_h_err:.3e}",
        g.steps, g.n
    );
    assert!(
        max_logit_err < 1e-5,
        "[{label}] KBG2 logit max err {max_logit_err:e} exceeds 1e-5"
    );
    assert!(
        max_h_err < 1e-5,
        "[{label}] KBG2 h_next max err {max_h_err:e} exceeds 1e-5"
    );
    assert_eq!(mismatches, 0, "[{label}] KBG2 greedy action mismatches");
}

#[test]
fn golden_m3_attn_gru_recurrent_parity_under_1e5() {
    let model_path = format!("{DATA_DIR}/actor_m3_attn_gru.kbm");
    let golden_path = format!("{DATA_DIR}/golden_m3_attn_gru.bin");
    let net = ActorNet::from_path(&model_path).expect("load M3 attn_gru .kbm");
    let g = load_golden_rec(&golden_path);

    assert_eq!(net.arch_name(), "attn_gru");
    assert!(net.is_recurrent());
    assert_eq!(net.ego_dim, g.dims[0]);
    assert_eq!(net.entity_dim, g.dims[1]);
    assert_eq!(net.d_model, g.dims[3]);
    assert_eq!(net.num_heads, g.dims[4]);
    assert_eq!(net.hidden_dim, g.dims[5]);
    assert_eq!(net.num_kinds, g.dims[6]);
    assert_eq!(net.num_dirs, g.dims[7]);
    assert_eq!(net.num_sprint, g.dims[8]);
    assert_eq!(net.num_power, g.dims[9]);
    assert_eq!(net.param_count(), 94_046);

    check_kbg2_parity(if net.simd_accelerated() { "simd" } else { "scalar" }, &net, &g);
    if net.simd_accelerated() {
        let mut scalar_net = net.clone();
        scalar_net.set_simd_accelerated(false);
        check_kbg2_parity("scalar", &scalar_net, &g);
    }
}

#[test]
fn neural_controller_persists_and_resets_gru_hidden_state() {
    let net = ActorNet::from_path(format!("{DATA_DIR}/actor_m3_attn_gru.kbm")).unwrap();
    let mut cfg = MatchConfig::default();
    cfg.fast_headless = true;
    cfg.use_chacha_rng = true;
    cfg.external_outfield_ai = [true, false];
    cfg.auto_play = true;
    let mut sim = MatchSim::new_chacha(cfg, 42, 0);
    sim.phase = MatchPhase::Playing;

    let mut ctrl = NeuralController::new(net, 0);
    assert!(ctrl.hidden_states().iter().all(|&v| v == 0.0));

    let acts_1 = *ctrl.decide(&sim);
    let h_after_1 = ctrl.hidden_states().to_vec();
    assert!(h_after_1.iter().any(|&v| v.abs() > 1e-6), "GRU hidden state must evolve after decide");
    assert!(
        h_after_1[..128].iter().all(|&v| v == 0.0),
        "GK slot 0 hidden state must stay zero"
    );

    let _acts_2 = *ctrl.decide(&sim);
    let h_after_2 = ctrl.hidden_states().to_vec();
    let delta: f32 = h_after_1
        .iter()
        .zip(h_after_2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(delta > 1e-5, "consecutive decisions must advance GRU memory: delta={delta}");

    ctrl.reset_actions();
    assert!(ctrl.hidden_states().iter().all(|&v| v == 0.0), "reset_actions must clear GRU state");
    let acts_1_replay = *ctrl.decide(&sim);
    assert_eq!(acts_1, acts_1_replay, "deterministic replay after reset must match exactly");
}
