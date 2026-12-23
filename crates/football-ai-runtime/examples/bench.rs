//! 22 人规模批量推理与真实对局控制器吞吐基准。
//!
//! 用法：`cargo run --release -p football-ai-runtime --example bench -- <model.kbm> [iters]`

use football_ai_runtime::{ActorNet, ActorScratch, NeuralController};
use football_core::sim::{MatchConfig, MatchPhase, MatchSim};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .unwrap_or_else(|| "examples/soccer/assets/models/m2_3v3.kbm".to_string());
    let iters: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(20_000);

    let net = ActorNet::from_path(&model).expect("load .kbm model");
    println!(
        "[bench] model={model} arch={} params={} ego={} ent=({}x{}) hidden={} heads=({},{},{},{})",
        net.arch_name(),
        net.param_count(),
        net.ego_dim,
        football_core::obs::MAX_ENTITIES,
        net.entity_dim,
        net.hidden_dim,
        net.num_kinds,
        net.num_dirs,
        net.num_sprint,
        net.num_power
    );

    // 1) 合成 22 人批量前向（SIMD 核 vs 纯标量回退）
    let n = 22usize;
    let ego = vec![0.1f32; n * net.ego_dim];
    let entities = vec![0.02f32; n * football_core::obs::MAX_ENTITIES * net.entity_dim];
    let entity_mask = vec![1u8; n * football_core::obs::MAX_ENTITIES];
    let action_mask = vec![1u8; n * net.num_kinds];
    let mut out = vec![0.0f32; n * net.out_dim()];
    let mut scratch = ActorScratch::for_net(&net);
    let bench_batch = |label: &str, net: &ActorNet, out: &mut Vec<f32>, scratch: &mut ActorScratch| {
        let mut h_a = vec![0.0f32; n * net.hidden_dim];
        let mut h_b = vec![0.0f32; n * net.hidden_dim];
        for _ in 0..200 {
            if net.is_recurrent() {
                net.forward_batch_recurrent(
                    &ego, &entities, &entity_mask, &action_mask, Some(&h_a), n, out, Some(&mut h_b), scratch,
                );
                std::mem::swap(&mut h_a, &mut h_b);
            } else {
                net.forward_batch(&ego, &entities, &entity_mask, &action_mask, n, out, scratch);
            }
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            if net.is_recurrent() {
                net.forward_batch_recurrent(
                    &ego, &entities, &entity_mask, &action_mask, Some(&h_a), n, out, Some(&mut h_b), scratch,
                );
                std::mem::swap(&mut h_a, &mut h_b);
            } else {
                net.forward_batch(&ego, &entities, &entity_mask, &action_mask, n, out, scratch);
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let per_call_us = secs / iters as f64 * 1e6;
        println!(
            "[bench] forward_batch n=22 [{label}]: {:.3} us/call ({:.1} ns/player), iters={iters}, sink={:.4}",
            per_call_us,
            per_call_us * 1000.0 / n as f64,
            out[0]
        );
    };
    bench_batch(if net.simd_accelerated() { "simd" } else { "scalar" }, &net, &mut out, &mut scratch);
    if net.simd_accelerated() {
        let mut scalar_net = net.clone();
        scalar_net.set_simd_accelerated(false);
        let mut scalar_out = vec![0.0f32; n * net.out_dim()];
        let mut scalar_scratch = ActorScratch::for_net(&scalar_net);
        bench_batch("scalar", &scalar_net, &mut scalar_out, &mut scalar_scratch);
    }

    // 2) 真实 11v11 对局：NeuralController::decide（含 obs 提取 + 批量推理 + 动作解码）
    let mut cfg = MatchConfig::default();
    cfg.fast_headless = true;
    cfg.use_chacha_rng = true;
    cfg.auto_play = true;
    cfg.external_outfield_ai = [true, false];
    let mut sim = MatchSim::new_chacha(cfg, 123, 0);
    sim.phase = MatchPhase::Playing;
    let mut ctrl = NeuralController::new(net.clone(), 0);
    for _ in 0..50 {
        ctrl.decide(&sim);
    }
    let c_iters = 2_000usize;
    let t1 = Instant::now();
    for _ in 0..c_iters {
        ctrl.decide(&sim);
        std::hint::black_box(&ctrl);
    }
    let secs1 = t1.elapsed().as_secs_f64();
    let decide_us = secs1 / c_iters as f64 * 1e6;
    println!(
        "[bench] NeuralController::decide 11v11 (batch=10): {:.3} us/decision ({:.2} us per 60Hz frame @10Hz)",
        decide_us,
        decide_us / 6.0
    );

    // 3) 模型原始字节大小（端侧打包参考）
    let size = std::fs::metadata(&model).map(|m| m.len()).unwrap_or(0);
    println!("[bench] model bytes={size} ({:.1} KB)", size as f64 / 1024.0);
}
