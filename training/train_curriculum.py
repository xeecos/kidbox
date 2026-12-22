"""M2.3 automated 3-stage curriculum trainer: 1v0 -> 2v1 -> 3v3 Self-Play.

课程链（严格三阶段）：
  Stage 1 (1v0) : 空门终结/带球推进，自动晋级阈值 goals/ep >= 0.85（连续 2 次评测）
  Stage 2 (2v1) : 前场 2v1 单次进攻演练（被防守方夺回球权或门将没收即结束），
                  阈值 goals/ep >= 0.40（单次进攻转化率；脚本 AI 基线约 0.109）
  Stage 3 (3v3) : 前场压缩 3v3 自博弈（双方共享同一策略），每 10 轮额外评测 vs Scripted；
                  指标 = vs_scripted 净胜球（用于 best.pt 选择），跑满预算。

预热策略（关键）：
  - 2v1/3v3 面对脚本门将（扑救率 ~94%）时冷启动 PPO 几乎采不到「带球逼近→近距离终结」
    的长链路，会塌缩成后场倒脚/浪射等局部最优；因此 Stage 2/3 优先加载
    `training/out/bc/bc_<scenario>.pt`（由 `envs/collect_demos.py` 的语义级启发式教师
    行为克隆预训练，详见 `pretrain_bc.py`）作为 actor 初值，再用 MAPPO 微调。
  - BC 权重缺失时回退：2v1 从 Stage 1 actor 预热并重置 head_kind/head_power；
    3v3 从上一阶段 best.pt 直接预热。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

TRAINING_ROOT = Path(__file__).resolve().parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from algo.mappo import MAPPOConfig, MAPPOTrainer


def _reset_head(linear: nn.Linear, gain: float = 0.01) -> None:
    """把输出头恢复为近均匀正交初始化（保留底层特征，只重开动作类型/力度探索）。"""
    nn.init.orthogonal_(linear.weight, gain=gain)
    nn.init.constant_(linear.bias, 0.0)


def apply_warm_start(trainer: MAPPOTrainer, ckpt: Path, mode: str) -> None:
    if not ckpt.exists():
        return
    if mode == "actor":
        print(f"  Warm-starting actor weights from {ckpt}", flush=True)
        trainer.load_actor_weights(ckpt, load_critic=False)
    elif mode == "reset_kind":
        print(
            f"  Warm-starting actor from {ckpt} with reset head_kind/head_power (restore exploration)",
            flush=True,
        )
        trainer.load_actor_weights(ckpt, load_critic=False)
        _reset_head(trainer.model.actor.head_kind, 0.01)
        _reset_head(trainer.model.actor.head_power, 0.01)


def build_stages(out_root: Path, fast: bool) -> list[tuple[str, MAPPOConfig, str | None]]:
    if fast:
        u1, u2, u3 = 30, 60, 30
        ev_int = 10
        envs = 96
    else:
        u1, u2, u3 = 100, 160, 100
        ev_int = 10
        envs = 128

    return [
        (
            "1",
            MAPPOConfig(
                scenario="1v0",
                num_envs=envs,
                decision_interval=6,
                max_steps=120,
                horizon=64,
                total_updates=u1,
                ppo_epochs=4,
                minibatch_size=1024,
                lr=3e-4,
                lr_end=5e-5,
                gamma=0.995,
                shaping_start=1.0,
                shaping_end=0.1,
                shaping_decay_updates=max(1, int(u1 * 0.8)),
                team_spirit=0.5,
                ent_coef=0.02,
                external_home=True,
                external_away=False,
                seed=20261222,
                eval_interval=ev_int,
                eval_envs=32,
                graduate_metric=0.85,
                graduate_streak=2,
                save_interval=50,
                out_dir=str(out_root / "stage1_1v0"),
                device="cuda",
            ),
            None,
        ),
        (
            "2",
            MAPPOConfig(
                scenario="2v1",
                num_envs=envs,
                decision_interval=6,
                max_steps=180,
                horizon=64,
                total_updates=u2,
                ppo_epochs=4,
                minibatch_size=1024,
                lr=3e-4,
                lr_end=5e-5,
                gamma=0.995,
                shaping_start=1.0,
                shaping_end=0.1,
                shaping_decay_updates=max(1, int(u2 * 0.8)),
                team_spirit=0.6,
                ent_coef=0.015,
                external_home=True,
                external_away=False,
                seed=20261223,
                eval_interval=ev_int,
                eval_envs=32,
                # 单次进攻转化率（goals/ep）；脚本 AI 基线 0.109，0.40 约等于基线 3.7 倍。
                graduate_metric=0.40,
                graduate_streak=2,
                save_interval=50,
                out_dir=str(out_root / "stage2_2v1"),
                device="cuda",
            ),
            "bc_or_reset",
        ),
        (
            "3",
            MAPPOConfig(
                scenario="3v3",
                num_envs=envs,
                decision_interval=6,
                max_steps=400,
                horizon=64,
                total_updates=u3,
                ppo_epochs=3,
                minibatch_size=2048,
                lr=3.0e-4,
                lr_end=5.0e-5,
                gamma=0.995,
                shaping_start=1.0,
                shaping_end=0.15,
                shaping_decay_updates=max(1, int(u3 * 0.8)),
                team_spirit=0.85,
                ent_coef=0.008,
                external_home=True,
                external_away=True,
                eval_vs_scripted=True,
                seed=20261223,
                eval_interval=ev_int,
                eval_envs=32,
                save_interval=50,
                out_dir=str(out_root / "stage3_3v3_selfplay"),
                device="cuda",
            ),
            "bc_or_actor",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M2.3 3-stage curriculum training")
    parser.add_argument("--out-root", type=str, default="training/out/m2_curriculum")
    parser.add_argument("--fast", action="store_true", help="Shorter update budget")
    parser.add_argument(
        "--start-stage", type=str, default="1", choices=["1", "2", "3"]
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    stages = build_stages(out_root, args.fast)
    order = [s[0] for s in stages]
    start_idx = order.index(args.start_stage)

    prev_best: Path | None = None
    if start_idx > 0:
        cand = Path(stages[start_idx - 1][1].out_dir) / "best.pt"
        if cand.exists():
            prev_best = cand

    summary: dict[str, object] = {}
    t_all = time.perf_counter()
    bc_dir = TRAINING_ROOT / "out" / "bc"
    bc_2v1 = bc_dir / "bc_2v1.pt"
    bc_3v3 = bc_dir / "bc_3v3.pt"
    for name, cfg, warm_mode in stages[start_idx:]:
        print(f"\n================ STAGE {name}: {cfg.scenario} ================", flush=True)
        t0 = time.perf_counter()
        trainer = MAPPOTrainer(cfg)
        warm_used = "scratch"
        if warm_mode == "bc_or_reset":
            if bc_2v1.exists():
                apply_warm_start(trainer, bc_2v1, "actor")
                warm_used = f"bc:{bc_2v1}"
            elif prev_best is not None and prev_best.exists():
                apply_warm_start(trainer, prev_best, "reset_kind")
                warm_used = f"reset_kind:{prev_best}"
        elif warm_mode == "bc_or_actor":
            if bc_3v3.exists():
                apply_warm_start(trainer, bc_3v3, "actor")
                warm_used = f"bc:{bc_3v3}"
            elif prev_best is not None and prev_best.exists():
                apply_warm_start(trainer, prev_best, "actor")
                warm_used = f"actor:{prev_best}"
        elif warm_mode == "actor" and prev_best is not None and prev_best.exists():
            apply_warm_start(trainer, prev_best, "actor")
            warm_used = f"actor:{prev_best}"
        res = trainer.train()
        res["elapsed_secs"] = round(time.perf_counter() - t0, 1)
        res["warm_start"] = warm_used
        summary[f"stage_{name}"] = res
        prev_best = Path(str(res["best_ckpt"]))
        print(
            f"  Stage {name} finished in {res['elapsed_secs']}s: "
            f"best_metric={res['best_eval_metric']:.3f} graduated={res['graduated']}",
            flush=True,
        )

    summary["total_elapsed_secs"] = round(time.perf_counter() - t_all, 1)
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[CURRICULUM DONE] summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
