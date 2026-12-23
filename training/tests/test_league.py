"""Unit tests for M3.3 Elo engine, PFSP pool, hybrid VecMatchEnv & LeagueMAPPOTrainer."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import football_gym as fg
import numpy as np

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from league import (
    LeagueConfig,
    LeagueMAPPOTrainer,
    LeaguePool,
    expected_score,
    pfsp_weights,
    update_elo,
)


def test_elo_math_and_frozen_anchors() -> None:
    print("[1/4] Checking Elo math & frozen anchor conservation...")
    assert abs(expected_score(1200.0, 1200.0) - 0.5) < 1e-9
    assert expected_score(1400.0, 1200.0) > 0.75
    na, nb = update_elo(1200.0, 1200.0, 1.0, k=24.0)
    assert abs((na - 1200.0) + (nb - 1200.0)) < 1e-9
    assert na > 1200.0 and nb < 1200.0
    # Frozen anchor never moves
    na2, nb2 = update_elo(1200.0, 1400.0, 1.0, k=24.0, frozen_b=True)
    assert na2 > 1200.0 and nb2 == 1400.0
    print("  OK: Elo math & frozen anchors verified.")


def test_pfsp_weights_and_pool_persistence() -> None:
    print("[2/4] Checking PFSP weighting peak (40%-60%) & JSON roundtrip...")
    pool = LeaguePool(learner_elo=1100.0)
    pool.add_scripted_anchors()
    pool.entries["scripted_beginner"].win_rate_ema = 0.95
    pool.entries["scripted_amateur"].win_rate_ema = 0.50
    pool.entries["scripted_pro"].win_rate_ema = 0.45
    pool.entries["scripted_top"].win_rate_ema = 0.05
    entries = list(pool.entries.values())
    w = pfsp_weights(entries)
    assert abs(w.sum() - 1.0) < 1e-9
    assert w[1] > w[0] * 5.0, f"0.50 win rate must dominate 0.95: {w}"
    assert w[2] > w[3] * 5.0, f"0.45 win rate must dominate 0.05: {w}"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pool.json"
        pool.add_checkpoint("snap_u0010", "dummy.pt", arch="attn_gru", style="possession", elo=1150.0, created_update=10)
        pool.record_match_outcome("scripted_amateur", learner_won=True, draw=False)
        pool.save(p)
        loaded = LeaguePool.load(p)
        assert loaded.get("snap_u0010") is not None
        assert loaded.get("snap_u0010").style == "possession"
        assert loaded.get("scripted_amateur").wins == 1
    print("  OK: PFSP weighting & JSON persistence verified.")


def test_vec_env_hybrid_mask_and_difficulty() -> None:
    print("[3/4] Checking VecMatchEnv hybrid mask, difficulty override & refresh_obs...")
    env = fg.VecMatchEnv(
        num_envs=2,
        seed=42,
        decision_interval=6,
        max_steps=120,
        external_home=True,
        external_away=True,
        scenario="3v3",
    )
    obs0 = env.reset()
    assert obs0["active_mask"][0, 6] == 1
    assert obs0["active_mask"][0, 17] == 1
    mask = [False] * 22
    mask[9] = True
    mask[10] = True
    env.set_env_external_mask(0, mask)
    env.set_env_difficulty(0, "top")
    obs1 = env.refresh_obs()
    assert obs1["active_mask"][0, 6] == 0
    assert obs1["active_mask"][0, 9] == 1
    assert obs1["active_mask"][0, 10] == 1
    assert obs1["active_mask"][0, 17] == 0
    # Env 1 stays untouched
    assert obs1["active_mask"][1, 6] == 1
    assert obs1["active_mask"][1, 17] == 1
    print("  OK: hybrid mask, difficulty override & refresh_obs verified.")


def test_league_trainer_2_update_smoke() -> None:
    print("[4/4] Running 2-update LeagueMAPPOTrainer smoke on 3v3...")
    with tempfile.TemporaryDirectory() as td:
        cfg = LeagueConfig(
            scenario="3v3",
            num_envs=12,
            horizon=32,
            chunk_len=16,
            max_steps=100,
            total_updates=2,
            ppo_epochs=1,
            minibatch_size=64,
            snapshot_interval=2,
            eval_games_per_opponent=2,
            eval_max_steps=60,
            matchup_refresh_updates=1,
            out_dir=td,
            device="cuda",
        )
        trainer = LeagueMAPPOTrainer(cfg)
        res = trainer.train()
        assert Path(res["best_ckpt"]).is_file()
        assert Path(res["pool_json"]).is_file()
        pool = LeaguePool.load(res["pool_json"])
        assert pool.get("u0002") is not None
    print("  OK: 2-update LeagueMAPPOTrainer end-to-end smoke verified.")


def main() -> None:
    test_elo_math_and_frozen_anchors()
    test_pfsp_weights_and_pool_persistence()
    test_vec_env_hybrid_mask_and_difficulty()
    test_league_trainer_2_update_smoke()
    print("\nALL M3.3 LEAGUE UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
