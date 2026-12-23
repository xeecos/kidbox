#!/usr/bin/env python3
"""M4.1 Unit & Smoke Tests for Synthetic Commander, Command Encoding, and Turnover Auto-Clear."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import football_gym as fg
import numpy as np

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from algo.mappo import _idle_actions
from league import LeagueConfig, LeagueMAPPOTrainer


def test_default_env_zero_command_vector() -> None:
    env = fg.VecMatchEnv(num_envs=4, seed=42, scenario="11v11", max_steps=100)
    obs = env.reset()
    cmd_slice = obs["obs"][:, :, 36:48]
    assert np.all(cmd_slice == 0.0), "Default env must emit exact zeros in ego[36:48]"
    out = env.step(_idle_actions(4))
    assert np.all(out["obs"][:, :, 36:48] == 0.0)


def test_manual_command_and_slider_encoding() -> None:
    env = fg.VecMatchEnv(num_envs=1, seed=7, scenario="11v11", max_steps=100)
    env.reset()
    env.issue_micro_command(0, 0, 9, "run_in_behind", 25.0, -5.0, duration_secs=4.0)
    env.set_tactical_sliders(0, 0, 1.0, 0.0, 0.75, 0.25)
    obs = env.refresh_obs()
    c = obs["obs"][0, 9, 36:48]
    assert c[0] == 1.0 and c[1] == 1.0
    assert np.allclose(c[2:5], 0.0)
    assert np.isclose(c[7], 1.0, atol=1e-5)
    assert np.allclose(c[8:12], [1.0, -1.0, 0.5, -0.5], atol=1e-5)
    # Neutral away team sliders remain zero
    assert np.allclose(obs["obs"][0, 15, 44:48], 0.0)


def test_linear_decay_and_expiry() -> None:
    env = fg.VecMatchEnv(num_envs=1, seed=11, scenario="11v11", max_steps=200, decision_interval=6)
    env.reset()
    # Advance past kickoff countdown into Playing phase
    acts = _idle_actions(1)
    for _ in range(15):
        env.step(acts)
    env.force_ball_owner(0, 7)
    env.issue_micro_command(0, 0, 9, "run_in_behind", 30.0, 0.0, duration_secs=1.0)
    # 5 steps * 0.1s = 0.5s remaining
    for _ in range(5):
        env.force_ball_owner(0, 7)
        env.step(acts)
    kind, dec = env.active_commands(0, 0)[9]
    assert kind == "run_in_behind", f"expected run_in_behind, got {kind}"
    assert 0.40 <= dec <= 0.60, f"expected decay near 0.5, got {dec}"
    # 6 more steps -> expired
    for _ in range(6):
        env.force_ball_owner(0, 7)
        env.step(acts)
    kind2, dec2 = env.active_commands(0, 0)[9]
    assert kind2 == "none" and dec2 == 0.0, f"expected expired none, got {kind2}, {dec2}"


def test_turnover_auto_clear_both_directions() -> None:
    env = fg.VecMatchEnv(num_envs=1, seed=19, scenario="11v11", max_steps=200, decision_interval=6)
    env.reset()
    acts = _idle_actions(1)
    for _ in range(15):
        env.step(acts)

    # Home owns -> issue RunInBehind/DropSupport/CallForPass -> flip to away 15
    env.force_ball_owner(0, 8)
    env.issue_micro_command(0, 0, 9, "run_in_behind", 25.0, 0.0, duration_secs=4.0)
    env.issue_micro_command(0, 0, 10, "drop_support", 0.0, 5.0, duration_secs=4.0)
    env.issue_micro_command(0, 0, 8, "call_for_pass", 15.0, 0.0, duration_secs=4.0, target_player_idx=9)
    env.issue_micro_command(0, 1, 4, "press_target", 0.0, 0.0, duration_secs=4.0, target_player_idx=8)
    env.step(acts)
    # Now flip possession to away 15
    env.force_ball_owner(0, 15)
    env.step(acts)
    home_cmds = env.active_commands(0, 0)
    away_cmds = env.active_commands(0, 1)
    for slot in (8, 9, 10):
        assert home_cmds[slot] == ("none", 0.0), f"slot {slot} did not clear on turnover: {home_cmds[slot]}"
    assert away_cmds[4] == ("none", 0.0), f"away press did not clear on gain: {away_cmds[4]}"
    assert env.turnover_clear_counts(0)[0] >= 3


def test_synthetic_commander_random_injection_and_finite() -> None:
    env = fg.VecMatchEnv(
        num_envs=8,
        seed=23,
        scenario="11v11",
        max_steps=200,
        synthetic_commander=True,
        cmd_inject_prob=0.6,
        cmd_reward_weight=0.4,
        randomize_sliders=True,
    )
    obs = env.reset()
    assert np.isfinite(obs["obs"]).all()
    saw_active_cmd = False
    saw_slider = bool(np.any(np.abs(obs["obs"][:, :, 44:48]) > 1e-4))
    acts = _idle_actions(8)
    for _ in range(30):
        out = env.step(acts)
        assert np.isfinite(out["obs"]).all()
        assert np.isfinite(out["player_rewards"]).all()
        if np.any(out["obs"][:, :, 36] > 0.5):
            saw_active_cmd = True
    assert saw_slider, "randomize_sliders should produce non-neutral slider encodings"
    assert saw_active_cmd, "synthetic_commander should inject active micro-commands"


def test_league_commander_2_update_smoke() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cfg = LeagueConfig(
            scenario="11v11",
            num_envs=4,
            horizon=16,
            chunk_len=8,
            total_updates=2,
            ppo_epochs=1,
            minibatch_size=64,
            max_steps=80,
            eval_games_per_opponent=2,
            eval_max_steps=60,
            snapshot_interval=10,
            matchup_refresh_updates=1,
            out_dir=tmp,
            device="cpu",
            arch="attn_gru",
            use_coma=True,
            synthetic_commander=True,
            cmd_inject_prob=0.35,
            cmd_reward_weight=0.40,
            randomize_sliders=True,
            voronoi_weight=0.40,
        )
        trainer = LeagueMAPPOTrainer(cfg)
        trainer.train()
        assert np.isfinite(trainer.pool.learner_elo)


def main() -> None:
    tests = [
        test_default_env_zero_command_vector,
        test_manual_command_and_slider_encoding,
        test_linear_decay_and_expiry,
        test_turnover_auto_clear_both_directions,
        test_synthetic_commander_random_injection_and_finite,
        test_league_commander_2_update_smoke,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"All {len(tests)}/{len(tests)} M4.1 commander tests passed.")


if __name__ == "__main__":
    main()
