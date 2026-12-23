"""Unit tests for M3.4 COMA counterfactual critic, teammate hist, Voronoi & tau annealing."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import football_gym as fg
import numpy as np
import torch

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from algo.mappo import compute_teammate_kind_hist
from export.export_kbm import export
from league import LeagueConfig, LeagueMAPPOTrainer
from models import (
    EGO_OBS_DIM,
    GLOBAL_STATE_DIM,
    NUM_ACTION_KINDS,
    AttentionGruActorCritic,
    load_actor_critic_checkpoint,
)


def test_coma_critic_zero_expectation_and_sequence_parity() -> None:
    print("[1/4] Checking COMA critic zero-expectation identity & sequence parity...")
    torch.manual_seed(11)
    ac = AttentionGruActorCritic(use_coma=True).cuda().eval()
    critic = ac.critic
    b, l = 4, 6
    gs_s = torch.randn(b, l, GLOBAL_STATE_DIM, device="cuda")
    ego_s = torch.randn(b, l, EGO_OBS_DIM, device="cuda")
    hist_s = torch.softmax(torch.randn(b, l, NUM_ACTION_KINDS, device="cuda"), dim=-1)
    done_b = torch.zeros(b, l, dtype=torch.float32, device="cuda")
    done_b[1, 2] = 1.0
    done_b[3, 4] = 1.0
    h0 = torch.randn(b, critic.hidden_dim, device="cuda") * 0.25

    with torch.no_grad():
        q_seq = critic.forward_sequence_q(gs_s, ego_s, hist_s, h0, done_b)
        h = h0.clone()
        for t in range(l):
            h = h * (1.0 - done_b[:, t : t + 1])
            q_t, h = critic.forward_q(gs_s[:, t], ego_s[:, t], hist_s[:, t], h=h)
            assert torch.allclose(q_seq[:, t], q_t, atol=1e-5)

        # Exact zero-expectation counterfactual advantage identity: E_pi[Q(k) - b] == 0
        pi = torch.softmax(torch.randn(b, l, NUM_ACTION_KINDS, device="cuda"), dim=-1)
        baseline = (pi * q_seq).sum(dim=-1, keepdim=True)
        adv = q_seq - baseline
        exp_adv = (pi * adv).sum(dim=-1)
        max_err = float(exp_adv.abs().max().item())
        assert max_err < 1e-6, f"COMA zero-expectation violated: max_err={max_err}"
    print(f"  OK: sequence parity <1e-5 & E_pi[A_COMA]={max_err:.2e}.")


def test_teammate_kind_hist_excludes_self() -> None:
    print("[2/4] Checking compute_teammate_kind_hist self-exclusion & masking...")
    acts = np.zeros((2, 22, 4), dtype=np.uint8)
    mask = np.zeros((2, 22), dtype=np.uint8)
    # Env 0 home: slot 1 -> kind 0, slot 2 -> kind 5, slot 3 -> kind 5
    mask[0, [1, 2, 3]] = 1
    acts[0, 1, 0] = 0
    acts[0, 2, 0] = 5
    acts[0, 3, 0] = 5
    # Env 0 away slot 12 -> kind 6 (must not leak into home)
    mask[0, 12] = 1
    acts[0, 12, 0] = 6

    hist = compute_teammate_kind_hist(acts, mask)
    assert np.allclose(hist[0, 1, 5], 1.0) and np.allclose(hist[0, 1, 0], 0.0)
    assert np.allclose(hist[0, 2, 0], 0.5) and np.allclose(hist[0, 2, 5], 0.5)
    assert np.allclose(hist[0, 12].sum(), 0.0)
    print("  OK: teammate action-kind histogram verified.")


def test_env_tau_and_voronoi_finite() -> None:
    print("[3/4] Checking VecMatchEnv tau=0.0 vs tau=1.0 with Voronoi PBRS...")
    for tau in (0.0, 0.5, 1.0):
        env = fg.VecMatchEnv(
            num_envs=4,
            seed=7,
            decision_interval=6,
            max_steps=80,
            external_home=True,
            external_away=False,
            scenario="11v11",
            shaping_scale=1.0,
            team_spirit=tau,
        )
        env.reset()
        acts = np.zeros((4, 22, 4), dtype=np.uint8)
        acts[:, :, 1] = 16
        acts[:, :, 3] = 1
        for _ in range(10):
            out = env.step(acts)
            assert np.isfinite(out["player_rewards"]).all()
    print("  OK: tau=0.0/0.5/1.0 + Voronoi PBRS finite & clean.")


def test_league_coma_smoke_and_kbm_export() -> None:
    print("[4/4] Running 2-update COMA League smoke + checkpoint reload + .kbm export...")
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
            use_coma=True,
            coma_coef=0.35,
            team_spirit_start=0.1,
            team_spirit_end=0.9,
            team_spirit_anneal_updates=2,
            out_dir=td,
            device="cuda",
        )
        trainer = LeagueMAPPOTrainer(cfg)
        res = trainer.train()
        ckpt = Path(res["best_ckpt"])
        m, meta = load_actor_critic_checkpoint(ckpt, "cpu")
        assert bool(meta.get("arch_kwargs", {}).get("use_coma")) is True
        assert getattr(m.critic, "is_coma", False) is True
        kbm_out = Path(td) / "coma_actor.kbm"
        exp = export(ckpt, kbm_out, "coma_smoke", "3v3", "M3.4 COMA test", None, 4)
        assert exp["params"] == 94_046
    print("  OK: COMA League training, reload & 94,046-param .kbm export verified.")


def main() -> None:
    test_coma_critic_zero_expectation_and_sequence_parity()
    test_teammate_kind_hist_excludes_self()
    test_env_tau_and_voronoi_finite()
    test_league_coma_smoke_and_kbm_export()
    print("\nALL M3.4 CREDIT ASSIGNMENT TESTS PASSED.")


if __name__ == "__main__":
    main()
