"""Unit tests for M2.2 DeepSetsActor, CentralizedCritic, and RolloutBuffer GAE."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from algo.mappo import RolloutBuffer
from models.baseline_actor_critic import (
    EGO_OBS_DIM,
    ENTITY_DIM,
    GLOBAL_STATE_DIM,
    MAX_ENTITIES,
    NUM_ACTION_KINDS,
    DeepSetsActor,
    SharedActorCritic,
)


def test_cuda_available() -> None:
    print("[1/4] Checking PyTorch CUDA...")
    assert torch.cuda.is_available(), "CUDA must be available on RTX 4060"
    print(f"  OK: torch={torch.__version__}, cuda={torch.version.cuda}, gpu={torch.cuda.get_device_name(0)}")


def test_actor_param_budget_and_permutation_invariance() -> None:
    print("[2/4] Checking DeepSetsActor param budget & entity permutation invariance...")
    actor = DeepSetsActor().eval()
    n_params = sum(p.numel() for p in actor.parameters())
    assert n_params < 50_000, f"Actor too large: {n_params}"

    torch.manual_seed(0)
    ego = torch.randn(4, EGO_OBS_DIM)
    ent = torch.randn(4, MAX_ENTITIES, ENTITY_DIM)
    em = torch.ones(4, MAX_ENTITIES, dtype=torch.uint8)
    em[:, 7:10] = 0
    em[:, 18:] = 0
    am = torch.ones(4, NUM_ACTION_KINDS, dtype=torch.uint8)

    mate_perm = torch.randperm(10)
    opp_perm = torch.randperm(11) + 10
    perm = torch.cat([mate_perm, opp_perm], dim=0)

    with torch.no_grad():
        out_a = actor(ego, ent, em, am)
        out_b = actor(ego, ent[:, perm], em[:, perm], am)
    for la, lb in zip(out_a, out_b):
        diff = float((la - lb).abs().max().item())
        assert diff < 1e-5, f"Entity permutation broke invariance: max_diff={diff}"
    print(f"  OK: actor_params={n_params:,}, permutation invariance verified.")


def test_action_mask_and_conditional_logprob() -> None:
    print("[3/4] Checking action mask & conditional sub-head log_prob invariance...")
    actor = DeepSetsActor().eval()
    ego = torch.randn(8, EGO_OBS_DIM)
    ent = torch.randn(8, MAX_ENTITIES, ENTITY_DIM)
    em = torch.ones(8, MAX_ENTITIES, dtype=torch.uint8)
    # Only MoveOrDribble (0) and PressTackle (5) are legal
    am = torch.zeros(8, NUM_ACTION_KINDS, dtype=torch.uint8)
    am[:, 0] = 1
    am[:, 5] = 1

    with torch.no_grad():
        lk, _, _, _ = actor(ego, ent, em, am)
        probs = torch.softmax(lk, dim=-1)
        forbidden = probs[:, [1, 2, 3, 4, 6, 7]].max().item()
        assert forbidden == 0.0, f"Masked action got nonzero prob: {forbidden}"

        acts, _ = actor.sample_and_logprob(ego, ent, em, am)
        assert torch.all((acts[:, 0] == 0) | (acts[:, 0] == 5))

        # Changing power field on MoveOrDribble (kind=0) must NOT change log_prob
        acts_a = torch.zeros(4, 4, dtype=torch.uint8)
        acts_a[:, 0] = 0
        acts_a[:, 1] = 3
        acts_a[:, 2] = 1
        acts_a[:, 3] = 0
        acts_b = acts_a.clone()
        acts_b[:, 3] = 2
        lp_a, ent_a = actor.evaluate_actions(ego[:4], ent[:4], em[:4], am[:4], acts_a)
        lp_b, ent_b = actor.evaluate_actions(ego[:4], ent[:4], em[:4], am[:4], acts_b)
        assert torch.allclose(lp_a, lp_b, atol=1e-6)
        assert torch.allclose(ent_a, ent_b, atol=1e-6)
    print("  OK: action masking & conditional log_prob verified.")


def test_gae_math() -> None:
    print("[4/4] Checking RolloutBuffer.compute_gae numerical accuracy...")
    buf = RolloutBuffer(horizon=3, num_envs=1)
    # Single agent slot 10 trajectory with a terminal boundary at t=1
    buf.rewards[:, 0, 10] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    buf.values[:, 0, 10] = np.array([0.5, 1.0, 1.5], dtype=np.float32)
    buf.dones[:, 0] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    last_val = np.zeros((1, 22), dtype=np.float32)
    last_val[0, 10] = 2.0

    gamma, lam = 0.9, 0.5
    buf.compute_gae(last_val, gamma, lam)

    # Hand-computed:
    # t=2: d2 = 3 + 0.9*2.0 - 1.5 = 3.3, adv2 = 3.3
    # t=1 (done=1): d1 = 2 + 0 - 1.0 = 1.0, adv1 = 1.0
    # t=0 (done=0): d0 = 1 + 0.9*1.0 - 0.5 = 1.4, adv0 = 1.4 + 0.9*0.5*1.0 = 1.85
    expected = np.array([1.85, 1.0, 3.3], dtype=np.float32)
    got = buf.advantages[:, 0, 10]
    assert np.allclose(got, expected, atol=1e-5), f"GAE mismatch: got={got} expected={expected}"

    # Verify SharedActorCritic forward shape on GPU
    ac = SharedActorCritic().cuda()
    gs = torch.randn(4, GLOBAL_STATE_DIM, device="cuda")
    ego = torch.randn(4, EGO_OBS_DIM, device="cuda")
    v = ac.critic(gs, ego)
    assert v.shape == (4,)
    print("  OK: GAE & GPU critic forward verified.")


def main() -> None:
    test_cuda_available()
    test_actor_param_budget_and_permutation_invariance()
    test_action_mask_and_conditional_logprob()
    test_gae_math()
    print("\nALL M2.2 UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
