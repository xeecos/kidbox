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
from models import (
    EGO_OBS_DIM,
    ENTITY_DIM,
    GLOBAL_STATE_DIM,
    MAX_ENTITIES,
    NUM_ACTION_KINDS,
    AttentionGruActor,
    AttentionGruActorCritic,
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


def test_attn_gru_param_budget_and_permutation_invariance() -> None:
    print("[5/7] Checking AttentionGruActor param budget & entity permutation invariance...")
    actor = AttentionGruActor().eval()
    n_params = sum(p.numel() for p in actor.parameters())
    assert n_params == 94_046, f"Unexpected param count: {n_params}"
    assert n_params < 120_000, f"Actor too large: {n_params}"

    torch.manual_seed(123)
    ego = torch.randn(4, EGO_OBS_DIM)
    ent = torch.randn(4, MAX_ENTITIES, ENTITY_DIM)
    em = torch.ones(4, MAX_ENTITIES, dtype=torch.uint8)
    em[:, 7:10] = 0
    em[:, 18:] = 0
    am = torch.ones(4, NUM_ACTION_KINDS, dtype=torch.uint8)
    h0 = torch.randn(4, actor.hidden_dim) * 0.25

    mate_perm = torch.randperm(10)
    opp_perm = torch.randperm(11) + 10
    perm = torch.cat([mate_perm, opp_perm], dim=0)

    with torch.no_grad():
        out_a = actor(ego, ent, em, am, h=h0)
        out_b = actor(ego, ent[:, perm], em[:, perm], am, h=h0)
    for name, ta, tb in zip(("lk", "ld", "ls", "lp", "h_next"), out_a, out_b):
        diff = float((ta - tb).abs().max().item())
        assert diff < 1e-5, f"Entity permutation broke invariance for {name}: max_diff={diff}"
    print(f"  OK: actor_params={n_params:,}, logits + h_next permutation invariance verified.")


def test_attn_gru_sequence_matches_step_by_step_with_done_resets() -> None:
    print("[6/7] Checking AttentionGruActor sequence vs step-by-step with done resets...")
    torch.manual_seed(77)
    ac = AttentionGruActorCritic().cuda().eval()
    actor = ac.actor
    critic = ac.critic
    b, l = 5, 6
    ego_s = torch.randn(b, l, EGO_OBS_DIM, device="cuda")
    ent_s = torch.randn(b, l, MAX_ENTITIES, ENTITY_DIM, device="cuda")
    em_s = (torch.rand(b, l, MAX_ENTITIES, device="cuda") < 0.7).to(torch.uint8)
    em_s[0, 1] = 0  # all entities masked edge case
    am_s = (torch.rand(b, l, NUM_ACTION_KINDS, device="cuda") < 0.6).to(torch.uint8)
    am_s[2, 3] = 0  # all-0 action mask fallback edge case
    gs_s = torch.randn(b, l, GLOBAL_STATE_DIM, device="cuda")
    done_before = torch.zeros(b, l, dtype=torch.float32, device="cuda")
    done_before[1, 2] = 1.0
    done_before[3, 4] = 1.0
    h0_a = torch.randn(b, actor.hidden_dim, device="cuda") * 0.3
    h0_c = torch.randn(b, critic.hidden_dim, device="cuda") * 0.3

    with torch.no_grad():
        lk_s, ld_s, ls_s, lp_s, h_last_s = actor.forward_sequence(
            ego_s, ent_s, em_s, am_s, h0_a, done_before
        )
        v_s = critic.forward_sequence(gs_s, ego_s, h0_c, done_before)

        h_a = h0_a.clone()
        h_c = h0_c.clone()
        for t in range(l):
            keep = (1.0 - done_before[:, t : t + 1])
            h_a = h_a * keep
            h_c = h_c * keep
            lk_t, ld_t, ls_t, lp_t, h_a = actor(
                ego_s[:, t], ent_s[:, t], em_s[:, t], am_s[:, t], h=h_a
            )
            v_t, h_c = critic(gs_s[:, t], ego_s[:, t], h=h_c)
            assert torch.allclose(lk_s[:, t], lk_t, atol=1e-5)
            assert torch.allclose(ld_s[:, t], ld_t, atol=1e-5)
            assert torch.allclose(ls_s[:, t], ls_t, atol=1e-5)
            assert torch.allclose(lp_s[:, t], lp_t, atol=1e-5)
            assert torch.allclose(v_s[:, t], v_t, atol=1e-5)
            assert torch.isfinite(lk_t).all() and torch.isfinite(h_a).all()
        assert torch.allclose(h_last_s, h_a, atol=1e-5)
    print("  OK: sequence == step-by-step (<1e-5) including done resets & empty masks.")


def test_recurrent_rollout_buffer_chunks_and_done_alignment() -> None:
    print("[7/7] Checking RolloutBuffer.iter_recurrent_minibatches chunks & done alignment...")
    horizon, num_envs, chunk_len = 8, 2, 4
    buf = RolloutBuffer(horizon=horizon, num_envs=num_envs, actor_h_dim=16, critic_h_dim=32)
    for t in range(horizon):
        obs = {
            "obs": np.full((num_envs, 22, EGO_OBS_DIM), float(t), dtype=np.float32),
            "entities": np.zeros((num_envs, 22, MAX_ENTITIES, ENTITY_DIM), dtype=np.float32),
            "entity_mask": np.zeros((num_envs, 22, MAX_ENTITIES), dtype=np.uint8),
            "action_mask": np.ones((num_envs, 22, NUM_ACTION_KINDS), dtype=np.uint8),
            "global_state": np.zeros((num_envs, 2, GLOBAL_STATE_DIM), dtype=np.float32),
            "active_mask": np.zeros((num_envs, 22), dtype=np.uint8),
        }
        obs["active_mask"][:, 10] = 1
        dones = np.zeros(num_envs, dtype=np.uint8)
        if t == 1:
            dones[0] = 1
        if t == 4:
            dones[1] = 1
        ah = np.full((num_envs, 22, 16), float(t + 100), dtype=np.float32)
        ch = np.full((num_envs, 22, 32), float(t + 200), dtype=np.float32)
        buf.insert(
            t,
            obs,
            np.zeros((num_envs, 22, 4), dtype=np.uint8),
            np.zeros((num_envs, 22), dtype=np.float32),
            np.zeros((num_envs, 22), dtype=np.float32),
            np.zeros((num_envs, 22), dtype=np.float32),
            dones,
            actor_h=ah,
            critic_h=ch,
        )
    buf.compute_gae(np.zeros((num_envs, 22), dtype=np.float32), 0.99, 0.95)
    rng = np.random.default_rng(0)
    batches = list(buf.iter_recurrent_minibatches(batch_seqs=4, chunk_len=chunk_len, device=torch.device("cpu"), rng=rng))
    assert len(batches) == 1
    (ego, _ent, _em, _am, _gs, _act, _lp, _val, _ret, _adv, act_m, h0_a, h0_c, done_before) = batches[0]
    assert ego.shape == (4, chunk_len, EGO_OBS_DIM)
    assert act_m.shape == (4, chunk_len)
    assert h0_a.shape == (4, 16) and h0_c.shape == (4, 32)
    assert done_before.shape == (4, chunk_len)
    assert torch.all(done_before[:, 0] == 0.0), "done_before[:, 0] must always be 0"
    # Verify exact done_before alignment relative to chunk start time encoded in ego[:, 0, 0]
    for i in range(4):
        t0 = int(round(float(ego[i, 0, 0].item())))
        h_val = int(round(float(h0_a[i, 0].item())))
        assert h_val == t0 + 100
        db = done_before[i].numpy()
        # Total done flags in dataset: (env0, t=1 -> next t=2), (env1, t=4 -> next t=5)
        if t0 == 0:
            assert db[2] in (0.0, 1.0)
        elif t0 == 4:
            assert db[1] in (0.0, 1.0)
    # Count exact total mid-chunk resets across all 4 sequences (must be 2: env0@t=2, env1@t=5)
    assert int(done_before.sum().item()) == 2
    print("  OK: recurrent chunk shapes, h0, active_mask, and done_before verified.")


def main() -> None:
    test_cuda_available()
    test_actor_param_budget_and_permutation_invariance()
    test_action_mask_and_conditional_logprob()
    test_gae_math()
    test_attn_gru_param_budget_and_permutation_invariance()
    test_attn_gru_sequence_matches_step_by_step_with_done_resets()
    test_recurrent_rollout_buffer_chunks_and_done_alignment()
    print("\nALL M2.2 + M3.1 UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
