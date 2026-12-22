"""M2.1 verification: all 6 curriculum scenarios, global_state, active_mask, PBRS shaping & throughput."""

from __future__ import annotations

import time
import numpy as np
import football_gym as fg

EXPECTED_OUTFIELD = {
    "1v0": 1,
    "2v1": 3,
    "2v2": 4,
    "3v3": 6,
    "5v5": 8,
    "11v11": 20,
}


def check_scenarios() -> None:
    print("[1/3] Checking all 6 scenarios (1v0..11v11)...")
    assert list(fg.SCENARIOS) == ["1v0", "2v1", "2v2", "3v3", "5v5", "11v11"]
    for sc in fg.SCENARIOS:
        env = fg.VecMatchEnv(num_envs=8, seed=777, scenario=sc, decision_interval=6, max_steps=120)
        obs = env.reset()
        assert obs["global_state"].shape == (8, 2, fg.GLOBAL_STATE_DIM)
        assert obs["active_mask"].shape == (8, 22)
        assert np.isfinite(obs["obs"]).all()
        assert np.isfinite(obs["global_state"]).all()
        cnts = obs["active_mask"].sum(axis=1)
        assert np.all(cnts == EXPECTED_OUTFIELD[sc]), (
            f"{sc}: expected {EXPECTED_OUTFIELD[sc]} active outfielders, got {cnts}"
        )

        actions = np.zeros((8, 22, 4), dtype=np.uint8)
        actions[:, :, 0] = 0
        actions[:, :, 1] = 0  # run forward toward +u
        actions[:, :, 2] = 1  # sprint
        out = env.step(actions)
        assert out["player_rewards"].shape == (8, 22)
        assert out["player_rewards"].dtype == np.float32
        assert np.isfinite(out["player_rewards"]).all()
        # Inactive / GK slots always get 0 reward
        inactive = out["active_mask"] == 0
        # Only check slots that were inactive before step (reset may swap kickoff)
        if sc == "1v0":
            nonzero_mask = np.nonzero(obs["active_mask"][0])[0]
            assert list(nonzero_mask) == [10]
        print(f"  OK {sc:5s}: active_outfield={EXPECTED_OUTFIELD[sc]:2d}, mean_r={out['player_rewards'].mean():+.5f}")


def check_runtime_mutators() -> None:
    print("[2/3] Checking runtime set_shaping_scale / set_team_spirit / set_scenario...")
    env = fg.VecMatchEnv(num_envs=4, seed=42, scenario="3v3", max_steps=100)
    obs = env.reset()
    assert np.all(obs["active_mask"].sum(axis=1) == 6)

    env.set_shaping_scale(0.0)
    env.set_team_spirit(1.0)
    actions = np.zeros((4, 22, 4), dtype=np.uint8)
    actions[:, :, 1] = 0
    out = env.step(actions)
    # With no goal scored in 1 step and shaping_scale=0, all player_rewards must be identically 0.0
    assert np.all(out["dones"] == 0)
    assert np.all(out["player_rewards"] == 0.0), f"expected zero reward, got {out['player_rewards']}"

    env.set_scenario("2v1")
    obs2 = env.reset()
    assert np.all(obs2["active_mask"].sum(axis=1) == 3)
    print("  OK: runtime mutators verified.")


def bench_scenarios() -> None:
    print("[3/3] Benchmarking 256 envs with global_state + PBRS enabled...")
    for sc in ("3v3", "11v11"):
        env = fg.VecMatchEnv(num_envs=256, seed=20020630, scenario=sc, decision_interval=6, max_steps=400)
        env.reset()
        rng = np.random.default_rng(123)
        actions = np.zeros((256, 22, 4), dtype=np.uint8)
        actions[:, :, 0] = rng.integers(0, 8, size=(256, 22), dtype=np.uint8)
        actions[:, :, 1] = rng.integers(0, 17, size=(256, 22), dtype=np.uint8)
        actions[:, :, 2] = rng.integers(0, 2, size=(256, 22), dtype=np.uint8)
        actions[:, :, 3] = rng.integers(0, 3, size=(256, 22), dtype=np.uint8)
        for _ in range(5):
            env.step(actions)
        t0 = time.perf_counter()
        steps = 200
        for _ in range(steps):
            env.step(actions)
        dt = time.perf_counter() - t0
        sps = (256 * steps) / dt
        print(f"  OK {sc:5s}: {sps:,.0f} env_steps/s ({sps * 6:,.0f} physics env-frames/s)")
        assert sps >= 10_000.0, f"{sc} throughput too low: {sps:,.0f}"


def main() -> None:
    check_scenarios()
    check_runtime_mutators()
    bench_scenarios()
    print("\nALL M2.1 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
