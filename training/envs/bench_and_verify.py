"""M1.4 verification suite for football_gym (PyO3 + rayon + rust-numpy)."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import numpy as np
import football_gym as fg

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "training" / "out"


def test_shapes_and_masks() -> None:
    print("[1/3] Checking 11v11 and 3v3 shapes, dtypes, finiteness, and masks...")
    env11 = fg.VecMatchEnv(num_envs=4, seed=101, decision_interval=6, max_steps=50)
    obs = env11.reset()
    assert obs["obs"].shape == (4, 22, fg.EGO_OBS_DIM)
    assert obs["entities"].shape == (4, 22, fg.MAX_ENTITIES, fg.ENTITY_DIM)
    assert obs["entity_mask"].shape == (4, 22, fg.MAX_ENTITIES)
    assert obs["action_mask"].shape == (4, 22, fg.NUM_ACTION_KINDS)
    assert obs["obs"].dtype == np.float32
    assert obs["entities"].dtype == np.float32
    assert obs["entity_mask"].dtype == np.uint8
    assert obs["action_mask"].dtype == np.uint8
    assert np.isfinite(obs["obs"]).all()
    assert np.isfinite(obs["entities"]).all()
    # Every active player in 11v11 sees 21 other active players
    assert np.all(obs["entity_mask"].sum(axis=-1) == 21)

    actions = np.zeros((4, 22, 4), dtype=np.uint8)
    actions[:, :, 1] = 16  # stay
    out = env11.step(actions)
    assert out["rewards"].shape == (4, 2)
    assert out["dones"].shape == (4,)
    assert out["scores"].shape == (4, 2)
    assert np.isfinite(out["obs"]).all()
    assert np.isfinite(out["entities"]).all()

    env3 = fg.VecMatchEnv(
        num_envs=2,
        seed=202,
        decision_interval=6,
        max_steps=50,
        home_slots=[0, 9, 10],
        away_slots=[0, 9, 10],
    )
    obs3 = env3.reset()
    # Each active player in 3v3 sees 5 other active players (2 teammates + 3 opponents)
    assert int(obs3["entity_mask"][0, 10].sum()) == 5
    # Inactive player slot 5 has zeroed mask & obs
    assert int(obs3["entity_mask"][0, 5].sum()) == 0
    assert np.all(obs3["obs"][0, 5] == 0.0)
    print("  OK: 11v11 and 3v3 shapes/masks/finiteness verified.")


def test_throughput() -> tuple[float, float]:
    num_envs = 256
    num_steps = 200
    interval = 6
    print(
        f"[2/3] Benchmarking throughput: {num_envs} envs x {num_steps} decision steps "
        f"(interval={interval})..."
    )
    env = fg.VecMatchEnv(
        num_envs=num_envs,
        seed=20020630,
        decision_interval=interval,
        max_steps=600,
    )
    env.reset()
    rng = np.random.default_rng(42)
    actions = np.zeros((num_envs, 22, 4), dtype=np.uint8)
    actions[:, :, 0] = rng.integers(0, 8, size=(num_envs, 22), dtype=np.uint8)
    actions[:, :, 1] = rng.integers(0, 17, size=(num_envs, 22), dtype=np.uint8)
    actions[:, :, 2] = rng.integers(0, 2, size=(num_envs, 22), dtype=np.uint8)
    actions[:, :, 3] = rng.integers(0, 3, size=(num_envs, 22), dtype=np.uint8)

    # Warmup
    for _ in range(5):
        env.step(actions)

    t0 = time.perf_counter()
    for _ in range(num_steps):
        env.step(actions)
    elapsed = time.perf_counter() - t0

    env_steps = num_envs * num_steps
    phys_frames = env_steps * interval
    env_sps = env_steps / elapsed
    phys_fps = phys_frames / elapsed
    print(
        f"  OK: {env_steps:,} env decision steps in {elapsed:.3f}s => "
        f"{env_sps:,.0f} env_steps/s ({phys_fps:,.0f} physics env-frames/s)"
    )
    assert env_sps >= 10_000.0, f"Throughput below target: {env_sps:,.0f} < 10,000 env_steps/s"
    return env_sps, phys_fps


def test_cross_process_kbrep_parity() -> str:
    print("[3/3] Verifying bit-for-bit cross-process PyO3 <-> kidbox-soccer .kbrep parity...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    replay_path = OUT_DIR / "verify_parity.kbrep"

    env = fg.VecMatchEnv(num_envs=4, seed=20261222, decision_interval=6, max_steps=1000)
    env.reset()
    env.start_recording(0, 0x1234_5678)

    rng = np.random.default_rng(7)
    for _ in range(150):
        actions = np.zeros((4, 22, 4), dtype=np.uint8)
        actions[:, :, 0] = rng.integers(0, 8, size=(4, 22), dtype=np.uint8)
        actions[:, :, 1] = rng.integers(0, 17, size=(4, 22), dtype=np.uint8)
        actions[:, :, 2] = rng.integers(0, 4, size=(4, 22), dtype=np.uint8)
        actions[:, :, 3] = rng.integers(0, 3, size=(4, 22), dtype=np.uint8)
        env.step(actions)

    py_checksum = f"{env.env_checksum(0):016x}"
    py_frames = env.env_frame_count(0)
    py_score = env.env_score(0)
    recorded_steps = env.save_recording(0, str(replay_path))
    assert recorded_steps == 150

    cmd = [
        "cargo",
        "run",
        "--quiet",
        "-p",
        "kidbox-soccer",
        "--",
        "--headless",
        "0",
        "--replay",
        str(replay_path),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    stdout = proc.stdout.strip()
    print(f"  kidbox-soccer: {stdout}")
    m = re.search(r"checksum=([0-9a-f]{16})", stdout)
    assert m is not None, f"Could not find checksum in output: {stdout}"
    cli_checksum = m.group(1)
    assert cli_checksum == py_checksum, (
        f"Checksum mismatch! PyO3={py_checksum} vs kidbox-soccer={cli_checksum}"
    )
    print(
        f"  OK: exact parity! frames={py_frames}, score={py_score}, checksum={py_checksum}, "
        f"file={replay_path.stat().st_size} bytes"
    )
    return py_checksum


def main() -> None:
    test_shapes_and_masks()
    test_throughput()
    test_cross_process_kbrep_parity()
    print("\nALL M1.4 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
