#!/usr/bin/env python3
"""1-Day RTX 4060 GPU Full-Parameter Evolution Orchestrator (New Physics v2).

Runs 3 sequential PFSP + Elo + Cross-Play + COMA LeagueMAPPO stages:
  Stage 1: Possession & Command-Responsive (`v2_1day_possession`, 2400 updates)
  Stage 2: Autonomous Counter & Sparse-Goal (`v2_1day_counter`, 2100 updates)
  Stage 3: High-Press Specialist (`v2_1day_press`, 1500 updates)

Exports upgraded `.kbm` weights to `training/out/v2_1day_roster/`, verifies size budgets,
copies into `examples/soccer/assets/models/roster/`, and runs the Rust golden parity suite.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = ROOT / "training"
OUT_ROOT = TRAINING_DIR / "out"
LOG_PATH = OUT_ROOT / "v2_1day_evolution.log"
EXPORT_DIR = OUT_ROOT / "v2_1day_roster"
ROSTER_DIR = ROOT / "examples" / "soccer" / "assets" / "models" / "roster"
MAX_SINGLE_BYTES = 1_000_000

EXPORT_SRC = TRAINING_DIR / "export"
if str(EXPORT_SRC) not in sys.path:
    sys.path.insert(0, str(EXPORT_SRC))

from export_kbm import export as export_kbm  # noqa: E402


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_stage(
    name: str,
    cfg_path: Path,
    init_actor: Path,
    extra_pool: list[Path],
) -> Path:
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_dir = ROOT / raw["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = list(raw.get("seed_pool_ckpts", []))
    for ep in extra_pool:
        rel = str(ep.relative_to(ROOT)).replace("\\", "/") if ep.is_relative_to(ROOT) else str(ep)
        if ep.is_file() and rel not in pool:
            pool.append(rel)
    raw["seed_pool_ckpts"] = pool

    resolved_cfg = out_dir / "resolved_config.yaml"
    resolved_cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    cmd = [
        sys.executable,
        "-u",
        str(TRAINING_DIR / "train_league.py"),
        "--config",
        str(resolved_cfg),
        "--init-actor",
        str(init_actor),
        "--device",
        "cuda",
    ]
    log(f"=== START {name} | updates={raw['total_updates']} | init={init_actor} | pool={len(pool)} ===")
    t0 = time.time()
    with LOG_PATH.open("a", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\r\n")
            print(line, flush=True)
            logf.write(line + "\n")
            logf.flush()
        rc = proc.wait()
    elapsed_h = (time.time() - t0) / 3600.0
    if rc != 0:
        log(f"!!! FAILED {name} (exit={rc}) after {elapsed_h:.2f}h")
        raise RuntimeError(f"Stage {name} failed with exit code {rc}")
    log(f"=== DONE {name} in {elapsed_h:.2f}h ===")
    return out_dir


def read_best_elo(out_dir: Path) -> float | None:
    pool_file = out_dir / "league_pool.json"
    if not pool_file.is_file():
        return None
    try:
        data = json.loads(pool_file.read_text(encoding="utf-8"))
        entries = data.get("entries", data) if isinstance(data, dict) else data
        elos = [float(e.get("elo", 0.0)) for e in entries if isinstance(e, dict) and "elo" in e]
        return max(elos) if elos else None
    except Exception:
        return None


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log("============================================================")
    log("Starting 1-Day RTX 4060 GPU Evolution Campaign (New Physics v2)")
    log("============================================================")
    t_all = time.time()

    s1_init = ROOT / "training/out/m4_1_commander_11v11/snapshots/u0015.pt"
    s1_dir = run_stage(
        "Stage1_Possession_Cmd",
        TRAINING_DIR / "configs/v2_1day_possession.yaml",
        s1_init,
        [],
    )
    s1_best = s1_dir / "best.pt"
    s1_latest = s1_dir / "latest.pt"

    s2_dir = run_stage(
        "Stage2_Counter_Autonomous",
        TRAINING_DIR / "configs/v2_1day_counter.yaml",
        s1_best,
        [s1_best, s1_latest],
    )
    s2_best = s2_dir / "best.pt"

    s3_dir = run_stage(
        "Stage3_HighPress_PFSP",
        TRAINING_DIR / "configs/v2_1day_press.yaml",
        s1_best,
        [s1_best, s1_latest, s2_best],
    )
    s3_best = s3_dir / "best.pt"

    log("=== Exporting v2_1day_roster `.kbm` weights ===")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    exports = [
        ("pro_possession_cmd", s1_best, "possession", "v2 1-day new-physics possession & command specialist", s1_dir),
        ("pro_balanced", s1_latest, "balanced", "v2 1-day new-physics balanced specialist", s1_dir),
        ("top_counter", s2_best, "counter", "v2 1-day new-physics autonomous counter specialist", s2_dir),
        ("pro_high_press", s3_best, "high_press", "v2 1-day new-physics PFSP high-press specialist", s3_dir),
    ]
    report = []
    all_ok = True
    for pid, ckpt, style, desc, src_dir in exports:
        if not ckpt.is_file():
            log(f"!!! Missing checkpoint for {pid}: {ckpt}")
            all_ok = False
            continue
        out_path = EXPORT_DIR / f"{pid}.kbm"
        elo = read_best_elo(src_dir)
        elo_val = int(round(elo)) if elo is not None else 1080
        res = export_kbm(
            ckpt=ckpt,
            out=out_path,
            name=pid,
            scenario="11v11",
            description=desc,
            golden_out=None,
            golden_n=0,
            extra_meta={
                "profile_id": pid,
                "style": style,
                "elo": str(elo_val),
                "campaign": "v2_1day",
            },
        )
        size = out_path.stat().st_size
        if size > MAX_SINGLE_BYTES:
            log(f"!!! Size budget exceeded for {pid}: {size} bytes")
            all_ok = False
        info = {
            "id": pid,
            "ckpt": str(ckpt),
            "kbm": str(out_path),
            "size_bytes": size,
            "elo_peak": elo_val,
            "params": res.get("params"),
        }
        report.append(info)
        log(f"  Exported {pid}.kbm ({size:,} bytes, peak_elo={elo_val})")

    report_path = EXPORT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if all_ok and len(report) == len(exports):
        log("=== Installing upgraded weights into examples/soccer/assets/models/roster/ ===")
        backup_dir = OUT_ROOT / "roster_backup_pre_v2_1day"
        if not backup_dir.exists():
            shutil.copytree(ROSTER_DIR, backup_dir)
            log(f"  Backed up old roster to {backup_dir}")
        for info in report:
            src = Path(info["kbm"])
            dst = ROSTER_DIR / src.name
            shutil.copy2(src, dst)
            log(f"  Installed {dst.name} ({info['size_bytes']:,} bytes)")

        log("=== Running Rust golden parity test ===")
        gt = subprocess.run(
            ["cargo", "test", "-p", "football-ai-runtime", "--test", "golden"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        log(gt.stdout.strip())
        if gt.returncode != 0:
            log(gt.stderr.strip())
            log("!!! Golden test failed; restoring backup roster")
            for info in report:
                name = Path(info["kbm"]).name
                shutil.copy2(backup_dir / name, ROSTER_DIR / name)
        else:
            log("=== Golden parity verified! Ready to cross-compile & deploy to RK3528 ===")

    total_h = (time.time() - t_all) / 3600.0
    log(f"=== 1-DAY EVOLUTION COMPLETE in {total_h:.2f}h | report={report_path} ===")


if __name__ == "__main__":
    main()
