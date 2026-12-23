"""CLI entry point for M3.3 PFSP + Elo + Cross-Play League training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

TRAINING_ROOT = Path(__file__).resolve().parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from league import LeagueConfig, LeagueMAPPOTrainer


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PFSP + Cross-Play League MAPPO")
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--init-actor", type=str, default=None)
    ap.add_argument("--updates", type=int, default=None)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    if args.updates is not None:
        raw["total_updates"] = args.updates
    if args.out_dir is not None:
        raw["out_dir"] = args.out_dir
    if args.device is not None:
        raw["device"] = args.device

    cfg = LeagueConfig(**raw)
    trainer = LeagueMAPPOTrainer(cfg)
    if args.init_actor:
        trainer.load_actor_weights(args.init_actor, load_critic=False)
    trainer.train()


if __name__ == "__main__":
    main()
