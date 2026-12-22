"""CLI entry point for Shared-Parameter MAPPO (CTDE) training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

TRAINING_ROOT = Path(__file__).resolve().parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from algo.mappo import MAPPOConfig, MAPPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train shared-parameter MAPPO on football_gym")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint .pt to resume")
    parser.add_argument(
        "--init-actor",
        type=str,
        default=None,
        help="Optional checkpoint .pt to warm-start actor weights only",
    )
    parser.add_argument("--updates", type=int, default=None, help="Override total_updates")
    parser.add_argument("--out-dir", type=str, default=None, help="Override output directory")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu)")
    args = parser.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    if args.updates is not None:
        raw["total_updates"] = args.updates
    if args.out_dir is not None:
        raw["out_dir"] = args.out_dir
    if args.device is not None:
        raw["device"] = args.device

    cfg = MAPPOConfig(**raw)
    trainer = MAPPOTrainer(cfg)
    if args.resume:
        trainer.resume(args.resume)
    elif args.init_actor:
        trainer.load_actor_weights(args.init_actor, load_critic=False)
    trainer.train()


if __name__ == "__main__":
    main()
