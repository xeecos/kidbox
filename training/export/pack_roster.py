#!/usr/bin/env python3
"""M4.3: Export & validate the 6-model difficulty/style `.kbm` roster pack.

Outputs into `examples/soccer/assets/models/roster/` (leaving legacy `m2_*.kbm` untouched):
  - beginner_rookie.kbm     (BC rookie, Elo 980, Beginner)
  - amateur_balanced.kbm    (M2 DeepSets balanced, Elo 1015, Amateur)
  - pro_balanced.kbm        (M3.2 cross-position wide balanced, Elo 1050, Professional)
  - pro_high_press.kbm      (M3.3 League high-press specialist, Elo 1058, Professional)
  - pro_possession_cmd.kbm  (M4.1 possession & command-responsive specialist, Elo 1051, Professional)
  - top_counter.kbm         (M3.4 COMA+Voronoi peak-Elo counter specialist, Elo 1073, TopPlayer)
Plus `manifest.json` documenting sizes, params, and the 16-team style mapping.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPORT_DIR = Path(__file__).resolve().parent
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

from export_kbm import export as export_kbm

OUT_DIR = ROOT / "examples" / "soccer" / "assets" / "models" / "roster"

MAX_SINGLE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 6_000_000

PROFILES = [
    {
        "id": "beginner_rookie",
        "ckpt": ROOT / "training/out/bc/bc_11v11_attn_gru.pt",
        "style": "rookie",
        "elo": 980,
        "tier": "beginner",
        "description": "M3.1 BC rookie baseline (Beginner)",
    },
    {
        "id": "amateur_balanced",
        "ckpt": ROOT / "training/out/m2_11v11_deploy/best.pt",
        "style": "balanced",
        "elo": 1015,
        "tier": "amateur",
        "description": "M2 11v11 DeepSets balanced (Amateur)",
    },
    {
        "id": "pro_balanced",
        "ckpt": ROOT / "training/out/m3_2_11v11_crosspos/best.pt",
        "style": "balanced",
        "elo": 1050,
        "tier": "professional",
        "description": "M3.2 cross-position wide balanced (Professional)",
    },
    {
        "id": "pro_high_press",
        "ckpt": ROOT / "training/out/m3_3_league_11v11/latest.pt",
        "style": "high_press",
        "elo": 1058,
        "tier": "professional",
        "description": "M3.3 League high-press specialist (Professional)",
    },
    {
        "id": "pro_possession_cmd",
        "ckpt": ROOT / "training/out/m4_1_commander_11v11/snapshots/u0015.pt",
        "style": "possession",
        "elo": 1051,
        "tier": "professional",
        "description": "M4.1 possession & command-responsive specialist",
    },
    {
        "id": "top_counter",
        "ckpt": ROOT / "training/out/m3_4_credit_11v11/latest.pt",
        "style": "counter",
        "elo": 1073,
        "tier": "top",
        "description": "M3.4 COMA+Voronoi peak-Elo counter specialist (TopPlayer)",
    },
]

TEAM_STYLE_MAP = [
    ("BRA", "possession"),
    ("FRA", "counter"),
    ("ARG", "possession"),
    ("ITA", "counter"),
    ("ENG", "high_press"),
    ("GER", "high_press"),
    ("ESP", "possession"),
    ("NED", "possession"),
    ("POR", "balanced"),
    ("JPN", "possession"),
    ("KOR", "high_press"),
    ("CHN", "balanced"),
    ("CZE", "counter"),
    ("SWE", "high_press"),
    ("WXI", "balanced"),
    ("EXI", "counter"),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    manifest_profiles = []
    for p in PROFILES:
        ckpt: Path = p["ckpt"]
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
        out_path = OUT_DIR / f"{p['id']}.kbm"
        res = export_kbm(
            ckpt=ckpt,
            out=out_path,
            name=p["id"],
            scenario="11v11",
            description=p["description"],
            golden_out=None,
            golden_n=0,
            extra_meta={
                "style": p["style"],
                "elo": str(p["elo"]),
                "tier": p["tier"],
            },
        )
        nbytes = int(res["bytes"])
        assert nbytes < MAX_SINGLE_BYTES, f"{p['id']} exceeds 1 MB: {nbytes} bytes"
        total_bytes += nbytes
        manifest_profiles.append(
            {
                "id": p["id"],
                "file": out_path.name,
                "arch": res["arch"],
                "params": int(res["params"]),
                "bytes": nbytes,
                "style": p["style"],
                "elo": int(p["elo"]),
                "tier": p["tier"],
                "description": p["description"],
            }
        )
        print(
            f"[roster] {out_path.name:24s} arch={res['arch']:8s} "
            f"params={res['params']:6d} bytes={nbytes:7d} "
            f"style={p['style']:10s} elo={p['elo']}"
        )

    assert total_bytes < MAX_TOTAL_BYTES, f"Total pack exceeds 6 MB: {total_bytes} bytes"
    manifest = {
        "version": 1,
        "count": len(manifest_profiles),
        "total_bytes": total_bytes,
        "profiles": manifest_profiles,
        "team_styles": {code: style for code, style in TEAM_STYLE_MAP},
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[roster] total={total_bytes} bytes ({total_bytes / 1024 / 1024:.2f} MB) -> {manifest_path}")


if __name__ == "__main__":
    main()
