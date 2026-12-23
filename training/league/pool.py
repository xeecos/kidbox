"""PFSP historical opponent pool, style tagging, Elo ladder & JSON registry (M3.3)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .elo import SCRIPTED_ANCHORS, update_elo_from_wdl


@dataclass
class PoolEntry:
    id: str
    kind: str  # "scripted" | "checkpoint"
    ckpt_path: str | None = None
    difficulty: str | None = None
    style: str = "balanced"  # "possession" | "high_press" | "counter" | "balanced"
    arch: str = "attn_gru"
    elo: float = 1000.0
    frozen_elo: bool = False
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    win_rate_ema: float = 0.5
    created_update: int = 0


def classify_style(metrics: dict[str, float]) -> str:
    """Heuristic tactical style label from evaluation summary stats."""
    poss = float(metrics.get("possession_share_pct", 50.0))
    passes = float(metrics.get("passes_per_ep", 0.0))
    tackles = float(metrics.get("tackles_per_ep", 0.0))
    long_passes = float(metrics.get("long_passes_per_ep", 0.0))
    shots = float(metrics.get("shots_per_ep", 0.0))

    if poss >= 54.0 and passes >= 4.0 and (long_passes / max(passes, 1.0)) < 0.65:
        return "possession"
    if tackles >= 2.0:
        return "high_press"
    if (passes >= 2.0 and (long_passes / max(passes, 1.0)) >= 0.70) or (poss < 44.0 and shots >= 0.4):
        return "counter"
    return "balanced"


def pfsp_weights(
    entries: list[PoolEntry],
    target_win_rate: float = 0.5,
    sigma: float = 0.18,
    floor: float = 0.08,
) -> np.ndarray:
    """Prioritized Fictitious Self-Play weights peaking at 40%–60% win rate."""
    if not entries:
        return np.zeros((0,), dtype=np.float64)
    p = np.asarray([e.win_rate_ema for e in entries], dtype=np.float64)
    s = max(float(sigma), 1e-3)
    w = np.exp(-(((p - float(target_win_rate)) / s) ** 2)) + float(floor)
    w = np.maximum(w, 1e-6)
    return w / w.sum()


class LeaguePool:
    def __init__(self, learner_elo: float = 1050.0) -> None:
        self.learner_elo: float = float(learner_elo)
        self.best_elo: float = float(learner_elo)
        self.entries: dict[str, PoolEntry] = {}

    def add_scripted_anchors(self) -> None:
        for entry_id, diff, elo in SCRIPTED_ANCHORS:
            if entry_id not in self.entries:
                self.entries[entry_id] = PoolEntry(
                    id=entry_id,
                    kind="scripted",
                    difficulty=diff,
                    style="balanced",
                    arch="scripted",
                    elo=float(elo),
                    frozen_elo=True,
                )

    def add_checkpoint(
        self,
        entry_id: str,
        ckpt_path: str | Path,
        arch: str = "attn_gru",
        style: str = "balanced",
        elo: float | None = None,
        created_update: int = 0,
    ) -> PoolEntry:
        if entry_id in self.entries:
            return self.entries[entry_id]
        entry = PoolEntry(
            id=entry_id,
            kind="checkpoint",
            ckpt_path=str(Path(ckpt_path).as_posix()),
            style=style,
            arch=arch,
            elo=float(self.learner_elo if elo is None else elo),
            frozen_elo=False,
            created_update=int(created_update),
        )
        self.entries[entry_id] = entry
        return entry

    def get(self, entry_id: str) -> PoolEntry | None:
        return self.entries.get(entry_id)

    def checkpoint_entries(self) -> list[PoolEntry]:
        return [e for e in self.entries.values() if e.kind == "checkpoint" and e.ckpt_path]

    def sample_opponent_pfsp(
        self,
        rng: np.random.Generator,
        include_scripted: bool = True,
        target_win_rate: float = 0.5,
        sigma: float = 0.18,
        floor: float = 0.08,
    ) -> PoolEntry:
        candidates = [
            e
            for e in self.entries.values()
            if include_scripted or e.kind == "checkpoint"
        ]
        if not candidates:
            raise RuntimeError("LeaguePool has no opponent candidates")
        probs = pfsp_weights(candidates, target_win_rate=target_win_rate, sigma=sigma, floor=floor)
        idx = int(rng.choice(len(candidates), p=probs))
        return candidates[idx]

    def sample_teammate_partner(
        self,
        rng: np.random.Generator,
        exclude_id: str | None = None,
        prefer_diverse_style: str | None = None,
    ) -> PoolEntry | None:
        cands = [
            e
            for e in self.checkpoint_entries()
            if exclude_id is None or e.id != exclude_id
        ]
        if not cands:
            return None
        weights = np.ones(len(cands), dtype=np.float64)
        if prefer_diverse_style is not None:
            for i, e in enumerate(cands):
                if e.style != prefer_diverse_style:
                    weights[i] = 2.0
        weights /= weights.sum()
        return cands[int(rng.choice(len(cands), p=weights))]

    def record_match_outcome(
        self,
        entry_id: str,
        learner_won: bool,
        draw: bool,
        ema_alpha: float = 0.15,
    ) -> None:
        entry = self.entries.get(entry_id)
        if entry is None:
            return
        entry.games += 1
        if draw:
            entry.draws += 1
            score = 0.5
        elif learner_won:
            entry.wins += 1
            score = 1.0
        else:
            entry.losses += 1
            score = 0.0
        a = max(0.01, min(1.0, float(ema_alpha)))
        entry.win_rate_ema = (1.0 - a) * entry.win_rate_ema + a * score

    def update_elo_matchup(
        self,
        entry_id: str,
        wins: int,
        draws: int,
        losses: int,
        k: float = 24.0,
    ) -> float:
        entry = self.entries.get(entry_id)
        if entry is None:
            return self.learner_elo
        new_learner, new_opp = update_elo_from_wdl(
            self.learner_elo,
            entry.elo,
            wins,
            draws,
            losses,
            k=k,
            frozen_a=False,
            frozen_b=entry.frozen_elo,
        )
        self.learner_elo = new_learner
        entry.elo = new_opp
        if self.learner_elo > self.best_elo:
            self.best_elo = self.learner_elo
        return self.learner_elo

    def leaderboard(self) -> list[PoolEntry]:
        return sorted(self.entries.values(), key=lambda e: e.elo, reverse=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "learner_elo": round(self.learner_elo, 2),
            "best_elo": round(self.best_elo, 2),
            "entries": [asdict(e) for e in self.leaderboard()],
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LeaguePool":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        pool = cls(learner_elo=float(data.get("learner_elo", 1050.0)))
        pool.best_elo = float(data.get("best_elo", pool.learner_elo))
        for raw in data.get("entries", []):
            entry = PoolEntry(**raw)
            pool.entries[entry.id] = entry
        return pool
