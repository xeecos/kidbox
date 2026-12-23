"""Elo rating engine for M3.3 PFSP League & Cross-Play ladder."""

from __future__ import annotations

from dataclasses import dataclass

# Frozen scripted anchors anchoring the Elo scale across training runs
SCRIPTED_ANCHORS: list[tuple[str, str, float]] = [
    ("scripted_beginner", "beginner", 800.0),
    ("scripted_amateur", "amateur", 1000.0),
    ("scripted_pro", "professional", 1200.0),
    ("scripted_top", "top", 1400.0),
]


@dataclass(frozen=True)
class EloResult:
    rating_a: float
    rating_b: float
    delta_a: float
    delta_b: float


def expected_score(rating_a: float, rating_b: float) -> float:
    diff = max(-1200.0, min(1200.0, float(rating_b) - float(rating_a)))
    return 1.0 / (1.0 + 10.0 ** (diff / 400.0))


def update_elo(
    rating_a: float,
    rating_b: float,
    score_a: float,
    k: float = 24.0,
    frozen_a: bool = False,
    frozen_b: bool = False,
) -> tuple[float, float]:
    """Single-match Elo update (`score_a` in `{0.0, 0.5, 1.0}` or win+0.5*draw rate)."""
    exp_a = expected_score(rating_a, rating_b)
    delta_a = k * (float(score_a) - exp_a)
    new_a = float(rating_a) if frozen_a else float(rating_a) + delta_a
    new_b = float(rating_b) if frozen_b else float(rating_b) - delta_a
    return new_a, new_b


def update_elo_from_wdl(
    rating_a: float,
    rating_b: float,
    wins: int,
    draws: int,
    losses: int,
    k: float = 24.0,
    frozen_a: bool = False,
    frozen_b: bool = False,
) -> tuple[float, float]:
    """Batch Elo update over a W/D/L mini-tournament."""
    total = int(wins) + int(draws) + int(losses)
    if total <= 0:
        return float(rating_a), float(rating_b)
    score_rate = (float(wins) + 0.5 * float(draws)) / float(total)
    return update_elo(
        rating_a,
        rating_b,
        score_rate,
        k=k * min(2.0, max(0.5, (total / 8.0) ** 0.5)),
        frozen_a=frozen_a,
        frozen_b=frozen_b,
    )
