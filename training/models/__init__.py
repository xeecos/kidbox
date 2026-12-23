"""Shared actor-critic model registry (M2 DeepSets + M3.1 Entity Self-Attention + GRU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .attention_gru import (
    AttentionGruActor,
    AttentionGruActorCritic,
    ComaRecurrentCentralizedCritic,
    RecurrentCentralizedCritic,
)
from .baseline_actor_critic import (
    EGO_OBS_DIM,
    ENTITY_DIM,
    GLOBAL_STATE_DIM,
    MAX_ENTITIES,
    NUM_ACTION_KINDS,
    NUM_MOVE_DIRS,
    NUM_POWER,
    NUM_SPRINT,
    CentralizedCritic,
    DeepSetsActor,
    SharedActorCritic,
)


def build_actor_critic(
    arch: str = "deepsets",
    **kwargs: Any,
) -> SharedActorCritic | AttentionGruActorCritic:
    norm = arch.strip().lower()
    if norm == "deepsets":
        allowed = {
            "ego_dim",
            "entity_dim",
            "global_state_dim",
            "ent_hidden",
            "actor_hidden",
            "critic_hidden",
        }
        return SharedActorCritic(**{k: v for k, v in kwargs.items() if k in allowed})
    if norm == "attn_gru":
        allowed = {
            "ego_dim",
            "entity_dim",
            "global_state_dim",
            "d_model",
            "num_heads",
            "fc1_dim",
            "actor_hidden",
            "critic_hidden",
            "use_coma",
        }
        return AttentionGruActorCritic(**{k: v for k, v in kwargs.items() if k in allowed})
    raise ValueError(f"Unknown model arch: {arch!r} (expected 'deepsets' or 'attn_gru')")


def load_actor_critic_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[SharedActorCritic | AttentionGruActorCritic, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    meta = payload.get("meta", {}) or {}
    arch = str(meta.get("arch", "deepsets")).strip().lower()
    if arch == "attn_gru":
        kwargs = dict(meta.get("arch_kwargs", {}))
        model = AttentionGruActorCritic(**kwargs).to(device)
    elif arch == "deepsets":
        model = SharedActorCritic().to(device)
    else:
        raise ValueError(f"Unsupported checkpoint arch: {arch!r}")
    model.actor.load_state_dict(payload["actor_state"])
    model.critic.load_state_dict(payload["critic_state"])
    return model, meta


__all__ = [
    "EGO_OBS_DIM",
    "ENTITY_DIM",
    "GLOBAL_STATE_DIM",
    "MAX_ENTITIES",
    "NUM_ACTION_KINDS",
    "NUM_MOVE_DIRS",
    "NUM_POWER",
    "NUM_SPRINT",
    "DeepSetsActor",
    "CentralizedCritic",
    "SharedActorCritic",
    "AttentionGruActor",
    "RecurrentCentralizedCritic",
    "ComaRecurrentCentralizedCritic",
    "AttentionGruActorCritic",
    "build_actor_critic",
    "load_actor_critic_checkpoint",
]
