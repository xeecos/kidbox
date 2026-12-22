"""Shared-parameter MAPPO Actor (DeepSets + masked factorized heads) & Centralized Critic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

EGO_OBS_DIM = 48
MAX_ENTITIES = 21
ENTITY_DIM = 12
GLOBAL_STATE_DIM = 148
NUM_ACTION_KINDS = 8
NUM_MOVE_DIRS = 17  # 0..15 directions + 16 stay
NUM_SPRINT = 2
NUM_POWER = 3

# ActionKind constants matching crates/football-core/src/action_exec.rs
KIND_MOVE = 0
KIND_SHORT_PASS = 1
KIND_THROUGH_PASS = 2
KIND_LONG_PASS = 3
KIND_SHOT = 4
KIND_PRESS = 5
KIND_SLIDE = 6
KIND_CONTAIN = 7

FLAG_SPRINT = 1


def _ortho_init(layer: nn.Linear, gain: float = float(np.sqrt(2.0))) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class DeepSetsActor(nn.Module):
    """Lightweight permutation-invariant shared actor (~36K params, pure-Rust export friendly)."""

    def __init__(
        self,
        ego_dim: int = EGO_OBS_DIM,
        entity_dim: int = ENTITY_DIM,
        ent_hidden: int = 32,
        hidden_dim: int = 128,
        num_kinds: int = NUM_ACTION_KINDS,
        num_dirs: int = NUM_MOVE_DIRS,
    ) -> None:
        super().__init__()
        self.ego_dim = ego_dim
        self.entity_dim = entity_dim
        self.ent_hidden = ent_hidden
        self.hidden_dim = hidden_dim

        self.ent_fc = _ortho_init(nn.Linear(entity_dim, ent_hidden))
        trunk_in = ego_dim + ent_hidden * 2
        self.fc1 = _ortho_init(nn.Linear(trunk_in, hidden_dim))
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = _ortho_init(nn.Linear(hidden_dim, hidden_dim))
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.head_kind = _ortho_init(nn.Linear(hidden_dim, num_kinds), gain=0.01)
        self.head_dir = _ortho_init(nn.Linear(hidden_dim, num_dirs), gain=0.01)
        self.head_sprint = _ortho_init(nn.Linear(hidden_dim, NUM_SPRINT), gain=0.01)
        self.head_power = _ortho_init(nn.Linear(hidden_dim, NUM_POWER), gain=0.01)

    def forward(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = entity_mask.to(entities.dtype)
        h_ent = F.relu(self.ent_fc(entities)) * mask.unsqueeze(-1)

        # Teammates: slots 0..10 (up to 10 other mates), Opponents: slots 10..21 (up to 11 opps)
        mate_mask = mask[:, :10]
        opp_mask = mask[:, 10:]
        mate_denom = mate_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        opp_denom = opp_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mate_pool = h_ent[:, :10].sum(dim=1) / mate_denom
        opp_pool = h_ent[:, 10:].sum(dim=1) / opp_denom

        x = torch.cat([ego, mate_pool, opp_pool], dim=-1)
        x = torch.tanh(self.ln1(self.fc1(x)))
        x = torch.tanh(self.ln2(self.fc2(x)))

        logits_kind = self.head_kind(x)
        am = action_mask.bool().clone()
        # Defensive guard: never leave an all-False row (would produce NaN in softmax)
        empty_rows = ~am.any(dim=-1)
        if empty_rows.any():
            am[empty_rows, 0] = True
        logits_kind = logits_kind.masked_fill(~am, -1e9)

        logits_dir = self.head_dir(x)
        logits_sprint = self.head_sprint(x)
        logits_power = self.head_power(x)
        return logits_kind, logits_dir, logits_sprint, logits_power

    @torch.no_grad()
    def sample_and_logprob(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lk, ld, ls, lp = self.forward(ego, entities, entity_mask, action_mask)
        dk = Categorical(logits=lk)
        dd = Categorical(logits=ld)
        ds = Categorical(logits=ls)
        dp = Categorical(logits=lp)

        if deterministic:
            kind = lk.argmax(dim=-1)
            move_dir = ld.argmax(dim=-1)
            sprint = ls.argmax(dim=-1)
            power = lp.argmax(dim=-1)
        else:
            kind = dk.sample()
            move_dir = dd.sample()
            sprint = ds.sample()
            power = dp.sample()

        use_sprint = (kind == KIND_MOVE) | (kind == KIND_PRESS)
        use_power = (kind >= KIND_SHORT_PASS) & (kind <= KIND_SHOT)

        log_prob = (
            dk.log_prob(kind)
            + dd.log_prob(move_dir)
            + use_sprint.float() * ds.log_prob(sprint)
            + use_power.float() * dp.log_prob(power)
        )

        flags = torch.where(use_sprint & (sprint == 1), FLAG_SPRINT, 0).to(torch.uint8)
        param = torch.where(use_power, power, torch.ones_like(power)).to(torch.uint8)
        actions_u8 = torch.stack(
            [kind.to(torch.uint8), move_dir.to(torch.uint8), flags, param], dim=-1
        )
        return actions_u8, log_prob

    def evaluate_actions(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions_u8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lk, ld, ls, lp = self.forward(ego, entities, entity_mask, action_mask)
        dk = Categorical(logits=lk)
        dd = Categorical(logits=ld)
        ds = Categorical(logits=ls)
        dp = Categorical(logits=lp)

        kind = actions_u8[:, 0].long().clamp(0, NUM_ACTION_KINDS - 1)
        move_dir = actions_u8[:, 1].long().clamp(0, NUM_MOVE_DIRS - 1)
        sprint = (actions_u8[:, 2].long() & FLAG_SPRINT).clamp(0, NUM_SPRINT - 1)
        power = (actions_u8[:, 3].long() & 0x03).clamp(0, NUM_POWER - 1)

        use_sprint = ((kind == KIND_MOVE) | (kind == KIND_PRESS)).float()
        use_power = ((kind >= KIND_SHORT_PASS) & (kind <= KIND_SHOT)).float()

        log_prob = (
            dk.log_prob(kind)
            + dd.log_prob(move_dir)
            + use_sprint * ds.log_prob(sprint)
            + use_power * dp.log_prob(power)
        )
        entropy = (
            dk.entropy()
            + dd.entropy()
            + use_sprint * ds.entropy()
            + use_power * dp.entropy()
        )
        return log_prob, entropy


class CentralizedCritic(nn.Module):
    """CTDE centralized value network (offline training only)."""

    def __init__(
        self,
        global_state_dim: int = GLOBAL_STATE_DIM,
        ego_dim: int = EGO_OBS_DIM,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.fc1 = _ortho_init(nn.Linear(global_state_dim + ego_dim, hidden_dim))
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = _ortho_init(nn.Linear(hidden_dim, hidden_dim))
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.v_head = _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(self, global_state: torch.Tensor, ego: torch.Tensor) -> torch.Tensor:
        x = torch.cat([global_state, ego], dim=-1)
        x = torch.tanh(self.ln1(self.fc1(x)))
        x = torch.tanh(self.ln2(self.fc2(x)))
        return self.v_head(x).squeeze(-1)


class SharedActorCritic(nn.Module):
    def __init__(
        self,
        ego_dim: int = EGO_OBS_DIM,
        entity_dim: int = ENTITY_DIM,
        global_state_dim: int = GLOBAL_STATE_DIM,
        ent_hidden: int = 32,
        actor_hidden: int = 128,
        critic_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.actor = DeepSetsActor(
            ego_dim=ego_dim,
            entity_dim=entity_dim,
            ent_hidden=ent_hidden,
            hidden_dim=actor_hidden,
        )
        self.critic = CentralizedCritic(
            global_state_dim=global_state_dim,
            ego_dim=ego_dim,
            hidden_dim=critic_hidden,
        )

    def save_checkpoint(self, path: str | Path, meta: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "actor_state": self.actor.state_dict(),
            "critic_state": self.critic.state_dict(),
            "meta": meta or {},
        }
        torch.save(payload, p)

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> tuple["SharedActorCritic", dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls().to(device)
        model.actor.load_state_dict(payload["actor_state"])
        model.critic.load_state_dict(payload["critic_state"])
        return model, payload.get("meta", {})
