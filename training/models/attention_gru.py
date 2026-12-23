"""Entity Self-Attention + GRU shared actor & recurrent centralized critic (M3.1).

Exact operator order matches pure-Rust `crates/football-ai-runtime/src/nn.rs`
(`arch = "attn_gru"`, numeric parity < 1e-5):
  1. Tokenization:
       t_0     = relu(ego_proj(ego))                    [B, d_model]
       t_{1+e} = relu(ent_proj(entities[e])) * mask[e]  [B, max_entities, d_model]
     Active token set S always includes token 0 (ego) + active entities (1 <= |S| <= 22).
  2. Masked Multi-Head Self-Attention (H heads, d_k = d_model / H, scale = 1/sqrt(d_k)):
       qkv     = attn_qkv(T)
       scores  = (Q @ K^T) * scale, masked_fill(~full_mask, -1e9)
       ctx     = softmax(scores, dim=-1) @ V
       T_out   = attn_ln(T + attn_out(ctx))
  3. Permutation-invariant readout:
       ego_attn  = T_out[:, 0]
       mate_pool = sum(T_out[:, 1:11] * mate_mask) / max(sum(mate_mask), 1)
       opp_pool  = sum(T_out[:, 11:22] * opp_mask) / max(sum(opp_mask), 1)
       trunk_in  = cat([ego, ego_attn, mate_pool, opp_pool], dim=-1)
  4. Trunk + GRUCell(fc1_dim, hidden_dim) with exact PyTorch gate order (r, z, n):
       x1     = tanh(ln1(fc1(trunk_in)))
       h_next = gru(x1, h_in)
  5. Four factorized heads + action mask on head_kind (all-False row -> kind 0 legal).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .baseline_actor_critic import (
    EGO_OBS_DIM,
    ENTITY_DIM,
    FLAG_SPRINT,
    GLOBAL_STATE_DIM,
    KIND_MOVE,
    KIND_PRESS,
    KIND_SHORT_PASS,
    KIND_SHOT,
    MAX_ENTITIES,
    NUM_ACTION_KINDS,
    NUM_MOVE_DIRS,
    NUM_POWER,
    NUM_SPRINT,
    _ortho_init,
)

MATE_SLOTS = 10


class AttentionGruActor(nn.Module):
    """Permutation-invariant Entity Self-Attention + GRU shared actor (~94K params)."""

    is_recurrent: bool = True

    def __init__(
        self,
        ego_dim: int = EGO_OBS_DIM,
        entity_dim: int = ENTITY_DIM,
        d_model: int = 32,
        num_heads: int = 4,
        fc1_dim: int = 64,
        hidden_dim: int = 128,
        num_kinds: int = NUM_ACTION_KINDS,
        num_dirs: int = NUM_MOVE_DIRS,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.ego_dim = ego_dim
        self.entity_dim = entity_dim
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.fc1_dim = fc1_dim
        self.hidden_dim = hidden_dim
        self.num_kinds = num_kinds
        self.num_dirs = num_dirs

        self.ego_proj = _ortho_init(nn.Linear(ego_dim, d_model))
        self.ent_proj = _ortho_init(nn.Linear(entity_dim, d_model))
        self.attn_qkv = _ortho_init(nn.Linear(d_model, 3 * d_model), gain=1.0)
        self.attn_out = _ortho_init(nn.Linear(d_model, d_model), gain=1.0)
        self.attn_ln = nn.LayerNorm(d_model, eps=1e-5)

        trunk_in = ego_dim + 3 * d_model
        self.fc1 = _ortho_init(nn.Linear(trunk_in, fc1_dim))
        self.ln1 = nn.LayerNorm(fc1_dim, eps=1e-5)

        self.gru = nn.GRUCell(fc1_dim, hidden_dim)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.xavier_uniform_(self.gru.weight_ih)
        nn.init.constant_(self.gru.bias_ih, 0.0)
        nn.init.constant_(self.gru.bias_hh, 0.0)

        self.head_kind = _ortho_init(nn.Linear(hidden_dim, num_kinds), gain=0.01)
        self.head_dir = _ortho_init(nn.Linear(hidden_dim, num_dirs), gain=0.01)
        self.head_sprint = _ortho_init(nn.Linear(hidden_dim, NUM_SPRINT), gain=0.01)
        self.head_power = _ortho_init(nn.Linear(hidden_dim, NUM_POWER), gain=0.01)

    def init_hidden(self, batch_size: int, device: str | torch.device = "cpu") -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, dtype=torch.float32, device=device)

    def _encode_spatial(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Tokenize + masked self-attention + readout + fc1+ln1+tanh -> [N, fc1_dim]."""
        n, m, _ = entities.shape
        ent_mask_bool = entity_mask.bool()
        ent_mask_f = ent_mask_bool.to(entities.dtype)

        t_ego = F.relu(self.ego_proj(ego)).unsqueeze(1)  # [N, 1, d_model]
        t_ent = F.relu(self.ent_proj(entities)) * ent_mask_f.unsqueeze(-1)  # [N, M, d_model]
        tokens = torch.cat([t_ego, t_ent], dim=1)  # [N, 1+M, d_model]

        ego_valid = torch.ones((n, 1), dtype=torch.bool, device=tokens.device)
        full_mask = torch.cat([ego_valid, ent_mask_bool], dim=1)  # [N, 1+M]

        seq_len = 1 + m
        qkv = self.attn_qkv(tokens)  # [N, 1+M, 3*d_model]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(n, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [N, H, S, d_k]
        k = k.view(n, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(n, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale  # [N, H, S, S]
        key_mask = full_mask.unsqueeze(1).unsqueeze(2)  # [N, 1, 1, S]
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v)  # [N, H, S, d_k]
        ctx = ctx.transpose(1, 2).contiguous().view(n, seq_len, self.d_model)

        t_out = self.attn_ln(tokens + self.attn_out(ctx))  # [N, 1+M, d_model]
        t_out = t_out * full_mask.to(t_out.dtype).unsqueeze(-1)

        ego_attn = t_out[:, 0, :]
        ent_out = t_out[:, 1:, :]
        mate_mask = ent_mask_f[:, :MATE_SLOTS]
        opp_mask = ent_mask_f[:, MATE_SLOTS:]
        mate_pool = (ent_out[:, :MATE_SLOTS] * mate_mask.unsqueeze(-1)).sum(dim=1) / (
            mate_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        )
        opp_pool = (ent_out[:, MATE_SLOTS:] * opp_mask.unsqueeze(-1)).sum(dim=1) / (
            opp_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        )

        trunk_in = torch.cat([ego, ego_attn, mate_pool, opp_pool], dim=-1)
        return torch.tanh(self.ln1(self.fc1(trunk_in)))

    def _heads(
        self, h: torch.Tensor, action_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_kind = self.head_kind(h)
        am = action_mask.bool().clone()
        empty_rows = ~am.any(dim=-1)
        if empty_rows.any():
            am[empty_rows, 0] = True
        logits_kind = logits_kind.masked_fill(~am, -1e9)
        return logits_kind, self.head_dir(h), self.head_sprint(h), self.head_power(h)

    def forward(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self._encode_spatial(ego, entities, entity_mask)
        if h is None:
            h = self.init_hidden(ego.shape[0], ego.device)
        h_next = self.gru(x1, h)
        lk, ld, ls, lp = self._heads(h_next, action_mask)
        return lk, ld, ls, lp, h_next

    def forward_sequence(
        self,
        ego_seq: torch.Tensor,
        ent_seq: torch.Tensor,
        em_seq: torch.Tensor,
        am_seq: torch.Tensor,
        h0: torch.Tensor,
        done_before_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unroll over `[B, L, ...]` with mid-sequence hidden resets (`done_before_seq`)."""
        b, l = ego_seq.shape[:2]
        bl = b * l
        x1_flat = self._encode_spatial(
            ego_seq.reshape(bl, self.ego_dim),
            ent_seq.reshape(bl, MAX_ENTITIES, self.entity_dim),
            em_seq.reshape(bl, MAX_ENTITIES),
        )
        x1_seq = x1_flat.view(b, l, self.fc1_dim)

        h = h0
        h_steps: list[torch.Tensor] = []
        keep_mask = 1.0 - done_before_seq.to(h.dtype)
        for t in range(l):
            h = h * keep_mask[:, t : t + 1]
            h = self.gru(x1_seq[:, t, :], h)
            h_steps.append(h)
        h_seq = torch.stack(h_steps, dim=1)  # [B, L, hidden_dim]
        lk, ld, ls, lp = self._heads(
            h_seq.reshape(bl, self.hidden_dim),
            am_seq.reshape(bl, self.num_kinds),
        )
        return (
            lk.view(b, l, self.num_kinds),
            ld.view(b, l, self.num_dirs),
            ls.view(b, l, NUM_SPRINT),
            lp.view(b, l, NUM_POWER),
            h,
        )

    @torch.no_grad()
    def sample_and_logprob(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        h: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lk, ld, ls, lp, h_next = self.forward(ego, entities, entity_mask, action_mask, h=h)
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
        return actions_u8, log_prob, h_next

    def _eval_from_logits(
        self,
        lk: torch.Tensor,
        ld: torch.Tensor,
        ls: torch.Tensor,
        lp: torch.Tensor,
        actions_u8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dk = Categorical(logits=lk)
        dd = Categorical(logits=ld)
        ds = Categorical(logits=ls)
        dp = Categorical(logits=lp)

        kind = actions_u8[..., 0].long().clamp(0, self.num_kinds - 1)
        move_dir = actions_u8[..., 1].long().clamp(0, self.num_dirs - 1)
        sprint = (actions_u8[..., 2].long() & FLAG_SPRINT).clamp(0, NUM_SPRINT - 1)
        power = (actions_u8[..., 3].long() & 0x03).clamp(0, NUM_POWER - 1)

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

    def evaluate_actions(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        actions_u8: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lk, ld, ls, lp, _ = self.forward(ego, entities, entity_mask, action_mask, h=h)
        return self._eval_from_logits(lk, ld, ls, lp, actions_u8)

    def evaluate_actions_sequence(
        self,
        ego_seq: torch.Tensor,
        ent_seq: torch.Tensor,
        em_seq: torch.Tensor,
        am_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        h0: torch.Tensor,
        done_before_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lk, ld, ls, lp, _ = self.forward_sequence(
            ego_seq, ent_seq, em_seq, am_seq, h0, done_before_seq
        )
        return self._eval_from_logits(lk, ld, ls, lp, actions_seq)

    def evaluate_actions_sequence_with_probs(
        self,
        ego_seq: torch.Tensor,
        ent_seq: torch.Tensor,
        em_seq: torch.Tensor,
        am_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        h0: torch.Tensor,
        done_before_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same as `evaluate_actions_sequence` plus masked `probs_kind [B, L, num_kinds]` for COMA."""
        lk, ld, ls, lp, _ = self.forward_sequence(
            ego_seq, ent_seq, em_seq, am_seq, h0, done_before_seq
        )
        log_prob, entropy = self._eval_from_logits(lk, ld, ls, lp, actions_seq)
        probs_kind = F.softmax(lk, dim=-1)
        return log_prob, entropy, probs_kind

    @torch.no_grad()
    def sample_and_logprob_with_probs(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        action_mask: torch.Tensor,
        h: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same as `sample_and_logprob` plus masked `probs_kind [B, num_kinds]`."""
        lk, ld, ls, lp, h_next = self.forward(ego, entities, entity_mask, action_mask, h=h)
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
        return actions_u8, log_prob, h_next, F.softmax(lk, dim=-1)


class RecurrentCentralizedCritic(nn.Module):
    """CTDE recurrent centralized value network (offline training only)."""

    def __init__(
        self,
        global_state_dim: int = GLOBAL_STATE_DIM,
        ego_dim: int = EGO_OBS_DIM,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.global_state_dim = global_state_dim
        self.ego_dim = ego_dim
        self.hidden_dim = hidden_dim
        self.fc1 = _ortho_init(nn.Linear(global_state_dim + ego_dim, hidden_dim))
        self.ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.xavier_uniform_(self.gru.weight_ih)
        nn.init.constant_(self.gru.bias_ih, 0.0)
        nn.init.constant_(self.gru.bias_hh, 0.0)
        self.v_head = _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def init_hidden(self, batch_size: int, device: str | torch.device = "cpu") -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, dtype=torch.float32, device=device)

    def forward(
        self,
        global_state: torch.Tensor,
        ego: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tanh(self.ln1(self.fc1(torch.cat([global_state, ego], dim=-1))))
        if h is None:
            h = self.init_hidden(ego.shape[0], ego.device)
        h_next = self.gru(x, h)
        return self.v_head(h_next).squeeze(-1), h_next

    def forward_sequence(
        self,
        gs_seq: torch.Tensor,
        ego_seq: torch.Tensor,
        h0: torch.Tensor,
        done_before_seq: torch.Tensor,
    ) -> torch.Tensor:
        b, l = ego_seq.shape[:2]
        bl = b * l
        inp = torch.cat(
            [
                gs_seq.reshape(bl, self.global_state_dim),
                ego_seq.reshape(bl, self.ego_dim),
            ],
            dim=-1,
        )
        x_seq = torch.tanh(self.ln1(self.fc1(inp))).view(b, l, self.hidden_dim)
        h = h0
        h_steps: list[torch.Tensor] = []
        keep_mask = 1.0 - done_before_seq.to(h.dtype)
        for t in range(l):
            h = h * keep_mask[:, t : t + 1]
            h = self.gru(x_seq[:, t, :], h)
            h_steps.append(h)
        h_seq = torch.stack(h_steps, dim=1)
        return self.v_head(h_seq.reshape(bl, self.hidden_dim)).view(b, l)


class ComaRecurrentCentralizedCritic(nn.Module):
    """M3.4 COMA counterfactual multi-agent recurrent critic (CTDE offline training only).

    Takes `(global_state, ego, team_kind_hist)` (where `team_kind_hist` is the normalized
    histogram of OTHER active teammates' action kinds) and outputs `Q(s, u_others, k)` for all
    `NUM_ACTION_KINDS` discrete action kinds so the exact counterfactual baseline
    `b = sum_k pi(k) * Q(s, u_others, k)` satisfies `E_{k ~ pi}[Q(k) - b] == 0`.
    """

    is_coma: bool = True

    def __init__(
        self,
        global_state_dim: int = GLOBAL_STATE_DIM,
        ego_dim: int = EGO_OBS_DIM,
        num_kinds: int = NUM_ACTION_KINDS,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.global_state_dim = global_state_dim
        self.ego_dim = ego_dim
        self.num_kinds = num_kinds
        self.hidden_dim = hidden_dim
        self.fc1 = _ortho_init(nn.Linear(global_state_dim + ego_dim + num_kinds, hidden_dim))
        self.ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.xavier_uniform_(self.gru.weight_ih)
        nn.init.constant_(self.gru.bias_ih, 0.0)
        nn.init.constant_(self.gru.bias_hh, 0.0)
        self.q_head = _ortho_init(nn.Linear(hidden_dim, num_kinds), gain=1.0)

    def init_hidden(self, batch_size: int, device: str | torch.device = "cpu") -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, dtype=torch.float32, device=device)

    def forward_q(
        self,
        global_state: torch.Tensor,
        ego: torch.Tensor,
        team_kind_hist: torch.Tensor | None = None,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if team_kind_hist is None:
            team_kind_hist = torch.zeros(
                (ego.shape[0], self.num_kinds), dtype=ego.dtype, device=ego.device
            )
        x = torch.tanh(self.ln1(self.fc1(torch.cat([global_state, ego, team_kind_hist], dim=-1))))
        if h is None:
            h = self.init_hidden(ego.shape[0], ego.device)
        h_next = self.gru(x, h)
        return self.q_head(h_next), h_next

    def forward(
        self,
        global_state: torch.Tensor,
        ego: torch.Tensor,
        h: torch.Tensor | None = None,
        probs_kind: torch.Tensor | None = None,
        team_kind_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_all, h_next = self.forward_q(global_state, ego, team_kind_hist=team_kind_hist, h=h)
        if probs_kind is not None:
            v = (probs_kind * q_all).sum(dim=-1)
        else:
            v = q_all.mean(dim=-1)
        return v, h_next

    def forward_sequence_q(
        self,
        gs_seq: torch.Tensor,
        ego_seq: torch.Tensor,
        hist_seq: torch.Tensor,
        h0: torch.Tensor,
        done_before_seq: torch.Tensor,
    ) -> torch.Tensor:
        b, l = ego_seq.shape[:2]
        bl = b * l
        inp = torch.cat(
            [
                gs_seq.reshape(bl, self.global_state_dim),
                ego_seq.reshape(bl, self.ego_dim),
                hist_seq.reshape(bl, self.num_kinds),
            ],
            dim=-1,
        )
        x_seq = torch.tanh(self.ln1(self.fc1(inp))).view(b, l, self.hidden_dim)
        h = h0
        h_steps: list[torch.Tensor] = []
        keep_mask = 1.0 - done_before_seq.to(h.dtype)
        for t in range(l):
            h = h * keep_mask[:, t : t + 1]
            h = self.gru(x_seq[:, t, :], h)
            h_steps.append(h)
        h_seq = torch.stack(h_steps, dim=1)
        return self.q_head(h_seq.reshape(bl, self.hidden_dim)).view(b, l, self.num_kinds)


class AttentionGruActorCritic(nn.Module):
    is_recurrent: bool = True

    def __init__(
        self,
        ego_dim: int = EGO_OBS_DIM,
        entity_dim: int = ENTITY_DIM,
        global_state_dim: int = GLOBAL_STATE_DIM,
        d_model: int = 32,
        num_heads: int = 4,
        fc1_dim: int = 64,
        actor_hidden: int = 128,
        critic_hidden: int = 256,
        use_coma: bool = False,
    ) -> None:
        super().__init__()
        self.arch = "attn_gru"
        self.use_coma = bool(use_coma)
        self.arch_kwargs: dict[str, Any] = {
            "ego_dim": ego_dim,
            "entity_dim": entity_dim,
            "global_state_dim": global_state_dim,
            "d_model": d_model,
            "num_heads": num_heads,
            "fc1_dim": fc1_dim,
            "actor_hidden": actor_hidden,
            "critic_hidden": critic_hidden,
            "use_coma": self.use_coma,
        }
        self.actor_hidden_dim = actor_hidden
        self.critic_hidden_dim = critic_hidden
        self.actor = AttentionGruActor(
            ego_dim=ego_dim,
            entity_dim=entity_dim,
            d_model=d_model,
            num_heads=num_heads,
            fc1_dim=fc1_dim,
            hidden_dim=actor_hidden,
        )
        if self.use_coma:
            self.critic: nn.Module = ComaRecurrentCentralizedCritic(
                global_state_dim=global_state_dim,
                ego_dim=ego_dim,
                num_kinds=NUM_ACTION_KINDS,
                hidden_dim=critic_hidden,
            )
        else:
            self.critic = RecurrentCentralizedCritic(
                global_state_dim=global_state_dim,
                ego_dim=ego_dim,
                hidden_dim=critic_hidden,
            )

    def save_checkpoint(self, path: str | Path, meta: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        full_meta = dict(meta or {})
        full_meta["arch"] = self.arch
        full_meta["arch_kwargs"] = dict(self.arch_kwargs)
        payload = {
            "actor_state": self.actor.state_dict(),
            "critic_state": self.critic.state_dict(),
            "meta": full_meta,
        }
        torch.save(payload, p)

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> tuple["AttentionGruActorCritic", dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        meta = payload.get("meta", {})
        kwargs = dict(meta.get("arch_kwargs", {}))
        model = cls(**kwargs).to(device)
        model.actor.load_state_dict(payload["actor_state"])
        model.critic.load_state_dict(payload["critic_state"])
        return model, meta
