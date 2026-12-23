"""Shared-parameter MAPPO (CTDE) rollout buffer and trainer for football_gym."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import football_gym as fg
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from models import (
    EGO_OBS_DIM,
    ENTITY_DIM,
    GLOBAL_STATE_DIM,
    MAX_ENTITIES,
    NUM_ACTION_KINDS,
    build_actor_critic,
    load_actor_critic_checkpoint,
)

# Precomputed team index (0 for slots 0..10, 1 for slots 11..21)
SLOT_TO_TEAM = np.array([0] * 11 + [1] * 11, dtype=np.int64)


@dataclass
class MAPPOConfig:
    scenario: str = "1v0"
    num_envs: int = 128
    decision_interval: int = 6
    max_steps: int = 120
    match_mins: float = 4.0
    horizon: int = 64
    total_updates: int = 200
    ppo_epochs: int = 4
    minibatch_size: int = 1024
    lr: float = 3e-4
    lr_end: float = 3e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    shaping_start: float = 1.0
    shaping_end: float = 0.0
    shaping_decay_updates: int = 150
    team_spirit: float = 0.5
    external_home: bool = True
    external_away: bool = False
    seed: int = 20261222
    eval_interval: int = 25
    eval_envs: int = 16
    eval_vs_scripted: bool = False
    graduate_metric: float | None = None
    graduate_streak: int = 2
    save_interval: int = 50
    out_dir: str = "training/out/run"
    device: str = "cuda"
    # M3.1 architecture & recurrent rollout settings
    arch: str = "deepsets"
    chunk_len: int = 16
    d_model: int = 32
    num_heads: int = 4
    fc1_dim: int = 64
    actor_hidden: int = 128
    critic_hidden: int = 256
    # M3.2 cross-position & formation randomization (defaults off for backward compat)
    randomize_positions: bool = False
    attr_jitter: float = 0.0
    mid_swap_prob: float = 0.0
    randomize_teams: bool = False
    # M3.4 credit assignment: team-spirit annealing + COMA counterfactual critic
    team_spirit_start: float | None = None
    team_spirit_end: float | None = None
    team_spirit_anneal_updates: int = 0
    use_coma: bool = False
    coma_coef: float = 0.35
    # M4.1 Synthetic Commander & Voronoi weight tuning
    synthetic_commander: bool = False
    cmd_inject_prob: float = 0.18
    cmd_reward_weight: float = 0.35
    randomize_sliders: bool = False
    voronoi_weight: float = 1.2
    cmd_max_concurrent: int = 2


def compute_teammate_kind_hist(actions: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Normalized action-kind histogram of OTHER active teammates on the same team.

    Supports both `[N, 22, 4]` and `[H, N, 22, 4]` layouts (zero self-leakage).
    """
    kinds = actions[..., 0].astype(np.int64).clip(0, NUM_ACTION_KINDS - 1)
    mask = (active_mask != 0).astype(np.float32)
    one_hot = np.zeros(actions.shape[:-1] + (NUM_ACTION_KINDS,), dtype=np.float32)
    np.put_along_axis(one_hot, kinds[..., None], mask[..., None], axis=-1)

    out = np.zeros_like(one_hot)
    home_sum = one_hot[..., :11, :].sum(axis=-2, keepdims=True)
    home_cnt = mask[..., :11].sum(axis=-1, keepdims=True)[..., None]
    out[..., :11, :] = (home_sum - one_hot[..., :11, :]) / np.maximum(
        home_cnt - mask[..., :11, None], 1.0
    )

    away_sum = one_hot[..., 11:, :].sum(axis=-2, keepdims=True)
    away_cnt = mask[..., 11:].sum(axis=-1, keepdims=True)[..., None]
    out[..., 11:, :] = (away_sum - one_hot[..., 11:, :]) / np.maximum(
        away_cnt - mask[..., 11:, None], 1.0
    )
    return out


class RolloutBuffer:
    """Host-RAM rollout buffer keeping GPU VRAM minimal even for 256x11v11."""

    def __init__(
        self,
        horizon: int,
        num_envs: int,
        actor_h_dim: int = 0,
        critic_h_dim: int = 0,
    ) -> None:
        self.horizon = horizon
        self.num_envs = num_envs
        self.actor_h_dim = actor_h_dim
        self.critic_h_dim = critic_h_dim
        self.obs = np.zeros((horizon, num_envs, 22, EGO_OBS_DIM), dtype=np.float32)
        self.entities = np.zeros(
            (horizon, num_envs, 22, MAX_ENTITIES, ENTITY_DIM), dtype=np.float32
        )
        self.entity_mask = np.zeros((horizon, num_envs, 22, MAX_ENTITIES), dtype=np.uint8)
        self.action_mask = np.zeros((horizon, num_envs, 22, NUM_ACTION_KINDS), dtype=np.uint8)
        self.global_state = np.zeros((horizon, num_envs, 2, GLOBAL_STATE_DIM), dtype=np.float32)
        self.active_mask = np.zeros((horizon, num_envs, 22), dtype=np.uint8)
        self.actions = np.zeros((horizon, num_envs, 22, 4), dtype=np.uint8)
        self.log_probs = np.zeros((horizon, num_envs, 22), dtype=np.float32)
        self.values = np.zeros((horizon, num_envs, 22), dtype=np.float32)
        self.rewards = np.zeros((horizon, num_envs, 22), dtype=np.float32)
        self.dones = np.zeros((horizon, num_envs), dtype=np.float32)
        self.advantages = np.zeros((horizon, num_envs, 22), dtype=np.float32)
        self.returns = np.zeros((horizon, num_envs, 22), dtype=np.float32)
        self.actor_h = (
            np.zeros((horizon, num_envs, 22, actor_h_dim), dtype=np.float32)
            if actor_h_dim > 0
            else None
        )
        self.critic_h = (
            np.zeros((horizon, num_envs, 22, critic_h_dim), dtype=np.float32)
            if critic_h_dim > 0
            else None
        )

    def insert(
        self,
        t: int,
        obs_dict: dict[str, np.ndarray],
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        actor_h: np.ndarray | None = None,
        critic_h: np.ndarray | None = None,
    ) -> None:
        self.obs[t] = obs_dict["obs"]
        self.entities[t] = obs_dict["entities"]
        self.entity_mask[t] = obs_dict["entity_mask"]
        self.action_mask[t] = obs_dict["action_mask"]
        self.global_state[t] = obs_dict["global_state"]
        self.active_mask[t] = obs_dict["active_mask"]
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones.astype(np.float32)
        if self.actor_h is not None and actor_h is not None:
            self.actor_h[t] = actor_h
        if self.critic_h is not None and critic_h is not None:
            self.critic_h[t] = critic_h

    def compute_gae(self, last_values: np.ndarray, gamma: float, gae_lambda: float) -> None:
        last_gae = np.zeros((self.num_envs, 22), dtype=np.float32)
        for t in reversed(range(self.horizon)):
            if t == self.horizon - 1:
                next_values = last_values
            else:
                next_values = self.values[t + 1]
            non_terminal = (1.0 - self.dones[t])[:, None]
            delta = (
                self.rewards[t] + gamma * next_values * non_terminal - self.values[t]
            )
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def iter_active_minibatches(
        self, batch_size: int, device: torch.device, rng: np.random.Generator
    ) -> Iterator[tuple[torch.Tensor, ...]]:
        ts, ns, ps = np.nonzero(self.active_mask)
        count = len(ts)
        if count == 0:
            return
        team_ids = SLOT_TO_TEAM[ps]

        adv_all = self.advantages[ts, ns, ps].copy()
        adv_std = float(adv_all.std())
        if adv_std > 1e-8:
            adv_all = (adv_all - float(adv_all.mean())) / (adv_std + 1e-8)

        perm = rng.permutation(count)
        for start in range(0, count, batch_size):
            idx = perm[start : start + batch_size]
            bt = ts[idx]
            bn = ns[idx]
            bp = ps[idx]
            btm = team_ids[idx]

            yield (
                torch.from_numpy(self.obs[bt, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(self.entities[bt, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(self.entity_mask[bt, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(self.action_mask[bt, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(self.global_state[bt, bn, btm]).to(device, non_blocking=True),
                torch.from_numpy(self.actions[bt, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(self.log_probs[bt, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(self.values[bt, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(self.returns[bt, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(adv_all[idx]).to(device, non_blocking=True),
            )

    def iter_recurrent_minibatches(
        self,
        batch_seqs: int,
        chunk_len: int,
        device: torch.device,
        rng: np.random.Generator,
        include_hist: bool = False,
        hist_active_mask: np.ndarray | None = None,
    ) -> Iterator[tuple[torch.Tensor, ...]]:
        if self.actor_h is None or self.critic_h is None:
            raise RuntimeError("RolloutBuffer was initialized without recurrent hidden buffers")
        if self.horizon % chunk_len != 0:
            raise ValueError(
                f"horizon ({self.horizon}) must be divisible by chunk_len ({chunk_len})"
            )
        active_bool = self.active_mask != 0
        if not active_bool.any():
            return

        kind_hist = (
            compute_teammate_kind_hist(
                self.actions,
                self.active_mask if hist_active_mask is None else hist_active_mask,
            )
            if include_hist
            else None
        )

        # Normalize advantages globally across all active entries before chunking
        adv_norm = self.advantages.copy()
        adv_vals = adv_norm[active_bool]
        adv_std = float(adv_vals.std())
        if adv_std > 1e-8:
            adv_norm[active_bool] = (adv_vals - float(adv_vals.mean())) / (adv_std + 1e-8)

        num_chunks = self.horizon // chunk_len
        seq_cs: list[int] = []
        seq_ns: list[int] = []
        seq_ps: list[int] = []
        for c in range(num_chunks):
            t0 = c * chunk_len
            any_act = self.active_mask[t0 : t0 + chunk_len].any(axis=0)  # [N, 22]
            ns, ps = np.nonzero(any_act)
            if len(ns) == 0:
                continue
            seq_cs.extend([c] * len(ns))
            seq_ns.extend(ns.tolist())
            seq_ps.extend(ps.tolist())

        if not seq_cs:
            return
        cs_arr = np.asarray(seq_cs, dtype=np.int64)
        ns_arr = np.asarray(seq_ns, dtype=np.int64)
        ps_arr = np.asarray(seq_ps, dtype=np.int64)
        perm = rng.permutation(len(cs_arr))
        t_offsets = np.arange(chunk_len, dtype=np.int64)[None, :]  # [1, L]

        for start in range(0, len(perm), batch_seqs):
            idx = perm[start : start + batch_seqs]
            bc = cs_arr[idx]
            bn = ns_arr[idx]
            bp = ps_arr[idx]
            t0 = bc * chunk_len
            bt = t0[:, None] + t_offsets  # [B, L]
            bn_exp = bn[:, None]
            bp_exp = bp[:, None]
            btm_exp = SLOT_TO_TEAM[bp][:, None]

            done_before = np.zeros((len(idx), chunk_len), dtype=np.float32)
            if chunk_len > 1:
                done_before[:, 1:] = self.dones[bt[:, :-1], bn_exp]

            base_tuple = (
                torch.from_numpy(self.obs[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.entities[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.entity_mask[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.action_mask[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.global_state[bt, bn_exp, btm_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.actions[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.log_probs[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.values[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.returns[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(adv_norm[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                torch.from_numpy(self.active_mask[bt, bn_exp, bp_exp].astype(np.float32)).to(
                    device, non_blocking=True
                ),
                torch.from_numpy(self.actor_h[t0, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(self.critic_h[t0, bn, bp]).to(device, non_blocking=True),
                torch.from_numpy(done_before).to(device, non_blocking=True),
            )
            if kind_hist is not None:
                yield base_tuple + (
                    torch.from_numpy(kind_hist[bt, bn_exp, bp_exp]).to(device, non_blocking=True),
                )
            else:
                yield base_tuple


def _idle_actions(num_envs: int) -> np.ndarray:
    acts = np.zeros((num_envs, 22, 4), dtype=np.uint8)
    acts[:, :, 1] = 16  # MOVE_DIR_STAY
    acts[:, :, 3] = 1
    return acts


class MAPPOTrainer:
    def __init__(self, cfg: MAPPOConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(
            cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed)

        self.out_dir = Path(cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.out_dir / "tb"))

        self.env = fg.VecMatchEnv(
            num_envs=cfg.num_envs,
            seed=cfg.seed,
            decision_interval=cfg.decision_interval,
            max_steps=cfg.max_steps,
            match_mins=cfg.match_mins,
            external_home=cfg.external_home,
            external_away=cfg.external_away,
            scenario=cfg.scenario,
            shaping_scale=cfg.shaping_start,
            team_spirit=cfg.team_spirit,
            gamma=cfg.gamma,
            randomize_positions=cfg.randomize_positions,
            attr_jitter=cfg.attr_jitter,
            mid_swap_prob=cfg.mid_swap_prob,
            randomize_teams=cfg.randomize_teams,
            synthetic_commander=cfg.synthetic_commander,
            cmd_inject_prob=cfg.cmd_inject_prob,
            cmd_reward_weight=cfg.cmd_reward_weight,
            randomize_sliders=cfg.randomize_sliders,
            voronoi_weight=cfg.voronoi_weight,
            cmd_max_concurrent=cfg.cmd_max_concurrent,
        )
        self.model = build_actor_critic(
            arch=cfg.arch,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            fc1_dim=cfg.fc1_dim,
            actor_hidden=cfg.actor_hidden,
            critic_hidden=cfg.critic_hidden,
            use_coma=cfg.use_coma,
        ).to(self.device)
        self.is_recurrent = bool(getattr(self.model, "is_recurrent", False))
        self.use_coma = bool(cfg.use_coma and self.is_recurrent)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)
        if self.is_recurrent:
            ah = int(self.model.actor_hidden_dim)
            ch = int(self.model.critic_hidden_dim)
            self.buffer = RolloutBuffer(cfg.horizon, cfg.num_envs, actor_h_dim=ah, critic_h_dim=ch)
            self.actor_h: np.ndarray | None = np.zeros((cfg.num_envs, 22, ah), dtype=np.float32)
            self.critic_h: np.ndarray | None = np.zeros((cfg.num_envs, 22, ch), dtype=np.float32)
        else:
            self.buffer = RolloutBuffer(cfg.horizon, cfg.num_envs)
            self.actor_h = None
            self.critic_h = None
        self.obs = self.env.reset()
        self.start_update = 1
        self.best_eval_metric = -1e9

    def resume(self, ckpt_path: str | Path) -> None:
        model, meta = load_actor_critic_checkpoint(ckpt_path, self.device)
        self.model.load_state_dict(model.state_dict())
        self.start_update = int(meta.get("update", 0)) + 1
        self.best_eval_metric = float(meta.get("best_eval_metric", -1e9))

    def load_actor_weights(self, ckpt_path: str | Path, load_critic: bool = False) -> None:
        model, _ = load_actor_critic_checkpoint(ckpt_path, self.device)
        self.model.actor.load_state_dict(model.actor.state_dict())
        if load_critic:
            self.model.critic.load_state_dict(model.critic.state_dict())

    def _shaping_scale(self, update: int) -> float:
        if self.cfg.shaping_decay_updates <= 0:
            return self.cfg.shaping_end
        frac = min(1.0, max(0.0, (update - 1) / self.cfg.shaping_decay_updates))
        return self.cfg.shaping_start + (self.cfg.shaping_end - self.cfg.shaping_start) * frac

    def _team_spirit_at(self, update: int) -> float:
        if self.cfg.team_spirit_start is None or self.cfg.team_spirit_end is None:
            return self.cfg.team_spirit
        if self.cfg.team_spirit_anneal_updates <= 0:
            return self.cfg.team_spirit_end
        frac = min(1.0, max(0.0, (update - 1) / self.cfg.team_spirit_anneal_updates))
        return self.cfg.team_spirit_start + (
            self.cfg.team_spirit_end - self.cfg.team_spirit_start
        ) * frac

    def _lr_at(self, update: int) -> float:
        if self.cfg.total_updates <= 1:
            return self.cfg.lr
        frac = min(1.0, max(0.0, (update - 1) / (self.cfg.total_updates - 1)))
        return self.cfg.lr + (self.cfg.lr_end - self.cfg.lr) * frac

    @torch.no_grad()
    def _act_active(
        self,
        obs_dict: dict[str, np.ndarray],
        deterministic: bool = False,
        actor_h: np.ndarray | None = None,
        critic_h: np.ndarray | None = None,
        compute_value: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        n = obs_dict["obs"].shape[0]
        actions = _idle_actions(n)
        log_probs = np.zeros((n, 22), dtype=np.float32)
        values = np.zeros((n, 22), dtype=np.float32)
        next_actor_h = actor_h.copy() if actor_h is not None else None
        next_critic_h = critic_h.copy() if critic_h is not None else None

        ns, ps = np.nonzero(obs_dict["active_mask"])
        if len(ns) == 0:
            return actions, log_probs, values, next_actor_h, next_critic_h

        team_ids = SLOT_TO_TEAM[ps]
        ego_t = torch.from_numpy(obs_dict["obs"][ns, ps]).to(self.device)
        ent_t = torch.from_numpy(obs_dict["entities"][ns, ps]).to(self.device)
        em_t = torch.from_numpy(obs_dict["entity_mask"][ns, ps]).to(self.device)
        am_t = torch.from_numpy(obs_dict["action_mask"][ns, ps]).to(self.device)

        if self.is_recurrent:
            ah_in = torch.from_numpy(actor_h[ns, ps]).to(self.device) if actor_h is not None else None
            if self.use_coma and compute_value:
                act_t, lp_t, ah_out, pk_t = self.model.actor.sample_and_logprob_with_probs(
                    ego_t, ent_t, em_t, am_t, h=ah_in, deterministic=deterministic
                )
            else:
                pk_t = None
                act_t, lp_t, ah_out = self.model.actor.sample_and_logprob(
                    ego_t, ent_t, em_t, am_t, h=ah_in, deterministic=deterministic
                )
            if next_actor_h is not None:
                next_actor_h[ns, ps] = ah_out.cpu().numpy()
            if compute_value:
                gs_t = torch.from_numpy(obs_dict["global_state"][ns, team_ids]).to(self.device)
                ch_in = (
                    torch.from_numpy(critic_h[ns, ps]).to(self.device)
                    if critic_h is not None
                    else None
                )
                if self.use_coma:
                    val_t, ch_out = self.model.critic(gs_t, ego_t, h=ch_in, probs_kind=pk_t)
                else:
                    val_t, ch_out = self.model.critic(gs_t, ego_t, h=ch_in)
                values[ns, ps] = val_t.cpu().numpy()
                if next_critic_h is not None:
                    next_critic_h[ns, ps] = ch_out.cpu().numpy()
        else:
            act_t, lp_t = self.model.actor.sample_and_logprob(
                ego_t, ent_t, em_t, am_t, deterministic=deterministic
            )
            if compute_value:
                gs_t = torch.from_numpy(obs_dict["global_state"][ns, team_ids]).to(self.device)
                val_t = self.model.critic(gs_t, ego_t)
                values[ns, ps] = val_t.cpu().numpy()

        actions[ns, ps] = act_t.cpu().numpy()
        log_probs[ns, ps] = lp_t.cpu().numpy()
        return actions, log_probs, values, next_actor_h, next_critic_h

    @torch.no_grad()
    def _value_active(
        self, obs_dict: dict[str, np.ndarray], critic_h: np.ndarray | None = None
    ) -> np.ndarray:
        n = obs_dict["obs"].shape[0]
        values = np.zeros((n, 22), dtype=np.float32)
        ns, ps = np.nonzero(obs_dict["active_mask"])
        if len(ns) == 0:
            return values
        team_ids = SLOT_TO_TEAM[ps]
        ego_t = torch.from_numpy(obs_dict["obs"][ns, ps]).to(self.device)
        gs_t = torch.from_numpy(obs_dict["global_state"][ns, team_ids]).to(self.device)
        if self.is_recurrent:
            ch_in = (
                torch.from_numpy(critic_h[ns, ps]).to(self.device)
                if critic_h is not None
                else None
            )
            val_t, _ = self.model.critic(gs_t, ego_t, h=ch_in)
            values[ns, ps] = val_t.cpu().numpy()
        else:
            values[ns, ps] = self.model.critic(gs_t, ego_t).cpu().numpy()
        return values

    @staticmethod
    def _mean_home_spacing(obs_dict: dict[str, np.ndarray]) -> float:
        gs = obs_dict["global_state"][:, 0, :]  # [N, 148]
        n = gs.shape[0]
        total = 0.0
        pairs = 0
        for e in range(n):
            coords: list[tuple[float, float]] = []
            for slot in range(1, 11):
                base = 16 + slot * 6
                if gs[e, base] > 0.5:
                    coords.append((float(gs[e, base + 1]) * 52.5, float(gs[e, base + 2]) * 34.0))
            m = len(coords)
            for i in range(m):
                for j in range(i + 1, m):
                    dx = coords[i][0] - coords[j][0]
                    dz = coords[i][1] - coords[j][1]
                    total += (dx * dx + dz * dz) ** 0.5
                    pairs += 1
        return total / pairs if pairs > 0 else 0.0

    def _run_eval_pass(
        self, update: int, external_away: bool, kbrep_name: str
    ) -> tuple[float, float, float]:
        eval_env = fg.VecMatchEnv(
            num_envs=self.cfg.eval_envs,
            seed=self.cfg.seed + 9999 + update,
            decision_interval=self.cfg.decision_interval,
            max_steps=self.cfg.max_steps,
            match_mins=self.cfg.match_mins,
            external_home=self.cfg.external_home,
            external_away=external_away,
            scenario=self.cfg.scenario,
            shaping_scale=0.0,
            team_spirit=1.0,
            gamma=self.cfg.gamma,
        )
        obs = eval_env.reset()
        eval_env.start_recording(0, update)
        finished = np.zeros(self.cfg.eval_envs, dtype=bool)
        home_goals = 0
        away_goals = 0
        spacing_sum = 0.0
        spacing_cnt = 0
        kbrep_path = self.out_dir / kbrep_name
        saved_rec = False
        eval_actor_h = (
            np.zeros((self.cfg.eval_envs, 22, int(self.model.actor_hidden_dim)), dtype=np.float32)
            if self.is_recurrent
            else None
        )
        for step_i in range(self.cfg.max_steps):
            if step_i % 5 == 0:
                sp = self._mean_home_spacing(obs)
                if sp > 0.0:
                    spacing_sum += sp
                    spacing_cnt += 1
            acts, _, _, eval_actor_h, _ = self._act_active(
                obs, deterministic=True, actor_h=eval_actor_h, compute_value=False
            )
            out = eval_env.step(acts)
            if eval_actor_h is not None:
                d_mask = out["dones"] == 1
                if d_mask.any():
                    eval_actor_h[d_mask] = 0.0
            obs = out
            newly_done = (out["dones"] == 1) & (~finished)
            if newly_done[0] and not saved_rec:
                eval_env.save_recording(0, str(kbrep_path))
                saved_rec = True
            if newly_done.any():
                scores = out["scores"][newly_done]
                home_goals += int(scores[:, 0].sum())
                away_goals += int(scores[:, 1].sum())
                finished |= newly_done
            if finished.all():
                break
        if (~finished).any():
            for i in np.nonzero(~finished)[0]:
                hg, ag = eval_env.env_score(int(i))
                home_goals += hg
                away_goals += ag

        if not saved_rec:
            eval_env.save_recording(0, str(kbrep_path))
        n = float(self.cfg.eval_envs)
        mean_sp = spacing_sum / max(spacing_cnt, 1)
        return home_goals / n, away_goals / n, mean_sp

    def evaluate(self, update: int) -> dict[str, float]:
        hg, ag, sp = self._run_eval_pass(
            update, self.cfg.external_away, f"eval_update_{update:05d}.kbrep"
        )
        res: dict[str, float] = {
            "eval_home_goals_per_ep": hg,
            "eval_away_goals_per_ep": ag,
            "eval_spacing_m": sp,
        }
        if self.cfg.eval_vs_scripted and self.cfg.external_away:
            shg, sag, ssp = self._run_eval_pass(
                update, False, f"eval_vs_scripted_u{update:05d}.kbrep"
            )
            res["vs_scripted_home_goals_per_ep"] = shg
            res["vs_scripted_away_goals_per_ep"] = sag
            res["vs_scripted_spacing_m"] = ssp
        return res

    def train(self) -> dict[str, object]:
        cfg = self.cfg
        actor_params = sum(p.numel() for p in self.model.actor.parameters())
        print(
            f"[MAPPO] device={self.device} arch={cfg.arch} scenario={cfg.scenario} "
            f"envs={cfg.num_envs} horizon={cfg.horizon} updates={cfg.total_updates} "
            f"ext=({int(cfg.external_home)},{int(cfg.external_away)}) actor_params={actor_params:,}"
            + (f" chunk_len={cfg.chunk_len}" if self.is_recurrent else ""),
            flush=True,
        )
        streak = 0
        graduated = False
        final_update = self.start_update - 1

        for update in range(self.start_update, cfg.total_updates + 1):
            final_update = update
            t_start = time.perf_counter()
            shaping = self._shaping_scale(update)
            tau_now = self._team_spirit_at(update)
            lr_now = self._lr_at(update)
            self.env.set_shaping_scale(shaping)
            self.env.set_team_spirit(tau_now)
            self.writer.add_scalar("train/team_spirit", tau_now, update)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

            # 1) Rollout collection
            goals_home = 0
            goals_away = 0
            done_eps = 0
            rew_sum = 0.0
            rew_cnt = 0

            self.model.eval()
            for t in range(cfg.horizon):
                pre_actor_h = self.actor_h
                pre_critic_h = self.critic_h
                acts, lps, vals, next_actor_h, next_critic_h = self._act_active(
                    self.obs,
                    deterministic=False,
                    actor_h=pre_actor_h,
                    critic_h=pre_critic_h,
                )
                out = self.env.step(acts)
                self.buffer.insert(
                    t,
                    self.obs,
                    acts,
                    lps,
                    vals,
                    out["player_rewards"],
                    out["dones"],
                    actor_h=pre_actor_h,
                    critic_h=pre_critic_h,
                )
                active = self.obs["active_mask"] == 1
                if active.any():
                    rew_sum += float(out["player_rewards"][active].sum())
                    rew_cnt += int(active.sum())
                d_idx = out["dones"] == 1
                if d_idx.any():
                    done_eps += int(d_idx.sum())
                    goals_home += int(out["scores"][d_idx, 0].sum())
                    goals_away += int(out["scores"][d_idx, 1].sum())
                    if next_actor_h is not None:
                        next_actor_h[d_idx] = 0.0
                    if next_critic_h is not None:
                        next_critic_h[d_idx] = 0.0
                self.actor_h = next_actor_h
                self.critic_h = next_critic_h
                self.obs = out

            last_vals = self._value_active(self.obs, critic_h=self.critic_h)
            self.buffer.compute_gae(last_vals, cfg.gamma, cfg.gae_lambda)

            # 2) PPO optimization
            self.model.train()
            pg_losses: list[float] = []
            vf_losses: list[float] = []
            entropies: list[float] = []
            kls: list[float] = []
            clipfracs: list[float] = []

            for _ in range(cfg.ppo_epochs):
                if self.is_recurrent:
                    batch_seqs = max(1, cfg.minibatch_size // cfg.chunk_len)
                    for mb in self.buffer.iter_recurrent_minibatches(
                        batch_seqs,
                        cfg.chunk_len,
                        self.device,
                        self.np_rng,
                        include_hist=self.use_coma,
                    ):
                        if self.use_coma:
                            (
                                ego, ent, em, am, gs, act, old_lp, old_val, ret, adv,
                                act_mask_f, h0_a, h0_c, done_before, hist_seq,
                            ) = mb
                            new_lp, entropy, probs_kind = (
                                self.model.actor.evaluate_actions_sequence_with_probs(
                                    ego, ent, em, am, act, h0_a, done_before
                                )
                            )
                        else:
                            (
                                ego, ent, em, am, gs, act, old_lp, old_val, ret, adv,
                                act_mask_f, h0_a, h0_c, done_before,
                            ) = mb
                            new_lp, entropy = self.model.actor.evaluate_actions_sequence(
                                ego, ent, em, am, act, h0_a, done_before
                            )
                            probs_kind = None
                            hist_seq = None
                        log_ratio = new_lp - old_lp
                        ratio = log_ratio.exp()
                        mask_sum = act_mask_f.sum().clamp(min=1.0)
                        with torch.no_grad():
                            approx_kl = (((ratio - 1.0) - log_ratio) * act_mask_f).sum().item() / float(mask_sum.item())
                            clipfrac = (((ratio - 1.0).abs() > cfg.clip_coef).float() * act_mask_f).sum().item() / float(mask_sum.item())

                        if self.use_coma and probs_kind is not None and hist_seq is not None:
                            q_seq = self.model.critic.forward_sequence_q(
                                gs, ego, hist_seq, h0_c, done_before
                            )
                            kind_idx = act[..., 0].long().clamp(0, NUM_ACTION_KINDS - 1)
                            new_val = q_seq.gather(-1, kind_idx.unsqueeze(-1)).squeeze(-1)
                            with torch.no_grad():
                                coma_base = (probs_kind * q_seq).sum(dim=-1)
                                coma_adv = new_val - coma_base
                                c_mean = (coma_adv * act_mask_f).sum() / mask_sum
                                c_var = (((coma_adv - c_mean) ** 2) * act_mask_f).sum() / mask_sum
                                coma_adv_norm = ((coma_adv - c_mean) / (c_var.sqrt() + 1e-6)).clamp(-5.0, 5.0)
                            adv_used = (1.0 - cfg.coma_coef) * adv + cfg.coma_coef * coma_adv_norm
                        else:
                            new_val = self.model.critic.forward_sequence(
                                gs, ego, h0_c, done_before
                            )
                            adv_used = adv

                        pg_loss1 = -adv_used * ratio
                        pg_loss2 = -adv_used * torch.clamp(
                            ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef
                        )
                        pg_loss = (torch.max(pg_loss1, pg_loss2) * act_mask_f).sum() / mask_sum

                        v_clipped = old_val + torch.clamp(
                            new_val - old_val, -cfg.clip_coef, cfg.clip_coef
                        )
                        vf_loss = (
                            0.5
                            * torch.max((new_val - ret) ** 2, (v_clipped - ret) ** 2)
                            * act_mask_f
                        ).sum() / mask_sum
                        ent_loss = (entropy * act_mask_f).sum() / mask_sum

                        loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss
                        self.optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                        self.optimizer.step()

                        pg_losses.append(float(pg_loss.item()))
                        vf_losses.append(float(vf_loss.item()))
                        entropies.append(float(ent_loss.item()))
                        kls.append(approx_kl)
                        clipfracs.append(clipfrac)
                else:
                    for mb in self.buffer.iter_active_minibatches(
                        cfg.minibatch_size, self.device, self.np_rng
                    ):
                        (ego, ent, em, am, gs, act, old_lp, old_val, ret, adv) = mb
                        new_lp, entropy = self.model.actor.evaluate_actions(
                            ego, ent, em, am, act
                        )
                        log_ratio = new_lp - old_lp
                        ratio = log_ratio.exp()
                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                            clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()

                        pg_loss1 = -adv * ratio
                        pg_loss2 = -adv * torch.clamp(
                            ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef
                        )
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        new_val = self.model.critic(gs, ego)
                        v_clipped = old_val + torch.clamp(
                            new_val - old_val, -cfg.clip_coef, cfg.clip_coef
                        )
                        vf_loss = 0.5 * torch.max(
                            (new_val - ret) ** 2, (v_clipped - ret) ** 2
                        ).mean()
                        ent_loss = entropy.mean()

                        loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss
                        self.optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                        self.optimizer.step()

                        pg_losses.append(float(pg_loss.item()))
                        vf_losses.append(float(vf_loss.item()))
                        entropies.append(float(ent_loss.item()))
                        kls.append(approx_kl)
                        clipfracs.append(clipfrac)

            elapsed = time.perf_counter() - t_start
            env_steps = cfg.horizon * cfg.num_envs
            sps = env_steps / max(elapsed, 1e-6)
            mean_rew = rew_sum / max(rew_cnt, 1)
            gh_rate = goals_home / max(done_eps, 1)
            ga_rate = goals_away / max(done_eps, 1)

            self.writer.add_scalar("train/mean_reward", mean_rew, update)
            self.writer.add_scalar("train/goal_rate_home", gh_rate, update)
            self.writer.add_scalar("train/goal_rate_away", ga_rate, update)
            self.writer.add_scalar("train/policy_loss", float(np.mean(pg_losses)), update)
            self.writer.add_scalar("train/value_loss", float(np.mean(vf_losses)), update)
            self.writer.add_scalar("train/entropy", float(np.mean(entropies)), update)
            self.writer.add_scalar("train/approx_kl", float(np.mean(kls)), update)
            self.writer.add_scalar("train/clipfrac", float(np.mean(clipfracs)), update)
            self.writer.add_scalar("train/shaping_scale", shaping, update)
            self.writer.add_scalar("train/lr", lr_now, update)
            self.writer.add_scalar("perf/env_steps_per_sec", sps, update)

            if update == 1 or update % 5 == 0 or update == cfg.total_updates:
                print(
                    f"[u={update:04d}/{cfg.total_updates}] "
                    f"r={mean_rew:+.4f} gH={gh_rate:.2f} gA={ga_rate:.2f} "
                    f"pg={np.mean(pg_losses):+.4f} vf={np.mean(vf_losses):.4f} "
                    f"ent={np.mean(entropies):.3f} kl={np.mean(kls):.4f} "
                    f"sh={shaping:.2f} {sps:,.0f} env_sps",
                    flush=True,
                )

            if update % cfg.eval_interval == 0 or update == cfg.total_updates:
                ev = self.evaluate(update)
                if "vs_scripted_home_goals_per_ep" in ev:
                    metric = (
                        ev["vs_scripted_home_goals_per_ep"]
                        - ev["vs_scripted_away_goals_per_ep"]
                    )
                    self.writer.add_scalar(
                        "eval/vs_scripted_home_goals",
                        ev["vs_scripted_home_goals_per_ep"],
                        update,
                    )
                    self.writer.add_scalar(
                        "eval/vs_scripted_away_goals",
                        ev["vs_scripted_away_goals_per_ep"],
                        update,
                    )
                    extra = (
                        f" | vs_scripted={ev['vs_scripted_home_goals_per_ep']:.3f}"
                        f"-{ev['vs_scripted_away_goals_per_ep']:.3f}"
                        f" (sp={ev['vs_scripted_spacing_m']:.1f}m)"
                    )
                else:
                    metric = ev["eval_home_goals_per_ep"] - ev["eval_away_goals_per_ep"]
                    extra = ""

                self.writer.add_scalar(
                    "eval/home_goals_per_ep", ev["eval_home_goals_per_ep"], update
                )
                self.writer.add_scalar(
                    "eval/away_goals_per_ep", ev["eval_away_goals_per_ep"], update
                )
                self.writer.add_scalar("eval/spacing_m", ev["eval_spacing_m"], update)
                print(
                    f"  [eval u={update:04d}] "
                    f"goals/ep={ev['eval_home_goals_per_ep']:.3f}-{ev['eval_away_goals_per_ep']:.3f} "
                    f"spacing={ev['eval_spacing_m']:.1f}m{extra}",
                    flush=True,
                )
                if metric >= self.best_eval_metric:
                    self.best_eval_metric = metric
                    self.model.save_checkpoint(
                        self.out_dir / "best.pt",
                        {
                            "update": update,
                            "scenario": cfg.scenario,
                            "best_eval_metric": self.best_eval_metric,
                        },
                    )
                if cfg.graduate_metric is not None and metric >= cfg.graduate_metric:
                    streak += 1
                    if streak >= cfg.graduate_streak:
                        graduated = True
                        print(
                            f"  [graduate] metric={metric:.3f} >= {cfg.graduate_metric:.3f} "
                            f"for {streak} consecutive evals at update {update}!",
                            flush=True,
                        )
                        self.model.save_checkpoint(
                            self.out_dir / "latest.pt",
                            {
                                "update": update,
                                "scenario": cfg.scenario,
                                "best_eval_metric": self.best_eval_metric,
                            },
                        )
                        break
                else:
                    streak = 0

            if update % cfg.save_interval == 0 or update == cfg.total_updates:
                self.model.save_checkpoint(
                    self.out_dir / "latest.pt",
                    {
                        "update": update,
                        "scenario": cfg.scenario,
                        "best_eval_metric": self.best_eval_metric,
                    },
                )

        self.writer.close()
        return {
            "best_ckpt": str(self.out_dir / "best.pt"),
            "latest_ckpt": str(self.out_dir / "latest.pt"),
            "best_eval_metric": float(self.best_eval_metric),
            "final_update": int(final_update),
            "graduated": graduated,
        }
