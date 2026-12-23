"""M3.3 LeagueMAPPOTrainer: PFSP opponents + Elo ladder + Cross-Play team mixing."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import football_gym as fg
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from algo.mappo import SLOT_TO_TEAM, RolloutBuffer, _idle_actions
from models import NUM_ACTION_KINDS, build_actor_critic, load_actor_critic_checkpoint

from .pool import LeaguePool, PoolEntry, classify_style


@dataclass
class LeagueConfig:
    scenario: str = "11v11"
    num_envs: int = 64
    decision_interval: int = 6
    max_steps: int = 500
    match_mins: float = 4.0
    horizon: int = 64
    total_updates: int = 45
    ppo_epochs: int = 3
    minibatch_size: int = 1024
    lr: float = 2.0e-4
    lr_end: float = 5.0e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.006
    max_grad_norm: float = 0.5
    shaping_start: float = 0.8
    shaping_end: float = 0.2
    shaping_decay_updates: int = 45
    team_spirit: float = 0.5
    seed: int = 20261223
    out_dir: str = "training/out/m3_3_league_11v11"
    device: str = "cuda"
    # M3.1 architecture
    arch: str = "attn_gru"
    chunk_len: int = 16
    d_model: int = 32
    num_heads: int = 4
    fc1_dim: int = 64
    actor_hidden: int = 128
    critic_hidden: int = 256
    # M3.2 cross-position randomization
    randomize_positions: bool = True
    attr_jitter: float = 0.08
    mid_swap_prob: float = 0.35
    randomize_teams: bool = True
    # M3.3 League / PFSP / Cross-Play
    pfsp_frac: float = 0.55
    crossplay_hist_frac: float = 0.25
    crossplay_scripted_frac: float = 0.20
    crossplay_partner_slot_frac: float = 0.40
    matchup_refresh_updates: int = 3
    snapshot_interval: int = 15
    eval_games_per_opponent: int = 8
    eval_max_steps: int = 400
    max_cached_models: int = 6
    initial_learner_elo: float = 1050.0
    seed_pool_ckpts: list[str] = field(default_factory=list)
    scripted_partner_difficulty: str = "professional"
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


class _CachedModel:
    def __init__(self, model: nn.Module, arch: str) -> None:
        self.model = model
        self.arch = arch
        self.is_recurrent = bool(getattr(model, "is_recurrent", False))
        self.h_dim = int(getattr(model, "actor_hidden_dim", 0)) if self.is_recurrent else 0


class LeagueMAPPOTrainer:
    """CTDE Recurrent/Feedforward MAPPO trainer with PFSP opponents and Ad-Hoc Cross-Play."""

    def __init__(self, cfg: LeagueConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(
            cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.np_rng = np.random.default_rng(cfg.seed)

        self.out_dir = Path(cfg.out_dir)
        self.snap_dir = self.out_dir / "snapshots"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.out_dir / "tb"))

        self.env = fg.VecMatchEnv(
            num_envs=cfg.num_envs,
            seed=cfg.seed,
            decision_interval=cfg.decision_interval,
            max_steps=cfg.max_steps,
            match_mins=cfg.match_mins,
            external_home=True,
            external_away=True,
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
        self.actor_h_dim = int(self.model.actor_hidden_dim) if self.is_recurrent else 0
        self.critic_h_dim = int(self.model.critic_hidden_dim) if self.is_recurrent else 0
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)

        if self.is_recurrent:
            self.buffer = RolloutBuffer(
                cfg.horizon, cfg.num_envs, actor_h_dim=self.actor_h_dim, critic_h_dim=self.critic_h_dim
            )
            self.actor_h: np.ndarray | None = np.zeros((cfg.num_envs, 22, self.actor_h_dim), dtype=np.float32)
            self.critic_h: np.ndarray | None = np.zeros((cfg.num_envs, 22, self.critic_h_dim), dtype=np.float32)
        else:
            self.buffer = RolloutBuffer(cfg.horizon, cfg.num_envs)
            self.actor_h = None
            self.critic_h = None
        self.hist_active_buf = np.zeros((cfg.horizon, cfg.num_envs, 22), dtype=np.uint8)

        # Frozen partner/opponent GPU LRU cache & per-env hidden states
        self._cache: OrderedDict[str, _CachedModel] = OrderedDict()
        self._max_pool_h = max(self.actor_h_dim, 128)
        self.partner_h = np.zeros((cfg.num_envs, 22, self._max_pool_h), dtype=np.float32)
        self.opp_h = np.zeros((cfg.num_envs, 22, self._max_pool_h), dtype=np.float32)

        # Matchup state per env
        self.env_opp_id: list[str] = ["scripted_amateur"] * cfg.num_envs
        self.env_partner_id: list[str | None] = [None] * cfg.num_envs
        self.learner_slot_mask = np.zeros((cfg.num_envs, 22), dtype=bool)
        self.partner_slot_mask = np.zeros((cfg.num_envs, 22), dtype=bool)
        self.opp_slot_mask = np.zeros((cfg.num_envs, 22), dtype=bool)

        # Initialize League pool
        self.pool = LeaguePool(learner_elo=cfg.initial_learner_elo)
        self.pool.add_scripted_anchors()
        for i, raw_path in enumerate(cfg.seed_pool_ckpts):
            p = Path(raw_path)
            if not p.is_file():
                print(f"[league] WARN: seed_pool_ckpt not found, skipping: {p}", flush=True)
                continue
            m, meta = load_actor_critic_checkpoint(p, "cpu")
            arch_name = str(meta.get("arch", "attn_gru" if getattr(m, "is_recurrent", False) else "deepsets"))
            entry_id = f"seed_{i}_{p.stem}"
            self.pool.add_checkpoint(
                entry_id=entry_id,
                ckpt_path=p,
                arch=arch_name,
                style="balanced",
                elo=cfg.initial_learner_elo,
                created_update=0,
            )

        self.obs = self.env.reset()
        self._assign_matchups()

    def load_actor_weights(self, ckpt_path: str | Path, load_critic: bool = False) -> None:
        model, _ = load_actor_critic_checkpoint(ckpt_path, self.device)
        self.model.actor.load_state_dict(model.actor.state_dict())
        if load_critic:
            self.model.critic.load_state_dict(model.critic.state_dict())

    def _get_cached_model(self, entry: PoolEntry) -> _CachedModel:
        if entry.id in self._cache:
            self._cache.move_to_end(entry.id)
            return self._cache[entry.id]
        assert entry.ckpt_path is not None
        m, meta = load_actor_critic_checkpoint(entry.ckpt_path, self.device)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        arch = str(meta.get("arch", entry.arch))
        cm = _CachedModel(m, arch)
        self._cache[entry.id] = cm
        if len(self._cache) > self.cfg.max_cached_models:
            self._cache.popitem(last=False)
        return cm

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

    def _assign_matchups(self) -> None:
        cfg = self.cfg
        n = cfg.num_envs
        has_hist = len(self.pool.checkpoint_entries()) > 0
        raw_probs = np.array(
            [
                cfg.pfsp_frac,
                cfg.crossplay_hist_frac if has_hist else 0.0,
                cfg.crossplay_scripted_frac,
            ],
            dtype=np.float64,
        )
        probs = raw_probs / max(raw_probs.sum(), 1e-8)

        self.learner_slot_mask.fill(False)
        self.partner_slot_mask.fill(False)
        self.opp_slot_mask.fill(False)

        for e in range(n):
            mode = int(self.np_rng.choice(3, p=probs))  # 0=pfsp_homo, 1=crossplay_hist, 2=crossplay_scripted
            opp = self.pool.sample_opponent_pfsp(self.np_rng, include_scripted=True)
            self.env_opp_id[e] = opp.id
            self.opp_h[e] = 0.0
            self.partner_h[e] = 0.0

            ext_mask = [False] * 22
            # Away team control
            if opp.kind == "scripted":
                self.env.set_env_difficulty(e, opp.difficulty or "professional")
                # ext_mask[11..22] stays False (scripted opponent)
            else:
                self.env.set_env_difficulty(e, cfg.scripted_partner_difficulty)
                for s in range(12, 22):
                    ext_mask[s] = True
                    self.opp_slot_mask[e, s] = True

            # Home team control (slot 0 GK always scripted)
            outfield_active = [s for s in range(1, 11) if self.obs["active_mask"][e, s] != 0 or True]
            if mode == 0 or not outfield_active:
                self.env_partner_id[e] = None
                for s in range(1, 11):
                    ext_mask[s] = True
                    self.learner_slot_mask[e, s] = True
            elif mode == 1 and has_hist:
                partner = self.pool.sample_teammate_partner(self.np_rng)
                if partner is None:
                    self.env_partner_id[e] = None
                    for s in range(1, 11):
                        ext_mask[s] = True
                        self.learner_slot_mask[e, s] = True
                else:
                    self.env_partner_id[e] = partner.id
                    k = max(1, int(round(len(outfield_active) * cfg.crossplay_partner_slot_frac)))
                    chosen = set(self.np_rng.choice(outfield_active, size=k, replace=False).tolist())
                    for s in range(1, 11):
                        ext_mask[s] = True
                        if s in chosen:
                            self.partner_slot_mask[e, s] = True
                        else:
                            self.learner_slot_mask[e, s] = True
            else:
                # Cross-Play with scripted teammates on home team
                self.env_partner_id[e] = "scripted"
                if opp.kind != "scripted":
                    self.env.set_env_difficulty(e, cfg.scripted_partner_difficulty)
                k = max(1, int(round(len(outfield_active) * cfg.crossplay_partner_slot_frac)))
                chosen = set(self.np_rng.choice(outfield_active, size=k, replace=False).tolist())
                for s in range(1, 11):
                    if s in chosen:
                        ext_mask[s] = False  # scripted teammate
                    else:
                        ext_mask[s] = True
                        self.learner_slot_mask[e, s] = True

            self.env.set_env_external_mask(e, ext_mask)

        self.obs = self.env.refresh_obs()

    @torch.no_grad()
    def _run_frozen_group(
        self,
        entry_id: str,
        obs_dict: dict[str, np.ndarray],
        ns: np.ndarray,
        ps: np.ndarray,
        h_buf: np.ndarray,
        actions_out: np.ndarray,
        deterministic: bool = False,
    ) -> None:
        entry = self.pool.get(entry_id)
        if entry is None or entry.ckpt_path is None or len(ns) == 0:
            return
        cm = self._get_cached_model(entry)
        ego_t = torch.from_numpy(obs_dict["obs"][ns, ps]).to(self.device)
        ent_t = torch.from_numpy(obs_dict["entities"][ns, ps]).to(self.device)
        em_t = torch.from_numpy(obs_dict["entity_mask"][ns, ps]).to(self.device)
        am_t = torch.from_numpy(obs_dict["action_mask"][ns, ps]).to(self.device)
        if cm.is_recurrent:
            hd = cm.h_dim
            h_in = torch.from_numpy(h_buf[ns, ps, :hd]).to(self.device)
            act_t, _, h_out = cm.model.actor.sample_and_logprob(
                ego_t, ent_t, em_t, am_t, h=h_in, deterministic=deterministic
            )
            h_buf[ns, ps, :hd] = h_out.cpu().numpy()
        else:
            act_t, _ = cm.model.actor.sample_and_logprob(
                ego_t, ent_t, em_t, am_t, deterministic=deterministic
            )
        actions_out[ns, ps] = act_t.cpu().numpy()

    @torch.no_grad()
    def _act_all_roles(
        self, obs_dict: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
        n = obs_dict["obs"].shape[0]
        actions = _idle_actions(n)
        log_probs = np.zeros((n, 22), dtype=np.float32)
        values = np.zeros((n, 22), dtype=np.float32)
        next_ah = self.actor_h.copy() if self.actor_h is not None else None
        next_ch = self.critic_h.copy() if self.critic_h is not None else None

        active_bool = obs_dict["active_mask"] != 0
        learner_active = active_bool & self.learner_slot_mask
        ns_l, ps_l = np.nonzero(learner_active)
        if len(ns_l) > 0:
            team_ids = SLOT_TO_TEAM[ps_l]
            ego_t = torch.from_numpy(obs_dict["obs"][ns_l, ps_l]).to(self.device)
            ent_t = torch.from_numpy(obs_dict["entities"][ns_l, ps_l]).to(self.device)
            em_t = torch.from_numpy(obs_dict["entity_mask"][ns_l, ps_l]).to(self.device)
            am_t = torch.from_numpy(obs_dict["action_mask"][ns_l, ps_l]).to(self.device)
            gs_t = torch.from_numpy(obs_dict["global_state"][ns_l, team_ids]).to(self.device)
            if self.is_recurrent:
                ah_in = torch.from_numpy(self.actor_h[ns_l, ps_l]).to(self.device)
                ch_in = torch.from_numpy(self.critic_h[ns_l, ps_l]).to(self.device)
                if self.use_coma:
                    act_t, lp_t, ah_out, pk_t = self.model.actor.sample_and_logprob_with_probs(
                        ego_t, ent_t, em_t, am_t, h=ah_in, deterministic=False
                    )
                    val_t, ch_out = self.model.critic(gs_t, ego_t, h=ch_in, probs_kind=pk_t)
                else:
                    act_t, lp_t, ah_out = self.model.actor.sample_and_logprob(
                        ego_t, ent_t, em_t, am_t, h=ah_in, deterministic=False
                    )
                    val_t, ch_out = self.model.critic(gs_t, ego_t, h=ch_in)
                if next_ah is not None:
                    next_ah[ns_l, ps_l] = ah_out.cpu().numpy()
                if next_ch is not None:
                    next_ch[ns_l, ps_l] = ch_out.cpu().numpy()
            else:
                act_t, lp_t = self.model.actor.sample_and_logprob(
                    ego_t, ent_t, em_t, am_t, deterministic=False
                )
                val_t = self.model.critic(gs_t, ego_t)
            actions[ns_l, ps_l] = act_t.cpu().numpy()
            log_probs[ns_l, ps_l] = lp_t.cpu().numpy()
            values[ns_l, ps_l] = val_t.cpu().numpy()

        # Historical home partners grouped by model id
        partner_groups: dict[str, tuple[list[int], list[int]]] = {}
        ns_p, ps_p = np.nonzero(active_bool & self.partner_slot_mask)
        for e, p in zip(ns_p.tolist(), ps_p.tolist()):
            pid = self.env_partner_id[e]
            if pid and pid != "scripted":
                g = partner_groups.setdefault(pid, ([], []))
                g[0].append(e)
                g[1].append(p)
        for pid, (es, ps) in partner_groups.items():
            self._run_frozen_group(
                pid,
                obs_dict,
                np.asarray(es, dtype=np.int64),
                np.asarray(ps, dtype=np.int64),
                self.partner_h,
                actions,
                deterministic=False,
            )

        # Historical away opponents grouped by model id
        opp_groups: dict[str, tuple[list[int], list[int]]] = {}
        ns_o, ps_o = np.nonzero(active_bool & self.opp_slot_mask)
        for e, p in zip(ns_o.tolist(), ps_o.tolist()):
            oid = self.env_opp_id[e]
            g = opp_groups.setdefault(oid, ([], []))
            g[0].append(e)
            g[1].append(p)
        for oid, (es, ps) in opp_groups.items():
            self._run_frozen_group(
                oid,
                obs_dict,
                np.asarray(es, dtype=np.int64),
                np.asarray(ps, dtype=np.int64),
                self.opp_h,
                actions,
                deterministic=False,
            )

        return actions, log_probs, values, next_ah, next_ch, learner_active.astype(np.uint8)

    @torch.no_grad()
    def _value_learner(self, obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        n = obs_dict["obs"].shape[0]
        values = np.zeros((n, 22), dtype=np.float32)
        ns, ps = np.nonzero((obs_dict["active_mask"] != 0) & self.learner_slot_mask)
        if len(ns) == 0:
            return values
        team_ids = SLOT_TO_TEAM[ps]
        ego_t = torch.from_numpy(obs_dict["obs"][ns, ps]).to(self.device)
        gs_t = torch.from_numpy(obs_dict["global_state"][ns, team_ids]).to(self.device)
        if self.is_recurrent and self.critic_h is not None:
            ch_in = torch.from_numpy(self.critic_h[ns, ps]).to(self.device)
            val_t, _ = self.model.critic(gs_t, ego_t, h=ch_in)
        else:
            val_t = self.model.critic(gs_t, ego_t)
        values[ns, ps] = val_t.cpu().numpy()
        return values

    @torch.no_grad()
    def _eval_vs_entry(self, entry: PoolEntry, seed: int) -> dict[str, float]:
        n = max(1, self.cfg.eval_games_per_opponent)
        is_scripted = entry.kind == "scripted"
        ev_env = fg.VecMatchEnv(
            num_envs=n,
            seed=seed,
            decision_interval=self.cfg.decision_interval,
            max_steps=self.cfg.eval_max_steps,
            match_mins=self.cfg.match_mins,
            external_home=True,
            external_away=not is_scripted,
            scenario=self.cfg.scenario,
            shaping_scale=0.0,
            team_spirit=1.0,
            gamma=self.cfg.gamma,
        )
        if is_scripted:
            for e in range(n):
                ev_env.set_env_difficulty(e, entry.difficulty or "professional")
        obs = ev_env.reset()
        ah = (
            np.zeros((n, 22, self.actor_h_dim), dtype=np.float32)
            if self.is_recurrent
            else None
        )
        opp_cm = self._get_cached_model(entry) if not is_scripted else None
        opp_h = (
            np.zeros((n, 22, opp_cm.h_dim), dtype=np.float32)
            if (opp_cm is not None and opp_cm.is_recurrent)
            else None
        )
        finished = np.zeros(n, dtype=bool)
        scores = np.zeros((n, 2), dtype=np.int32)
        stats = np.zeros((n, 2, int(fg.TEAM_STATS_DIM)), dtype=np.int64)
        own_steps = 0
        tot_steps = 0

        for _ in range(self.cfg.eval_max_steps):
            act_mask = obs["active_mask"] != 0
            gs_home = obs["global_state"][:, 0, :]
            alive = ~finished
            tot_steps += int(alive.sum())
            own_steps += int(((gs_home[:, 9] > 0.5) & alive).sum())

            acts = _idle_actions(n)
            # Home = Learner
            ns_h, ps_h = np.nonzero(act_mask & (SLOT_TO_TEAM[None, :] == 0))
            if len(ns_h) > 0:
                ego_t = torch.from_numpy(obs["obs"][ns_h, ps_h]).to(self.device)
                ent_t = torch.from_numpy(obs["entities"][ns_h, ps_h]).to(self.device)
                em_t = torch.from_numpy(obs["entity_mask"][ns_h, ps_h]).to(self.device)
                am_t = torch.from_numpy(obs["action_mask"][ns_h, ps_h]).to(self.device)
                if self.is_recurrent and ah is not None:
                    h_in = torch.from_numpy(ah[ns_h, ps_h]).to(self.device)
                    a_t, _, h_out = self.model.actor.sample_and_logprob(
                        ego_t, ent_t, em_t, am_t, h=h_in, deterministic=True
                    )
                    ah[ns_h, ps_h] = h_out.cpu().numpy()
                else:
                    a_t, _ = self.model.actor.sample_and_logprob(
                        ego_t, ent_t, em_t, am_t, deterministic=True
                    )
                acts[ns_h, ps_h] = a_t.cpu().numpy()

            # Away = Pool checkpoint
            if opp_cm is not None:
                ns_a, ps_a = np.nonzero(act_mask & (SLOT_TO_TEAM[None, :] == 1))
                if len(ns_a) > 0:
                    ego_t = torch.from_numpy(obs["obs"][ns_a, ps_a]).to(self.device)
                    ent_t = torch.from_numpy(obs["entities"][ns_a, ps_a]).to(self.device)
                    em_t = torch.from_numpy(obs["entity_mask"][ns_a, ps_a]).to(self.device)
                    am_t = torch.from_numpy(obs["action_mask"][ns_a, ps_a]).to(self.device)
                    if opp_cm.is_recurrent and opp_h is not None:
                        h_in = torch.from_numpy(opp_h[ns_a, ps_a]).to(self.device)
                        a_t, _, h_out = opp_cm.model.actor.sample_and_logprob(
                            ego_t, ent_t, em_t, am_t, h=h_in, deterministic=True
                        )
                        opp_h[ns_a, ps_a] = h_out.cpu().numpy()
                    else:
                        a_t, _ = opp_cm.model.actor.sample_and_logprob(
                            ego_t, ent_t, em_t, am_t, deterministic=True
                        )
                    acts[ns_a, ps_a] = a_t.cpu().numpy()

            out = ev_env.step(acts)
            stats[alive] += out["stats_delta"][alive]
            newly = (out["dones"] == 1) & (~finished)
            if newly.any():
                scores[newly] = out["scores"][newly]
                finished |= newly
            d_all = out["dones"] == 1
            if d_all.any():
                if ah is not None:
                    ah[d_all] = 0.0
                if opp_h is not None:
                    opp_h[d_all] = 0.0
            obs = out
            if finished.all():
                break

        if (~finished).any():
            for e in np.nonzero(~finished)[0]:
                scores[e] = ev_env.env_score(int(e))

        wins = int((scores[:, 0] > scores[:, 1]).sum())
        draws = int((scores[:, 0] == scores[:, 1]).sum())
        losses = int((scores[:, 0] < scores[:, 1]).sum())
        idx = {nm: i for i, nm in enumerate(list(fg.TEAM_STAT_NAMES))}
        hs = stats[:, 0, :].mean(axis=0)
        return {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "gh": float(scores[:, 0].mean()),
            "ga": float(scores[:, 1].mean()),
            "shots_per_ep": float(hs[idx["shots"]]),
            "passes_per_ep": float(hs[idx["passes"]]),
            "long_passes_per_ep": float(hs[idx["long_passes"]]),
            "tackles_per_ep": float(hs[idx["tackles"]]),
            "possession_share_pct": own_steps / max(tot_steps, 1) * 100.0,
        }

    def _run_tournament_and_snapshot(self, update: int) -> str:
        # Select representative opponents: amateur, pro, top, plus latest snapshot
        opps: list[PoolEntry] = []
        for aid in ("scripted_amateur", "scripted_pro", "scripted_top"):
            e = self.pool.get(aid)
            if e is not None:
                opps.append(e)
        ckpts = self.pool.checkpoint_entries()
        if ckpts:
            latest_ckpt = max(ckpts, key=lambda x: (x.created_update, x.elo))
            opps.append(latest_ckpt)

        style_agg: dict[str, list[float]] = {
            "possession_share_pct": [],
            "passes_per_ep": [],
            "long_passes_per_ep": [],
            "tackles_per_ep": [],
            "shots_per_ep": [],
        }
        parts = []
        self.model.eval()
        for k, opp in enumerate(opps):
            res = self._eval_vs_entry(opp, seed=self.cfg.seed + 50000 + update * 31 + k)
            self.pool.update_elo_matchup(opp.id, res["wins"], res["draws"], res["losses"], k=24.0)
            parts.append(
                f"{opp.id}:{res['gh']:.2f}-{res['ga']:.2f}({res['wins']}/{res['draws']}/{res['losses']})"
            )
            for sk in style_agg:
                style_agg[sk].append(res[sk])
            self.writer.add_scalar(f"eval_league/gh_{opp.id}", res["gh"], update)
            self.writer.add_scalar(f"eval_league/ga_{opp.id}", res["ga"], update)

        avg_metrics = {k: float(np.mean(v)) if v else 0.0 for k, v in style_agg.items()}
        style = classify_style(avg_metrics)
        snap_path = self.snap_dir / f"u{update:04d}.pt"
        meta = {
            "update": update,
            "scenario": self.cfg.scenario,
            "elo": round(self.pool.learner_elo, 2),
            "style": style,
        }
        self.model.save_checkpoint(snap_path, meta)
        self.pool.add_checkpoint(
            entry_id=f"u{update:04d}",
            ckpt_path=snap_path,
            arch=self.cfg.arch,
            style=style,
            elo=self.pool.learner_elo,
            created_update=update,
        )
        if self.pool.learner_elo >= self.pool.best_elo:
            self.model.save_checkpoint(self.out_dir / "best.pt", meta)
        self.model.save_checkpoint(self.out_dir / "latest.pt", meta)
        self.pool.save(self.out_dir / "league_pool.json")
        self.writer.add_scalar("league/learner_elo", self.pool.learner_elo, update)
        return (
            f"  [league u={update:04d}] elo={self.pool.learner_elo:.1f} "
            f"(best={self.pool.best_elo:.1f}) style={style} | " + " ".join(parts)
        )

    def train(self) -> dict[str, Any]:
        cfg = self.cfg
        actor_params = sum(p.numel() for p in self.model.actor.parameters())
        print(
            f"[LEAGUE] device={self.device} arch={cfg.arch} coma={int(self.use_coma)} scenario={cfg.scenario} "
            f"envs={cfg.num_envs} horizon={cfg.horizon} updates={cfg.total_updates} "
            f"pool_init={len(self.pool.entries)} actor_params={actor_params:,}",
            flush=True,
        )

        for update in range(1, cfg.total_updates + 1):
            t0 = time.perf_counter()
            if update > 1 and (update - 1) % max(1, cfg.matchup_refresh_updates) == 0:
                self._assign_matchups()

            shaping = self._shaping_scale(update)
            tau_now = self._team_spirit_at(update)
            lr_now = self._lr_at(update)
            self.env.set_shaping_scale(shaping)
            self.env.set_team_spirit(tau_now)
            self.writer.add_scalar("train/team_spirit", tau_now, update)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

            self.model.eval()
            rew_sum = 0.0
            rew_cnt = 0
            done_eps = 0
            goals_home = 0
            goals_away = 0

            for t in range(cfg.horizon):
                pre_ah = self.actor_h
                pre_ch = self.critic_h
                acts, lps, vals, next_ah, next_ch, learner_act_u8 = self._act_all_roles(self.obs)
                out = self.env.step(acts)

                # Record all external teammates whose actions are in `acts` for COMA histogram
                self.hist_active_buf[t] = (
                    (self.obs["active_mask"] != 0)
                    & (self.learner_slot_mask | self.partner_slot_mask | self.opp_slot_mask)
                ).astype(np.uint8)
                # Store ONLY Learner-controlled slots in active_mask for PPO loss!
                obs_buf = dict(self.obs)
                obs_buf["active_mask"] = learner_act_u8
                self.buffer.insert(
                    t,
                    obs_buf,
                    acts,
                    lps,
                    vals,
                    out["player_rewards"],
                    out["dones"],
                    actor_h=pre_ah,
                    critic_h=pre_ch,
                )
                l_mask = learner_act_u8 != 0
                if l_mask.any():
                    rew_sum += float(out["player_rewards"][l_mask].sum())
                    rew_cnt += int(l_mask.sum())

                d_idx = out["dones"] == 1
                if d_idx.any():
                    done_eps += int(d_idx.sum())
                    goals_home += int(out["scores"][d_idx, 0].sum())
                    goals_away += int(out["scores"][d_idx, 1].sum())
                    for e in np.nonzero(d_idx)[0].tolist():
                        hg, ag = int(out["scores"][e, 0]), int(out["scores"][e, 1])
                        self.pool.record_match_outcome(
                            self.env_opp_id[e],
                            learner_won=(hg > ag),
                            draw=(hg == ag),
                        )
                    if next_ah is not None:
                        next_ah[d_idx] = 0.0
                    if next_ch is not None:
                        next_ch[d_idx] = 0.0
                    self.partner_h[d_idx] = 0.0
                    self.opp_h[d_idx] = 0.0
                self.actor_h = next_ah
                self.critic_h = next_ch
                self.obs = out

            last_vals = self._value_learner(self.obs)
            self.buffer.compute_gae(last_vals, cfg.gamma, cfg.gae_lambda)

            # PPO update
            self.model.train()
            pg_losses, vf_losses, entropies, kls, coma_stds = [], [], [], [], []
            for _ in range(cfg.ppo_epochs):
                if self.is_recurrent:
                    batch_seqs = max(1, cfg.minibatch_size // cfg.chunk_len)
                    for mb in self.buffer.iter_recurrent_minibatches(
                        batch_seqs,
                        cfg.chunk_len,
                        self.device,
                        self.np_rng,
                        include_hist=self.use_coma,
                        hist_active_mask=self.hist_active_buf if self.use_coma else None,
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
                        msum = act_mask_f.sum().clamp(min=1.0)
                        with torch.no_grad():
                            approx_kl = (((ratio - 1.0) - log_ratio) * act_mask_f).sum().item() / float(msum.item())

                        if self.use_coma and probs_kind is not None and hist_seq is not None:
                            q_seq = self.model.critic.forward_sequence_q(
                                gs, ego, hist_seq, h0_c, done_before
                            )
                            kind_idx = act[..., 0].long().clamp(0, NUM_ACTION_KINDS - 1)
                            new_val = q_seq.gather(-1, kind_idx.unsqueeze(-1)).squeeze(-1)
                            with torch.no_grad():
                                coma_base = (probs_kind * q_seq).sum(dim=-1)
                                coma_adv = new_val - coma_base
                                c_mean = (coma_adv * act_mask_f).sum() / msum
                                c_var = (((coma_adv - c_mean) ** 2) * act_mask_f).sum() / msum
                                c_std = c_var.sqrt()
                                coma_adv_norm = ((coma_adv - c_mean) / (c_std + 1e-6)).clamp(-5.0, 5.0)
                                coma_stds.append(float(c_std.item()))
                            adv_used = (1.0 - cfg.coma_coef) * adv + cfg.coma_coef * coma_adv_norm
                        else:
                            new_val = self.model.critic.forward_sequence(gs, ego, h0_c, done_before)
                            adv_used = adv

                        pg1 = -adv_used * ratio
                        pg2 = -adv_used * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                        pg_loss = (torch.max(pg1, pg2) * act_mask_f).sum() / msum
                        v_clip = old_val + torch.clamp(new_val - old_val, -cfg.clip_coef, cfg.clip_coef)
                        vf_loss = (0.5 * torch.max((new_val - ret) ** 2, (v_clip - ret) ** 2) * act_mask_f).sum() / msum
                        ent_loss = (entropy * act_mask_f).sum() / msum
                        loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent_loss
                        self.optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                        self.optimizer.step()
                        pg_losses.append(float(pg_loss.item()))
                        vf_losses.append(float(vf_loss.item()))
                        entropies.append(float(ent_loss.item()))
                        kls.append(approx_kl)
                else:
                    for mb in self.buffer.iter_active_minibatches(cfg.minibatch_size, self.device, self.np_rng):
                        (ego, ent, em, am, gs, act, old_lp, old_val, ret, adv) = mb
                        new_lp, entropy = self.model.actor.evaluate_actions(ego, ent, em, am, act)
                        log_ratio = new_lp - old_lp
                        ratio = log_ratio.exp()
                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        pg1 = -adv * ratio
                        pg2 = -adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                        pg_loss = torch.max(pg1, pg2).mean()
                        new_val = self.model.critic(gs, ego)
                        v_clip = old_val + torch.clamp(new_val - old_val, -cfg.clip_coef, cfg.clip_coef)
                        vf_loss = 0.5 * torch.max((new_val - ret) ** 2, (v_clip - ret) ** 2).mean()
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

            elapsed = time.perf_counter() - t0
            sps = (cfg.horizon * cfg.num_envs) / max(elapsed, 1e-6)
            mean_r = rew_sum / max(rew_cnt, 1)
            self.writer.add_scalar("train/mean_reward", mean_r, update)
            self.writer.add_scalar("train/entropy", float(np.mean(entropies)), update)
            self.writer.add_scalar("perf/env_steps_per_sec", sps, update)

            if update == 1 or update % 5 == 0 or update == cfg.total_updates:
                coma_str = f" cStd={np.mean(coma_stds):.3f}" if coma_stds else ""
                print(
                    f"[u={update:04d}/{cfg.total_updates}] r={mean_r:+.4f} "
                    f"gH={goals_home / max(done_eps, 1):.2f} gA={goals_away / max(done_eps, 1):.2f} "
                    f"pg={np.mean(pg_losses):+.4f} vf={np.mean(vf_losses):.4f} "
                    f"ent={np.mean(entropies):.3f} kl={np.mean(kls):.4f} "
                    f"sh={shaping:.2f} tau={tau_now:.2f}{coma_str} elo={self.pool.learner_elo:.1f} {sps:,.0f} env_sps",
                    flush=True,
                )

            if update % cfg.snapshot_interval == 0 or update == cfg.total_updates:
                print(self._run_tournament_and_snapshot(update), flush=True)

        self.writer.close()
        return {
            "best_ckpt": str(self.out_dir / "best.pt"),
            "latest_ckpt": str(self.out_dir / "latest.pt"),
            "pool_json": str(self.out_dir / "league_pool.json"),
            "learner_elo": self.pool.learner_elo,
            "best_elo": self.pool.best_elo,
        }
