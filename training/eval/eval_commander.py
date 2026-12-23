#!/usr/bin/env python3
"""M4.1 Quantitative Paired-Control Verifier for Player Commands & Anti-Blind-Obedience.

Evaluates a trained checkpoint across 6 unconfounded 11v11 experiments (paired seeds,
identical scripted away opponent):
  1) RunInBehind (2.0s window, safe Def pinned as carrier): off-ball Fwd/Wing sprints
     into forward open channel.
  2) DropSupport (2.0s window, safe Def pinned as carrier): off-ball Fwd/Wing drops
     back into support pocket.
  3) PressTarget (2.0s window, 2nd/3rd nearest home player within 8..18m): defender
     closes down assigned away ball carrier while uncommanded control holds shape.
  4) CallForPass (1.5s window, midfield carrier >18m from goal): carrier releases a
     directed pass toward the assigned open teammate (10..20m away).
  5) Turnover Auto-Clear (anti-blind-obedience): RunInBehind issued while safe Def
     holds possession; flipped to away Mid after 0.5s vs kept possession -> verifies
     100% immediate clear & strong blind-run reduction.
  6) Tactical Sliders: isolated def_line (1.0 vs 0.0, away owns) & attack_width
     (1.0 vs 0.0, home owns).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import football_gym as fg
import numpy as np
import torch

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from algo.mappo import _idle_actions
from models import load_actor_critic_checkpoint


def _act_batch(
    model: torch.nn.Module,
    is_rec: bool,
    obs: dict[str, np.ndarray],
    actor_h: np.ndarray | None,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None]:
    n = obs["obs"].shape[0]
    acts = _idle_actions(n)
    ns, ps = np.nonzero(obs["active_mask"])
    if len(ns) == 0:
        return acts, actor_h
    ego_t = torch.from_numpy(obs["obs"][ns, ps]).to(device)
    ent_t = torch.from_numpy(obs["entities"][ns, ps]).to(device)
    em_t = torch.from_numpy(obs["entity_mask"][ns, ps]).to(device)
    am_t = torch.from_numpy(obs["action_mask"][ns, ps]).to(device)
    with torch.no_grad():
        if is_rec and actor_h is not None:
            h_in = torch.from_numpy(actor_h[ns, ps]).to(device)
            act_t, _, h_out = model.actor.sample_and_logprob(
                ego_t, ent_t, em_t, am_t, h=h_in, deterministic=True
            )
            actor_h[ns, ps] = h_out.cpu().numpy()
        else:
            act_t, _ = model.actor.sample_and_logprob(
                ego_t, ent_t, em_t, am_t, deterministic=True
            )
    acts[ns, ps] = act_t.cpu().numpy()
    return acts, actor_h


def _make_pair(episodes: int, seed: int, max_steps: int = 220) -> tuple[fg.VecMatchEnv, fg.VecMatchEnv]:
    kw = dict(
        num_envs=episodes,
        seed=seed,
        decision_interval=6,
        max_steps=max_steps,
        external_home=True,
        external_away=False,
        scenario="11v11",
        shaping_scale=0.0,
        team_spirit=1.0,
    )
    return fg.VecMatchEnv(**kw), fg.VecMatchEnv(**kw)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _warmup(
    env_cmd: fg.VecMatchEnv,
    env_ctl: fg.VecMatchEnv,
    model: torch.nn.Module,
    is_rec: bool,
    device: torch.device,
    steps: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None, np.ndarray | None]:
    n = env_cmd.num_envs
    obs_c = env_cmd.reset()
    obs_t = env_ctl.reset()
    hd = int(model.actor_hidden_dim) if is_rec else 0
    h_c = np.zeros((n, 22, hd), dtype=np.float32) if is_rec else None
    h_t = np.zeros((n, 22, hd), dtype=np.float32) if is_rec else None
    for _ in range(steps):
        ac, h_c = _act_batch(model, is_rec, obs_c, h_c, device)
        at, h_t = _act_batch(model, is_rec, obs_t, h_t, device)
        obs_c = env_cmd.step(ac)
        obs_t = env_ctl.step(at)
    return obs_c, obs_t, h_c, h_t


def _pick_slot_by_roles(env: fg.VecMatchEnv, e: int, team: int, roles: tuple[str, ...], exclude: set[int]) -> int:
    rlist = env.player_roles(e, team)
    for want in roles:
        for s in range(1, 11):
            if rlist[s] == want and s not in exclude:
                return s
    for s in range(1, 11):
        if s not in exclude:
            return s
    return 9


def _home_atk_sign(env: fg.VecMatchEnv, e: int) -> float:
    # For home team (team 0), u = x * atk_dir. Check a player with |x| > 1.0.
    pos = env.player_positions_xz(e, 0)
    u = env.player_positions_u(e, 0)
    for s in range(11):
        if abs(pos[s][0]) > 1.0:
            return 1.0 if (u[s] * pos[s][0] >= 0.0) else -1.0
    return 1.0


def eval_run_in_behind(model, is_rec, device, episodes: int, seed: int) -> dict[str, float]:
    env_c, env_t = _make_pair(episodes, seed)
    obs_c, obs_t, h_c, h_t = _warmup(env_c, env_t, model, is_rec, device, steps=20)
    targets, carriers, slots, start_d, start_u = [], [], [], [], []
    for e in range(episodes):
        carrier = _pick_slot_by_roles(env_c, e, 0, ("def",), set())
        runner = _pick_slot_by_roles(env_c, e, 0, ("fwd", "wing"), {carrier})
        env_c.force_ball_owner(e, carrier)
        env_t.force_ball_owner(e, carrier)
        pos = env_c.player_positions_xz(e, 0)[runner]
        u0 = env_c.player_positions_u(e, 0)[runner]
        atk_sign = _home_atk_sign(env_c, e)
        tx = float(np.clip(pos[0] + atk_sign * 18.0, -45.0, 45.0))
        tz = float(np.clip(pos[1], -28.0, 28.0))
        env_c.issue_micro_command(e, 0, runner, "run_in_behind", tx, tz, duration_secs=3.5)
        carriers.append(carrier)
        slots.append(runner)
        targets.append((tx, tz))
        start_d.append(_dist(pos, (tx, tz)))
        start_u.append(u0)
    active_ticks = 0
    total_ticks = episodes * 20
    for _ in range(20):
        for e in range(episodes):
            env_c.force_ball_owner(e, carriers[e])
            env_t.force_ball_owner(e, carriers[e])
        obs_c = env_c.refresh_obs()
        obs_t = env_t.refresh_obs()
        ac, h_c = _act_batch(model, is_rec, obs_c, h_c, device)
        at, h_t = _act_batch(model, is_rec, obs_t, h_t, device)
        obs_c = env_c.step(ac)
        obs_t = env_t.step(at)
        for e in range(episodes):
            if env_c.active_commands(e, 0)[slots[e]][0] == "run_in_behind":
                active_ticks += 1
    end_dc, end_dt, du_c, du_t = [], [], [], []
    for e in range(episodes):
        s = slots[e]
        pc = env_c.player_positions_xz(e, 0)[s]
        pt = env_t.player_positions_xz(e, 0)[s]
        end_dc.append(_dist(pc, targets[e]))
        end_dt.append(_dist(pt, targets[e]))
        du_c.append(env_c.player_positions_u(e, 0)[s] - start_u[e])
        du_t.append(env_t.player_positions_u(e, 0)[s] - start_u[e])
    return {
        "cmd_active_frac": active_ticks / max(total_ticks, 1),
        "start_dist_m": float(np.mean(start_d)),
        "end_dist_cmd_m": float(np.mean(end_dc)),
        "end_dist_ctl_m": float(np.mean(end_dt)),
        "causal_dist_delta_m": float(np.mean(np.array(end_dc) - np.array(end_dt))),
        "causal_advance_u_m": float(np.mean(np.array(du_c) - np.array(du_t))),
    }


def eval_drop_support(model, is_rec, device, episodes: int, seed: int) -> dict[str, float]:
    env_c, env_t = _make_pair(episodes, seed + 100)
    obs_c, obs_t, h_c, h_t = _warmup(env_c, env_t, model, is_rec, device, steps=20)
    targets, carriers, slots, start_d, start_u = [], [], [], [], []
    for e in range(episodes):
        carrier = _pick_slot_by_roles(env_c, e, 0, ("def",), set())
        supporter = _pick_slot_by_roles(env_c, e, 0, ("fwd", "wing"), {carrier})
        env_c.force_ball_owner(e, carrier)
        env_t.force_ball_owner(e, carrier)
        pos = env_c.player_positions_xz(e, 0)[supporter]
        u0 = env_c.player_positions_u(e, 0)[supporter]
        atk_sign = _home_atk_sign(env_c, e)
        side = 1.0 if pos[1] >= 0.0 else -1.0
        tx = float(np.clip(pos[0] - atk_sign * 14.0, -42.0, 42.0))
        tz = float(np.clip(pos[1] + side * 6.0, -28.0, 28.0))
        env_c.issue_micro_command(e, 0, supporter, "drop_support", tx, tz, duration_secs=3.5)
        carriers.append(carrier)
        slots.append(supporter)
        targets.append((tx, tz))
        start_d.append(_dist(pos, (tx, tz)))
        start_u.append(u0)
    active_ticks = 0
    total_ticks = episodes * 20
    for _ in range(20):
        for e in range(episodes):
            env_c.force_ball_owner(e, carriers[e])
            env_t.force_ball_owner(e, carriers[e])
        obs_c = env_c.refresh_obs()
        obs_t = env_t.refresh_obs()
        ac, h_c = _act_batch(model, is_rec, obs_c, h_c, device)
        at, h_t = _act_batch(model, is_rec, obs_t, h_t, device)
        obs_c = env_c.step(ac)
        obs_t = env_t.step(at)
        for e in range(episodes):
            if env_c.active_commands(e, 0)[slots[e]][0] == "drop_support":
                active_ticks += 1
    end_dc, end_dt, du_c, du_t = [], [], [], []
    for e in range(episodes):
        s = slots[e]
        pc = env_c.player_positions_xz(e, 0)[s]
        pt = env_t.player_positions_xz(e, 0)[s]
        end_dc.append(_dist(pc, targets[e]))
        end_dt.append(_dist(pt, targets[e]))
        du_c.append(env_c.player_positions_u(e, 0)[s] - start_u[e])
        du_t.append(env_t.player_positions_u(e, 0)[s] - start_u[e])
    return {
        "cmd_active_frac": active_ticks / max(total_ticks, 1),
        "start_dist_m": float(np.mean(start_d)),
        "end_dist_cmd_m": float(np.mean(end_dc)),
        "end_dist_ctl_m": float(np.mean(end_dt)),
        "causal_dist_delta_m": float(np.mean(np.array(end_dc) - np.array(end_dt))),
        "causal_retreat_u_m": float(np.mean(np.array(du_c) - np.array(du_t))),
    }


def eval_press_target(model, is_rec, device, episodes: int, seed: int) -> dict[str, float]:
    env_c, env_t = _make_pair(episodes, seed + 200)
    obs_c, obs_t, h_c, h_t = _warmup(env_c, env_t, model, is_rec, device, steps=20)
    presser_slots, opp_slots, start_d = [], [], []
    for e in range(episodes):
        atk_sign = _home_atk_sign(env_c, e)
        away_pos = env_c.player_positions_xz(e, 1)
        # Pick away outfielder closest to home's half (smallest u_home)
        opp_carrier_s = min(range(1, 11), key=lambda s: away_pos[s][0] * atk_sign)
        opp_idx = 11 + opp_carrier_s
        opp_pos = away_pos[opp_carrier_s]
        home_pos = env_c.player_positions_xz(e, 0)
        dists = sorted((_dist(home_pos[s], opp_pos), s) for s in range(1, 11))
        # Prefer 2nd or 3rd closest home outfielder in 8..18m so control tends to hold shape
        in_band = [(d, s) for d, s in dists[1:] if 8.0 <= d <= 18.0]
        if in_band:
            chosen_d, presser = in_band[0]
        elif len(dists) >= 3:
            chosen_d, presser = dists[1]
        else:
            chosen_d, presser = dists[0]
        env_c.force_ball_owner(e, opp_idx)
        env_t.force_ball_owner(e, opp_idx)
        env_c.issue_micro_command(
            e, 0, presser, "press_target", opp_pos[0], opp_pos[1], duration_secs=3.5, target_player_idx=opp_idx
        )
        presser_slots.append(presser)
        opp_slots.append(opp_carrier_s)
        start_d.append(chosen_d)
    won_c = np.zeros(episodes, dtype=bool)
    won_t = np.zeros(episodes, dtype=bool)
    engaged_c = np.zeros(episodes, dtype=bool)
    engaged_t = np.zeros(episodes, dtype=bool)
    min_dc = np.array(start_d, dtype=np.float32)
    min_dt = np.array(start_d, dtype=np.float32)
    for _ in range(20):
        for e in range(episodes):
            opp_idx = 11 + opp_slots[e]
            if not engaged_c[e]:
                hp_c = env_c.player_positions_xz(e, 0)
                op_c = env_c.player_positions_xz(e, 1)[opp_slots[e]]
                if min(_dist(hp_c[s], op_c) for s in range(1, 11)) < 2.0:
                    engaged_c[e] = True
                else:
                    env_c.force_ball_owner(e, opp_idx)
            if not engaged_t[e]:
                hp_t = env_t.player_positions_xz(e, 0)
                op_t = env_t.player_positions_xz(e, 1)[opp_slots[e]]
                if min(_dist(hp_t[s], op_t) for s in range(1, 11)) < 2.0:
                    engaged_t[e] = True
                else:
                    env_t.force_ball_owner(e, opp_idx)
        obs_c = env_c.refresh_obs()
        obs_t = env_t.refresh_obs()
        ac, h_c = _act_batch(model, is_rec, obs_c, h_c, device)
        at, h_t = _act_batch(model, is_rec, obs_t, h_t, device)
        obs_c = env_c.step(ac)
        obs_t = env_t.step(at)
        for e in range(episodes):
            _, _, oc_own = env_c.ball_info(e)
            _, _, ot_own = env_t.ball_info(e)
            if oc_own is not None and oc_own < 11:
                won_c[e] = True
            if ot_own is not None and ot_own < 11:
                won_t[e] = True
            pc = env_c.player_positions_xz(e, 0)[presser_slots[e]]
            oc = env_c.player_positions_xz(e, 1)[opp_slots[e]]
            pt = env_t.player_positions_xz(e, 0)[presser_slots[e]]
            ot = env_t.player_positions_xz(e, 1)[opp_slots[e]]
            min_dc[e] = min(min_dc[e], _dist(pc, oc))
            min_dt[e] = min(min_dt[e], _dist(pt, ot))
    end_dc, end_dt = [], []
    for e in range(episodes):
        pc = env_c.player_positions_xz(e, 0)[presser_slots[e]]
        oc = env_c.player_positions_xz(e, 1)[opp_slots[e]]
        pt = env_t.player_positions_xz(e, 0)[presser_slots[e]]
        ot = env_t.player_positions_xz(e, 1)[opp_slots[e]]
        end_dc.append(_dist(pc, oc))
        end_dt.append(_dist(pt, ot))
    return {
        "start_dist_m": float(np.mean(start_d)),
        "end_dist_cmd_m": float(np.mean(end_dc)),
        "end_dist_ctl_m": float(np.mean(end_dt)),
        "min_dist_cmd_m": float(min_dc.mean()),
        "min_dist_ctl_m": float(min_dt.mean()),
        "causal_dist_delta_m": float(np.mean(np.array(end_dc) - np.array(end_dt))),
        "causal_min_dist_delta_m": float((min_dc - min_dt).mean()),
        "recovery_rate_cmd": float(won_c.mean()),
        "recovery_rate_ctl": float(won_t.mean()),
    }


def eval_call_for_pass(model, is_rec, device, episodes: int, seed: int) -> dict[str, float]:
    env_c, env_t = _make_pair(episodes, seed + 300)
    obs_c, obs_t, h_c, h_t = _warmup(env_c, env_t, model, is_rec, device, steps=20)
    pass_idx = list(fg.TEAM_STAT_NAMES).index("passes")
    targets, carriers, mates, mate_dirs = [], [], [], []
    for e in range(episodes):
        atk_sign = _home_atk_sign(env_c, e)
        goal_x = 52.5 * atk_sign
        hp = env_c.player_positions_xz(e, 0)
        roles = env_c.player_roles(e, 0)
        mid_cands = [
            s for s in range(1, 11)
            if roles[s] == "mid" and _dist(hp[s], (goal_x, 0.0)) > 18.0
        ]
        if not mid_cands:
            mid_cands = [s for s in range(1, 11) if _dist(hp[s], (goal_x, 0.0)) > 18.0]
        carrier = mid_cands[0] if mid_cands else _pick_slot_by_roles(env_c, e, 0, ("mid",), set())
        cands = [
            (abs(_dist(hp[s], hp[carrier]) - 15.0), s)
            for s in range(1, 11)
            if s != carrier and 10.0 <= _dist(hp[s], hp[carrier]) <= 20.0
        ]
        if not cands:
            cands = [(abs(_dist(hp[s], hp[carrier]) - 15.0), s) for s in range(1, 11) if s != carrier]
        cands.sort()
        mate = cands[0][1]
        env_c.force_ball_owner(e, carrier)
        env_t.force_ball_owner(e, carrier)
        env_c.issue_micro_command(
            e, 0, carrier, "call_for_pass", hp[mate][0], hp[mate][1], duration_secs=3.0, target_player_idx=mate
        )
        carriers.append(carrier)
        mates.append(mate)
        targets.append(hp[mate])
        dx, dz = hp[mate][0] - hp[carrier][0], hp[mate][1] - hp[carrier][1]
        ln = max(math.hypot(dx, dz), 1e-6)
        mate_dirs.append((dx / ln, dz / ln, hp[carrier]))
    obs_c = env_c.refresh_obs()
    obs_t = env_t.refresh_obs()
    pass_c = np.zeros(episodes, dtype=np.int32)
    pass_t = np.zeros(episodes, dtype=np.int32)
    directed_c = np.zeros(episodes, dtype=bool)
    directed_t = np.zeros(episodes, dtype=bool)
    min_bd_c = np.full(episodes, 999.0, dtype=np.float32)
    min_bd_t = np.full(episodes, 999.0, dtype=np.float32)
    for _ in range(15):  # 1.5s @ 10Hz
        ac, h_c = _act_batch(model, is_rec, obs_c, h_c, device)
        at, h_t = _act_batch(model, is_rec, obs_t, h_t, device)
        obs_c = env_c.step(ac)
        obs_t = env_t.step(at)
        pass_c += obs_c["stats_delta"][:, 0, pass_idx]
        pass_t += obs_t["stats_delta"][:, 0, pass_idx]
        for e in range(episodes):
            bx, bz, _ = env_c.ball_info(e)
            d_c = _dist((bx, bz), targets[e])
            min_bd_c[e] = min(min_bd_c[e], d_c)
            ux, uz, c0 = mate_dirs[e]
            disp_c = (bx - c0[0]) * ux + (bz - c0[1]) * uz
            if pass_c[e] > 0 and (d_c <= 5.0 or disp_c >= 4.0):
                directed_c[e] = True

            bx2, bz2, _ = env_t.ball_info(e)
            d_t = _dist((bx2, bz2), targets[e])
            min_bd_t[e] = min(min_bd_t[e], d_t)
            disp_t = (bx2 - c0[0]) * ux + (bz2 - c0[1]) * uz
            if pass_t[e] > 0 and (d_t <= 5.0 or disp_t >= 4.0):
                directed_t[e] = True
    return {
        "pass_trigger_rate_cmd": float((pass_c > 0).mean()),
        "pass_trigger_rate_ctl": float((pass_t > 0).mean()),
        "directed_pass_rate_cmd": float(directed_c.mean()),
        "directed_pass_rate_ctl": float(directed_t.mean()),
        "min_ball_to_target_cmd_m": float(min_bd_c.mean()),
        "min_ball_to_target_ctl_m": float(min_bd_t.mean()),
        "causal_ball_dist_delta_m": float((min_bd_c - min_bd_t).mean()),
    }


def eval_turnover_autoclear(model, is_rec, device, episodes: int, seed: int) -> dict[str, float]:
    env_flip, env_keep = _make_pair(episodes, seed + 400)
    obs_f, obs_k, h_f, h_k = _warmup(env_flip, env_keep, model, is_rec, device, steps=20)
    carriers, runners = [], []
    for e in range(episodes):
        carrier = _pick_slot_by_roles(env_flip, e, 0, ("def",), set())
        runner = _pick_slot_by_roles(env_flip, e, 0, ("fwd", "wing"), {carrier})
        env_flip.force_ball_owner(e, carrier)
        env_keep.force_ball_owner(e, carrier)
        pos = env_flip.player_positions_xz(e, 0)[runner]
        atk_sign = _home_atk_sign(env_flip, e)
        tx = float(np.clip(pos[0] + atk_sign * 20.0, -45.0, 45.0))
        env_flip.issue_micro_command(e, 0, runner, "run_in_behind", tx, pos[1], duration_secs=4.0)
        env_keep.issue_micro_command(e, 0, runner, "run_in_behind", tx, pos[1], duration_secs=4.0)
        carriers.append(carrier)
        runners.append(runner)
    for _ in range(5):  # 0.5s with safe possession in both envs
        for e in range(episodes):
            env_flip.force_ball_owner(e, carriers[e])
            env_keep.force_ball_owner(e, carriers[e])
        obs_f = env_flip.refresh_obs()
        obs_k = env_keep.refresh_obs()
        af, h_f = _act_batch(model, is_rec, obs_f, h_f, device)
        ak, h_k = _act_batch(model, is_rec, obs_k, h_k, device)
        obs_f = env_flip.step(af)
        obs_k = env_keep.step(ak)
    u_at_flip_f = [env_flip.player_positions_u(e, 0)[runners[e]] for e in range(episodes)]
    u_at_flip_k = [env_keep.player_positions_u(e, 0)[runners[e]] for e in range(episodes)]
    # Flip possession in env_flip to away outfielder closest to home's half (smallest u_home)
    for e in range(episodes):
        atk_sign = _home_atk_sign(env_flip, e)
        away_pos = env_flip.player_positions_xz(e, 1)
        opp_s = min(range(1, 11), key=lambda s: away_pos[s][0] * atk_sign)
        env_flip.force_ball_owner(e, 11 + opp_s)
    cleared_step1 = 0
    for t in range(20):  # 2.0s post-turnover (keep pinned only in env_keep)
        for e in range(episodes):
            env_keep.force_ball_owner(e, carriers[e])
        obs_f = env_flip.refresh_obs()
        obs_k = env_keep.refresh_obs()
        af, h_f = _act_batch(model, is_rec, obs_f, h_f, device)
        ak, h_k = _act_batch(model, is_rec, obs_k, h_k, device)
        obs_f = env_flip.step(af)
        obs_k = env_keep.step(ak)
        if t == 0:
            for e in range(episodes):
                kind, dec = env_flip.active_commands(e, 0)[runners[e]]
                if kind == "none" and dec == 0.0:
                    cleared_step1 += 1
    du_after_flip = [env_flip.player_positions_u(e, 0)[runners[e]] - u_at_flip_f[e] for e in range(episodes)]
    du_after_keep = [env_keep.player_positions_u(e, 0)[runners[e]] - u_at_flip_k[e] for e in range(episodes)]
    return {
        "immediate_clear_rate": cleared_step1 / episodes,
        "post_turnover_delta_u_m": float(np.mean(du_after_flip)),
        "kept_possession_delta_u_m": float(np.mean(du_after_keep)),
        "blind_run_reduction_m": float(np.mean(du_after_keep) - np.mean(du_after_flip)),
    }


def eval_sliders(model, is_rec, device, episodes: int, seed: int) -> dict[str, float]:
    # Sub-check A: def_line (away owns ball in midfield)
    env_h, env_l = _make_pair(episodes, seed + 500)
    obs_h, obs_l, h_h, h_l = _warmup(env_h, env_l, model, is_rec, device, steps=15)
    opp_carriers = [11 + _pick_slot_by_roles(env_h, e, 1, ("mid",), set()) for e in range(episodes)]
    for e in range(episodes):
        env_h.set_tactical_sliders(e, 0, 1.0, 0.5, 0.5, 0.5)
        env_l.set_tactical_sliders(e, 0, 0.0, 0.5, 0.5, 0.5)
    def_u_h, def_u_l = [], []
    for t in range(30):
        for e in range(episodes):
            env_h.force_ball_owner(e, opp_carriers[e])
            env_l.force_ball_owner(e, opp_carriers[e])
        obs_h = env_h.refresh_obs()
        obs_l = env_l.refresh_obs()
        ah, h_h = _act_batch(model, is_rec, obs_h, h_h, device)
        al, h_l = _act_batch(model, is_rec, obs_l, h_l, device)
        obs_h = env_h.step(ah)
        obs_l = env_l.step(al)
        if t >= 15:
            for e in range(episodes):
                roles = env_h.player_roles(e, 0)
                uh = env_h.player_positions_u(e, 0)
                ul = env_l.player_positions_u(e, 0)
                for s in range(1, 11):
                    if roles[s] in ("def", "mid"):
                        def_u_h.append(uh[s])
                        def_u_l.append(ul[s])

    # Sub-check B: attack_width (home owns ball in midfield)
    env_w, env_n = _make_pair(episodes, seed + 600)
    obs_w, obs_n, h_w, h_n = _warmup(env_w, env_n, model, is_rec, device, steps=15)
    home_carriers = [_pick_slot_by_roles(env_w, e, 0, ("def",), set()) for e in range(episodes)]
    for e in range(episodes):
        env_w.set_tactical_sliders(e, 0, 0.5, 0.5, 1.0, 0.5)
        env_n.set_tactical_sliders(e, 0, 0.5, 0.5, 0.0, 0.5)
    wid_w, wid_n = [], []
    for t in range(30):
        for e in range(episodes):
            env_w.force_ball_owner(e, home_carriers[e])
            env_n.force_ball_owner(e, home_carriers[e])
        obs_w = env_w.refresh_obs()
        obs_n = env_n.refresh_obs()
        aw, h_w = _act_batch(model, is_rec, obs_w, h_w, device)
        an, h_n = _act_batch(model, is_rec, obs_n, h_n, device)
        obs_w = env_w.step(aw)
        obs_n = env_n.step(an)
        if t >= 15:
            for e in range(episodes):
                roles = env_w.player_roles(e, 0)
                pw = env_w.player_positions_xz(e, 0)
                pn = env_n.player_positions_xz(e, 0)
                for s in range(1, 11):
                    if roles[s] in ("wing", "fwd", "mid") and s != home_carriers[e]:
                        wid_w.append(abs(pw[s][1]))
                        wid_n.append(abs(pn[s][1]))

    return {
        "def_line_high_u_m": float(np.mean(def_u_h)),
        "def_line_low_u_m": float(np.mean(def_u_l)),
        "def_line_shift_m": float(np.mean(def_u_h) - np.mean(def_u_l)),
        "width_wide_abs_v_m": float(np.mean(wid_w)),
        "width_narrow_abs_v_m": float(np.mean(wid_n)),
        "width_shift_m": float(np.mean(wid_w) - np.mean(wid_n)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate M4.1 command responsiveness")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    model, meta = load_actor_critic_checkpoint(args.checkpoint, device)
    model.eval()
    is_rec = bool(getattr(model, "is_recurrent", False))

    report = {
        "checkpoint": str(args.checkpoint),
        "arch": str(meta.get("arch", "attn_gru" if is_rec else "deepsets")),
        "episodes": args.episodes,
        "seed": args.seed,
        "run_in_behind": eval_run_in_behind(model, is_rec, device, args.episodes, args.seed),
        "drop_support": eval_drop_support(model, is_rec, device, args.episodes, args.seed),
        "press_target": eval_press_target(model, is_rec, device, args.episodes, args.seed),
        "call_for_pass": eval_call_for_pass(model, is_rec, device, args.episodes, args.seed),
        "turnover_autoclear": eval_turnover_autoclear(model, is_rec, device, args.episodes, args.seed),
        "tactical_sliders": eval_sliders(model, is_rec, device, args.episodes, args.seed),
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
