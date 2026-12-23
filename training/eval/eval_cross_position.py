#!/usr/bin/env python3
"""M3.2 Quantitative Cross-Position & Dynamic TeamBlock Anchor Verifier.

Two controlled experiments on 11v11:
  A) Live Mid-Match Plug-and-Play Role Switch (Fwd <-> Def vs No-Swap Control):
     Two matched `VecMatchEnv` instances start with identical seeds. At decision step
     `swap_step` (default 45 = 4.5s), in the `swapped` env only, a home `Fwd` slot and
     a home `Def` slot swap `(role, home_anchor)` WITHOUT teleporting. Over the next
     `horizon_after` (default 80 = 8.0s) steps we measure:
       - Fwd->Def: distance to NEW defensive TeamBlock anchor (start -> end, reduction)
                   and longitudinal delta_u vs no-swap control (causal drop-back).
       - Def->Fwd: distance to NEW attacking TeamBlock anchor (start -> end, reduction)
                   and longitudinal delta_u vs no-swap control (causal advance).
  B) All-6-Formations + Shuffled Roster + Attribute Jitter Robustness:
     Evaluates goals, W/D/L, shots/accuracy, passes, spacing, and mean TeamBlock anchor
     distance over `episodes` under full randomization vs fixed default formations.
"""

from __future__ import annotations

import argparse
import json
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


def run_role_switch_experiment(
    model: torch.nn.Module,
    is_rec: bool,
    device: torch.device,
    episodes: int,
    seed: int,
    swap_step: int = 45,
    after_steps: int = 80,
) -> dict[str, object]:
    kw = dict(
        num_envs=episodes,
        seed=seed,
        decision_interval=6,
        max_steps=swap_step + after_steps + 50,
        external_home=True,
        external_away=False,
        scenario="11v11",
        shaping_scale=0.0,
        team_spirit=1.0,
        randomize_positions=True,
        attr_jitter=0.05,
        mid_swap_prob=0.0,
        randomize_teams=True,
    )
    env_sw = fg.VecMatchEnv(**kw)
    env_ct = fg.VecMatchEnv(**kw)
    obs_sw = env_sw.reset()
    obs_ct = env_ct.reset()
    h_dim = int(model.actor_hidden_dim) if is_rec else 0
    h_sw = np.zeros((episodes, 22, h_dim), dtype=np.float32) if is_rec else None
    h_ct = np.zeros((episodes, 22, h_dim), dtype=np.float32) if is_rec else None

    for _ in range(swap_step):
        a_sw, h_sw = _act_batch(model, is_rec, obs_sw, h_sw, device)
        a_ct, h_ct = _act_batch(model, is_rec, obs_ct, h_ct, device)
        obs_sw = env_sw.step(a_sw)
        obs_ct = env_ct.step(a_ct)
        if h_sw is not None:
            d = obs_sw["dones"] == 1
            if d.any():
                h_sw[d] = 0.0
        if h_ct is not None:
            d = obs_ct["dones"] == 1
            if d.any():
                h_ct[d] = 0.0

    # Pair one Fwd (or Wing fallback) with one Def per env
    pairs: list[tuple[int, int] | None] = []
    f2d_dist0: list[float] = []
    d2f_dist0: list[float] = []
    f2d_u0_sw: list[float] = []
    f2d_u0_ct: list[float] = []
    d2f_u0_sw: list[float] = []
    d2f_u0_ct: list[float] = []

    for e in range(episodes):
        roles = env_sw.player_roles(e, 0)
        fwds = [s for s in range(1, 11) if roles[s] == "fwd"]
        if not fwds:
            fwds = [s for s in range(1, 11) if roles[s] == "wing"]
        defs = [s for s in range(1, 11) if roles[s] == "def"]
        if not fwds or not defs:
            pairs.append(None)
            continue
        f_s, d_s = fwds[0], defs[0]
        ok = env_sw.swap_roles(e, 0, f_s, d_s)
        if not ok:
            pairs.append(None)
            continue
        pairs.append((f_s, d_s))
        ad_sw = env_sw.player_anchor_distances(e, 0)
        pu_sw = env_sw.player_positions_u(e, 0)
        pu_ct = env_ct.player_positions_u(e, 0)
        f2d_dist0.append(ad_sw[f_s])
        d2f_dist0.append(ad_sw[d_s])
        f2d_u0_sw.append(pu_sw[f_s])
        f2d_u0_ct.append(pu_ct[f_s])
        d2f_u0_sw.append(pu_sw[d_s])
        d2f_u0_ct.append(pu_ct[d_s])

    # Refresh obs_sw post-swap? Note: next step will consume obs from step `swap_step`,
    # let's keep GRU running cleanly by updating ego role/anchor via a 0-effect peek?
    # Actually VecMatchEnv returns new obs on every step, so after 1 step it sees new role & anchor.
    done_sw = np.zeros(episodes, dtype=bool)
    done_ct = np.zeros(episodes, dtype=bool)
    for _ in range(after_steps):
        a_sw, h_sw = _act_batch(model, is_rec, obs_sw, h_sw, device)
        a_ct, h_ct = _act_batch(model, is_rec, obs_ct, h_ct, device)
        obs_sw = env_sw.step(a_sw)
        obs_ct = env_ct.step(a_ct)
        done_sw |= obs_sw["dones"] == 1
        done_ct |= obs_ct["dones"] == 1
        if h_sw is not None:
            d = obs_sw["dones"] == 1
            if d.any():
                h_sw[d] = 0.0
        if h_ct is not None:
            d = obs_ct["dones"] == 1
            if d.any():
                h_ct[d] = 0.0

    f2d_dist1, d2f_dist1 = [], []
    f2d_du_sw, f2d_du_ct = [], []
    d2f_du_sw, d2f_du_ct = [], []
    valid_idx = 0
    for e, pair in enumerate(pairs):
        if pair is None:
            continue
        f_s, d_s = pair
        if not done_sw[e] and not done_ct[e]:
            ad_sw = env_sw.player_anchor_distances(e, 0)
            pu_sw = env_sw.player_positions_u(e, 0)
            pu_ct = env_ct.player_positions_u(e, 0)
            f2d_dist1.append(ad_sw[f_s])
            d2f_dist1.append(ad_sw[d_s])
            f2d_du_sw.append(pu_sw[f_s] - f2d_u0_sw[valid_idx])
            f2d_du_ct.append(pu_ct[f_s] - f2d_u0_ct[valid_idx])
            d2f_du_sw.append(pu_sw[d_s] - d2f_u0_sw[valid_idx])
            d2f_du_ct.append(pu_ct[d_s] - d2f_u0_ct[valid_idx])
        valid_idx += 1

    def avg(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    f2d_d0, f2d_d1 = avg(f2d_dist0), avg(f2d_dist1)
    d2f_d0, d2f_d1 = avg(d2f_dist0), avg(d2f_dist1)
    return {
        "n_valid": len(f2d_dist1),
        "swap_step": swap_step,
        "after_steps": after_steps,
        "fwd_to_def": {
            "anchor_dist_start_m": round(f2d_d0, 2),
            "anchor_dist_end_m": round(f2d_d1, 2),
            "anchor_dist_reduction_m": round(f2d_d0 - f2d_d1, 2),
            "anchor_dist_reduction_pct": round((f2d_d0 - f2d_d1) / max(f2d_d0, 1e-3) * 100.0, 1),
            "delta_u_swapped_m": round(avg(f2d_du_sw), 2),
            "delta_u_control_m": round(avg(f2d_du_ct), 2),
            "causal_retreat_m": round(avg(f2d_du_sw) - avg(f2d_du_ct), 2),
        },
        "def_to_fwd": {
            "anchor_dist_start_m": round(d2f_d0, 2),
            "anchor_dist_end_m": round(d2f_d1, 2),
            "anchor_dist_reduction_m": round(d2f_d0 - d2f_d1, 2),
            "anchor_dist_reduction_pct": round((d2f_d0 - d2f_d1) / max(d2f_d0, 1e-3) * 100.0, 1),
            "delta_u_swapped_m": round(avg(d2f_du_sw), 2),
            "delta_u_control_m": round(avg(d2f_du_ct), 2),
            "causal_advance_m": round(avg(d2f_du_sw) - avg(d2f_du_ct), 2),
        },
    }


def run_formation_robustness(
    model: torch.nn.Module,
    is_rec: bool,
    device: torch.device,
    episodes: int,
    seed: int,
    randomized: bool,
    max_steps: int = 400,
) -> dict[str, object]:
    env = fg.VecMatchEnv(
        num_envs=episodes,
        seed=seed,
        decision_interval=6,
        max_steps=max_steps,
        external_home=True,
        external_away=False,
        scenario="11v11",
        shaping_scale=0.0,
        team_spirit=1.0,
        randomize_positions=randomized,
        attr_jitter=0.08 if randomized else 0.0,
        mid_swap_prob=0.0,
        randomize_teams=randomized,
    )
    obs = env.reset()
    h_dim = int(model.actor_hidden_dim) if is_rec else 0
    actor_h = np.zeros((episodes, 22, h_dim), dtype=np.float32) if is_rec else None

    finished = np.zeros(episodes, dtype=bool)
    scores = np.zeros((episodes, 2), dtype=np.int32)
    stats = np.zeros((episodes, 2, int(fg.TEAM_STATS_DIM)), dtype=np.int64)
    anchor_dists: list[float] = []
    spacings: list[float] = []

    for step_i in range(max_steps):
        if step_i % 10 == 0:
            for e in range(episodes):
                if finished[e]:
                    continue
                ads = env.player_anchor_distances(e, 0)[1:]
                anchor_dists.append(float(np.mean(ads)))
                gs = obs["global_state"][e, 0, :]
                coords = [
                    (float(gs[16 + s * 6 + 1]) * 52.5, float(gs[16 + s * 6 + 2]) * 34.0)
                    for s in range(1, 11)
                    if gs[16 + s * 6] > 0.5
                ]
                if len(coords) >= 2:
                    pts = np.asarray(coords, dtype=np.float32)
                    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1))
                    spacings.append(float(d[np.triu_indices(len(coords), 1)].mean()))
        acts, actor_h = _act_batch(model, is_rec, obs, actor_h, device)
        out = env.step(acts)
        active = ~finished
        stats[active] += out["stats_delta"][active]
        newly_done = (out["dones"] == 1) & (~finished)
        if newly_done.any():
            scores[newly_done] = out["scores"][newly_done]
            finished |= newly_done
        if actor_h is not None:
            d_all = out["dones"] == 1
            if d_all.any():
                actor_h[d_all] = 0.0
        obs = out
        if finished.all():
            break

    if (~finished).any():
        for e in np.nonzero(~finished)[0]:
            scores[e] = env.env_score(int(e))

    names = list(fg.TEAM_STAT_NAMES)
    idx = {k: i for i, k in enumerate(names)}
    hs = stats[:, 0, :].mean(axis=0)
    shots = float(hs[idx["shots"]])
    sot = float(hs[idx["shots_on_target"]])
    return {
        "randomized": randomized,
        "episodes": episodes,
        "goals_per_ep": [round(float(scores[:, 0].mean()), 3), round(float(scores[:, 1].mean()), 3)],
        "win_draw_loss_pct": [
            round(float((scores[:, 0] > scores[:, 1]).mean()) * 100.0, 1),
            round(float((scores[:, 0] == scores[:, 1]).mean()) * 100.0, 1),
            round(float((scores[:, 0] < scores[:, 1]).mean()) * 100.0, 1),
        ],
        "shots_per_ep": round(shots, 2),
        "shot_accuracy_pct": round(sot / shots * 100.0, 1) if shots > 0 else 0.0,
        "passes_per_ep": round(float(hs[idx["passes"]]), 2),
        "spacing_m": round(float(np.mean(spacings)) if spacings else 0.0, 2),
        "mean_anchor_dist_m": round(float(np.mean(anchor_dists)) if anchor_dists else 0.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate M3.2 cross-position & anchor generalization")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--swap-step", type=int, default=45)
    ap.add_argument("--after-steps", type=int, default=80)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    model, meta = load_actor_critic_checkpoint(args.ckpt, device)
    model.eval()
    is_rec = bool(getattr(model, "is_recurrent", False))

    sw = run_role_switch_experiment(
        model, is_rec, device, args.episodes, args.seed, args.swap_step, args.after_steps
    )
    rob_rand = run_formation_robustness(model, is_rec, device, args.episodes, args.seed + 101, True)
    rob_std = run_formation_robustness(model, is_rec, device, args.episodes, args.seed + 101, False)

    report = {
        "ckpt": args.ckpt,
        "arch": meta.get("arch", "deepsets"),
        "role_switch": sw,
        "robustness_randomized": rob_rand,
        "robustness_standard": rob_std,
    }
    print(f"=== M3.2 CROSS-POSITION AUDIT: {args.ckpt} (arch={report['arch']}) ===")
    f2d = sw["fwd_to_def"]
    d2f = sw["def_to_fwd"]
    print(
        f"  [A] Role Switch (n={sw['n_valid']}, +{sw['after_steps']} steps):\n"
        f"      Fwd->Def: anchor_dist {f2d['anchor_dist_start_m']:.2f}m -> {f2d['anchor_dist_end_m']:.2f}m "
        f"(reduction {f2d['anchor_dist_reduction_m']:+.2f}m / {f2d['anchor_dist_reduction_pct']:+.1f}%) | "
        f"du swap={f2d['delta_u_swapped_m']:+.2f}m vs ctrl={f2d['delta_u_control_m']:+.2f}m "
        f"(causal_retreat={f2d['causal_retreat_m']:+.2f}m)\n"
        f"      Def->Fwd: anchor_dist {d2f['anchor_dist_start_m']:.2f}m -> {d2f['anchor_dist_end_m']:.2f}m "
        f"(reduction {d2f['anchor_dist_reduction_m']:+.2f}m / {d2f['anchor_dist_reduction_pct']:+.1f}%) | "
        f"du swap={d2f['delta_u_swapped_m']:+.2f}m vs ctrl={d2f['delta_u_control_m']:+.2f}m "
        f"(causal_advance={d2f['causal_advance_m']:+.2f}m)"
    )
    print(
        f"  [B] Robustness (11v11 vs scripted, {args.episodes} eps):\n"
        f"      Standard   : goals={rob_std['goals_per_ep']} W/D/L={rob_std['win_draw_loss_pct']} "
        f"shots={rob_std['shots_per_ep']} ({rob_std['shot_accuracy_pct']}%) "
        f"passes={rob_std['passes_per_ep']} spacing={rob_std['spacing_m']}m "
        f"anchor_dist={rob_std['mean_anchor_dist_m']}m\n"
        f"      Randomized : goals={rob_rand['goals_per_ep']} W/D/L={rob_rand['win_draw_loss_pct']} "
        f"shots={rob_rand['shots_per_ep']} ({rob_rand['shot_accuracy_pct']}%) "
        f"passes={rob_rand['passes_per_ep']} spacing={rob_rand['spacing_m']}m "
        f"anchor_dist={rob_rand['mean_anchor_dist_m']}m"
    )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Saved JSON : {out}")


if __name__ == "__main__":
    main()
