#!/usr/bin/env python3
"""M3.3 Ad-Hoc Cross-Play & Elo Leaderboard Verifier.

Compares a trained checkpoint under 3 teammate compositions against `scripted_pro` on 11v11:
  1. Homogeneous (100% Learner)
  2. Cross-Play w/ Unfamiliar/Historical Teammates (50% Learner + 50% `--partner-ckpt`)
  3. Cross-Play w/ `scripted_ai` Teammates (50% Learner + 50% scripted_ai)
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
from league import LeaguePool
from models import load_actor_critic_checkpoint


def run_condition(
    label: str,
    model: torch.nn.Module,
    partner_model: torch.nn.Module | None,
    mode: str,  # "homo" | "hist_mix" | "scripted_mix"
    device: torch.device,
    episodes: int,
    max_steps: int,
    seed: int,
    difficulty: str = "professional",
) -> dict[str, object]:
    is_rec = bool(getattr(model, "is_recurrent", False))
    p_rec = bool(getattr(partner_model, "is_recurrent", False)) if partner_model is not None else False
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
    )
    learner_slots = np.zeros((episodes, 22), dtype=bool)
    partner_slots = np.zeros((episodes, 22), dtype=bool)
    for e in range(episodes):
        env.set_env_difficulty(e, difficulty)
        mask = [False] * 22
        if mode == "homo":
            for s in range(1, 11):
                mask[s] = True
                learner_slots[e, s] = True
        elif mode == "hist_mix":
            for s in range(1, 11):
                mask[s] = True
                if s % 2 == 0:
                    partner_slots[e, s] = True
                else:
                    learner_slots[e, s] = True
        elif mode == "scripted_mix":
            for s in range(1, 11):
                if s % 2 == 0:
                    mask[s] = False  # scripted teammate
                else:
                    mask[s] = True
                    learner_slots[e, s] = True
        env.set_env_external_mask(e, mask)

    obs = env.reset()
    h_l = np.zeros((episodes, 22, int(model.actor_hidden_dim)), dtype=np.float32) if is_rec else None
    h_p = (
        np.zeros((episodes, 22, int(partner_model.actor_hidden_dim)), dtype=np.float32)
        if (partner_model is not None and p_rec)
        else None
    )
    finished = np.zeros(episodes, dtype=bool)
    scores = np.zeros((episodes, 2), dtype=np.int32)
    stats = np.zeros((episodes, 2, int(fg.TEAM_STATS_DIM)), dtype=np.int64)
    own_steps = 0
    tot_steps = 0

    with torch.no_grad():
        for _ in range(max_steps):
            alive = ~finished
            tot_steps += int(alive.sum())
            own_steps += int(((obs["global_state"][:, 0, 9] > 0.5) & alive).sum())
            active = obs["active_mask"] != 0
            acts = _idle_actions(episodes)

            ns_l, ps_l = np.nonzero(active & learner_slots)
            if len(ns_l) > 0:
                ego_t = torch.from_numpy(obs["obs"][ns_l, ps_l]).to(device)
                ent_t = torch.from_numpy(obs["entities"][ns_l, ps_l]).to(device)
                em_t = torch.from_numpy(obs["entity_mask"][ns_l, ps_l]).to(device)
                am_t = torch.from_numpy(obs["action_mask"][ns_l, ps_l]).to(device)
                if is_rec and h_l is not None:
                    h_in = torch.from_numpy(h_l[ns_l, ps_l]).to(device)
                    a_t, _, h_out = model.actor.sample_and_logprob(
                        ego_t, ent_t, em_t, am_t, h=h_in, deterministic=True
                    )
                    h_l[ns_l, ps_l] = h_out.cpu().numpy()
                else:
                    a_t, _ = model.actor.sample_and_logprob(
                        ego_t, ent_t, em_t, am_t, deterministic=True
                    )
                acts[ns_l, ps_l] = a_t.cpu().numpy()

            if partner_model is not None:
                ns_p, ps_p = np.nonzero(active & partner_slots)
                if len(ns_p) > 0:
                    ego_t = torch.from_numpy(obs["obs"][ns_p, ps_p]).to(device)
                    ent_t = torch.from_numpy(obs["entities"][ns_p, ps_p]).to(device)
                    em_t = torch.from_numpy(obs["entity_mask"][ns_p, ps_p]).to(device)
                    am_t = torch.from_numpy(obs["action_mask"][ns_p, ps_p]).to(device)
                    if p_rec and h_p is not None:
                        h_in = torch.from_numpy(h_p[ns_p, ps_p]).to(device)
                        a_t, _, h_out = partner_model.actor.sample_and_logprob(
                            ego_t, ent_t, em_t, am_t, h=h_in, deterministic=True
                        )
                        h_p[ns_p, ps_p] = h_out.cpu().numpy()
                    else:
                        a_t, _ = partner_model.actor.sample_and_logprob(
                            ego_t, ent_t, em_t, am_t, deterministic=True
                        )
                    acts[ns_p, ps_p] = a_t.cpu().numpy()

            out = env.step(acts)
            stats[alive] += out["stats_delta"][alive]
            newly = (out["dones"] == 1) & (~finished)
            if newly.any():
                scores[newly] = out["scores"][newly]
                finished |= newly
            d_all = out["dones"] == 1
            if d_all.any():
                if h_l is not None:
                    h_l[d_all] = 0.0
                if h_p is not None:
                    h_p[d_all] = 0.0
            obs = out
            if finished.all():
                break

    if (~finished).any():
        for e in np.nonzero(~finished)[0]:
            scores[e] = env.env_score(int(e))

    idx = {nm: i for i, nm in enumerate(list(fg.TEAM_STAT_NAMES))}
    hs = stats[:, 0, :].mean(axis=0)
    att = float(hs[idx["passes"]])
    comp = float(hs[idx["passes_completed"]])
    shots = float(hs[idx["shots"]])
    sot = float(hs[idx["shots_on_target"]])
    wdl = [
        round(float((scores[:, 0] > scores[:, 1]).mean()) * 100.0, 1),
        round(float((scores[:, 0] == scores[:, 1]).mean()) * 100.0, 1),
        round(float((scores[:, 0] < scores[:, 1]).mean()) * 100.0, 1),
    ]
    res = {
        "label": label,
        "mode": mode,
        "episodes": episodes,
        "goals_per_ep": [round(float(scores[:, 0].mean()), 3), round(float(scores[:, 1].mean()), 3)],
        "win_draw_loss_pct": wdl,
        "non_loss_pct": round(wdl[0] + wdl[1], 1),
        "shots_per_ep": round(shots, 2),
        "shot_accuracy_pct": round(sot / shots * 100.0, 1) if shots > 0 else 0.0,
        "passes_att_per_ep": round(att, 2),
        "passes_comp_per_ep": round(comp, 2),
        "pass_completion_pct": round(min(comp, att) / att * 100.0, 1) if att > 0 else 0.0,
        "possession_share_pct": round(own_steps / max(tot_steps, 1) * 100.0, 1),
    }
    print(
        f"  {label:22s}: goals={res['goals_per_ep'][0]:.3f}-{res['goals_per_ep'][1]:.3f} "
        f"W/D/L={wdl} shots={res['shots_per_ep']:.2f} ({res['shot_accuracy_pct']:.1f}%) "
        f"passes={att:.2f}/{comp:.2f} ({res['pass_completion_pct']:.1f}%) "
        f"poss={res['possession_share_pct']:.1f}%"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate M3.3 Ad-Hoc Cross-Play & Elo leaderboard")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--partner-ckpt", type=str, default=None)
    ap.add_argument("--pool-json", type=str, default=None)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    model, meta = load_actor_critic_checkpoint(args.ckpt, device)
    model.eval()
    partner_model = None
    if args.partner_ckpt and Path(args.partner_ckpt).is_file():
        partner_model, _ = load_actor_critic_checkpoint(args.partner_ckpt, device)
        partner_model.eval()

    print(f"=== M3.3 CROSS-PLAY AUDIT: {args.ckpt} (vs scripted_pro, {args.episodes} eps) ===")
    results = [
        run_condition("Homogeneous (100%)", model, None, "homo", device, args.episodes, args.max_steps, args.seed),
    ]
    if partner_model is not None:
        results.append(
            run_condition(
                "Hist Mix (50/50)",
                model,
                partner_model,
                "hist_mix",
                device,
                args.episodes,
                args.max_steps,
                args.seed,
            )
        )
    results.append(
        run_condition(
            "Scripted Mix (50/50)",
            model,
            None,
            "scripted_mix",
            device,
            args.episodes,
            args.max_steps,
            args.seed,
        )
    )

    pool_summary = None
    if args.pool_json and Path(args.pool_json).is_file():
        pool = LeaguePool.load(args.pool_json)
        pool_summary = pool.to_dict()
        print(f"  [Elo Ladder] learner_elo={pool.learner_elo:.1f} (best={pool.best_elo:.1f})")
        for e in pool.leaderboard():
            print(
                f"    {e.id:24s} kind={e.kind:10s} style={e.style:10s} "
                f"elo={e.elo:6.1f} W/D/L={e.wins}/{e.draws}/{e.losses} ema={e.win_rate_ema:.2f}"
            )

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "ckpt": args.ckpt,
                    "arch": meta.get("arch", "deepsets"),
                    "conditions": results,
                    "pool": pool_summary,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"  Saved JSON: {out}")


if __name__ == "__main__":
    main()
