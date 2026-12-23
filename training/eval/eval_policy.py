"""Deterministic policy evaluation & behavioral audit for trained MAPPO checkpoints.

Audit metrics are extracted from `obs_v1` global_state + per-step `stats_delta`
without extra instrumentation inside the policy loop:
- goals / shots / shots_on_target / pass breakdown (completed, through, long, back)
- spatial structure: mean pairwise spacing, ball-chasing crowd count (home outfield
  within 6 m of ball excluding owner), share of steps with >=2 chasers
- possession structure: home possession share, own-half share of home possession
  (anti backfield-farming), forward-progress completed passes
- off-ball forward runs (>= 4 m advance within 1.5 s while team owns and off-ball)
- attract-then-pass: passes attempted while an opponent is within 4.5 m of the
  ball carrier (attempts and completions)
- optional `.kbrep` sample + deterministic headless replay verification
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import football_gym as fg
import numpy as np
import torch

TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_ROOT.parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from algo.mappo import _idle_actions
from models import load_actor_critic_checkpoint

ACTION_NAMES = [
    "Move/Dribble",
    "ShortPass",
    "ThroughPass",
    "LongPass",
    "Shot",
    "PressTackle",
    "SlideTackle",
    "Contain",
]

GS_OWN11 = 16
GS_STRIDE = 6
GS_OPP11 = GS_OWN11 + 11 * GS_STRIDE
TEAM_STATS_DIM = int(fg.TEAM_STATS_DIM)
STAT_NAMES = list(fg.TEAM_STAT_NAMES)
STAT_IDX = {name: i for i, name in enumerate(STAT_NAMES)}


def run_eval(args: argparse.Namespace) -> dict[str, object]:
    if args.scripted:
        model = None
        is_recurrent = False
        meta = {"update": 0}
        ext_home = False
        ext_away = False
    else:
        device = torch.device(
            args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        model, meta = load_actor_critic_checkpoint(args.ckpt, device)
        is_recurrent = bool(getattr(model, "is_recurrent", False))
        model.eval()
        ext_home = True
        ext_away = not args.vs_scripted
    n = args.episodes
    actor_h = (
        np.zeros((n, 22, int(model.actor_hidden_dim)), dtype=np.float32)
        if (model is not None and is_recurrent)
        else None
    )
    env = fg.VecMatchEnv(
        num_envs=n,
        seed=args.seed,
        decision_interval=6,
        max_steps=args.max_steps,
        external_home=ext_home,
        external_away=ext_away,
        scenario=args.scenario,
        shaping_scale=0.0,
        team_spirit=1.0,
    )
    obs = env.reset()
    rec_path = Path(args.save_kbrep) if args.save_kbrep else None
    saved_rec = False
    rec_score: tuple[int, int] | None = None
    if rec_path is not None:
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        env.start_recording(0, int(meta.get("update", 0)))

    finished = np.zeros(n, dtype=bool)
    final_scores = np.zeros((n, 2), dtype=np.int32)
    action_counts = np.zeros(8, dtype=np.int64)

    # per-episode accumulators (reset after each done episode)
    ep_spacing_sum = np.zeros(n, dtype=np.float64)
    ep_spacing_cnt = np.zeros(n, dtype=np.int64)
    ep_chasers_sum = np.zeros(n, dtype=np.float64)
    ep_steps = np.zeros(n, dtype=np.int64)
    ep_crowd_steps = np.zeros(n, dtype=np.int64)
    ep_own_steps = np.zeros(n, dtype=np.int64)
    ep_ownhalf_steps = np.zeros(n, dtype=np.int64)
    ep_forward_runs = np.zeros(n, dtype=np.int64)
    ep_passes_forward = np.zeros(n, dtype=np.int64)
    ep_passes_under_pressure = np.zeros(n, dtype=np.int64)
    ep_pass_att_under_pressure = np.zeros(n, dtype=np.int64)
    ep_stats = np.zeros((n, 2, TEAM_STATS_DIM), dtype=np.int64)

    # cross-step trackers
    run_base_u = np.zeros((n, 11), dtype=np.float64)
    run_age = np.zeros((n, 11), dtype=np.int32)
    run_cd = np.zeros((n, 11), dtype=np.int32)
    pend_active = np.zeros(n, dtype=bool)
    pend_start_u = np.zeros(n, dtype=np.float64)
    pend_pressure = np.zeros(n, dtype=bool)
    pend_age = np.zeros(n, dtype=np.int32)
    pressure_flags = np.zeros(n, dtype=bool)
    ball_u_pre = np.zeros(n, dtype=np.float64)

    # aggregate totals over finished episodes
    agg_scores = np.zeros((n, 2), dtype=np.int64)
    agg_stats = np.zeros((n, 2, TEAM_STATS_DIM), dtype=np.int64)
    agg_spacing = np.zeros(n)
    agg_chasers = np.zeros(n)
    agg_crowd_ratio = np.zeros(n)
    agg_own_ratio = np.zeros(n)
    agg_ownhalf_ratio = np.zeros(n)
    agg_forward_runs = np.zeros(n)
    agg_passes_forward = np.zeros(n)
    agg_passes_under_pressure = np.zeros(n)
    agg_pass_att_under_pressure = np.zeros(n)
    agg_ep_len = np.zeros(n)

    def finalize(i: int) -> None:
        agg_scores[i] = final_scores[i]
        agg_stats[i] = ep_stats[i]
        agg_spacing[i] = ep_spacing_sum[i] / max(ep_spacing_cnt[i], 1)
        agg_chasers[i] = ep_chasers_sum[i] / max(ep_steps[i], 1)
        agg_crowd_ratio[i] = ep_crowd_steps[i] / max(ep_steps[i], 1)
        agg_own_ratio[i] = ep_own_steps[i] / max(ep_steps[i], 1)
        agg_ownhalf_ratio[i] = ep_ownhalf_steps[i] / max(ep_own_steps[i], 1)
        agg_forward_runs[i] = ep_forward_runs[i]
        agg_passes_forward[i] = ep_passes_forward[i]
        agg_passes_under_pressure[i] = ep_passes_under_pressure[i]
        agg_pass_att_under_pressure[i] = ep_pass_att_under_pressure[i]
        agg_ep_len[i] = ep_steps[i]
        # reset accumulators for the next episode in this slot
        ep_spacing_sum[i] = 0.0
        ep_spacing_cnt[i] = 0
        ep_chasers_sum[i] = 0.0
        ep_crowd_steps[i] = 0
        ep_own_steps[i] = 0
        ep_ownhalf_steps[i] = 0
        ep_forward_runs[i] = 0
        ep_passes_forward[i] = 0
        ep_passes_under_pressure[i] = 0
        ep_pass_att_under_pressure[i] = 0
        ep_stats[i] = 0
        ep_steps[i] = 0
        run_base_u[i] = 0.0
        run_age[i] = 0
        run_cd[i] = 0
        pend_active[i] = False
        pend_age[i] = 0

    with torch.no_grad():
        for _step_i in range(args.max_steps):
            # ---------- spatial / behavioral snapshot BEFORE action ----------
            gs = obs["global_state"][:, 0, :]  # [N, 148] home-team view
            ball_u = gs[:, 0] * 52.5
            ball_v = gs[:, 2] * 34.0
            owner_sign = gs[:, 9]

            own = gs[:, GS_OWN11 : GS_OWN11 + 11 * GS_STRIDE].reshape(n, 11, GS_STRIDE)
            opp = gs[:, GS_OPP11 : GS_OPP11 + 11 * GS_STRIDE].reshape(n, 11, GS_STRIDE)
            own_act = own[:, :, 0] > 0.5
            own_u = own[:, :, 1] * 52.5
            own_v = own[:, :, 2] * 34.0
            own_is_owner = own[:, :, 5] > 0.5
            opp_act = opp[:, :, 0] > 0.5
            opp_u = opp[:, :, 1] * 52.5
            opp_v = opp[:, :, 2] * 34.0
            outfield_mask = own_act.copy()
            outfield_mask[:, 0] = False  # exclude GK
            home_owns = (owner_sign > 0.5) & own_is_owner.any(axis=1)
            owner_slot = own_is_owner.argmax(axis=1)
            active_idx = np.nonzero(~finished)[0]

            for e in active_idx:
                slots = np.nonzero(outfield_mask[e])[0]
                ep_steps[e] += 1
                if len(slots) >= 2:
                    us = own_u[e, slots]
                    vs = own_v[e, slots]
                    du = us[:, None] - us[None, :]
                    dv = vs[:, None] - vs[None, :]
                    dist = np.sqrt(du * du + dv * dv)
                    ep_spacing_sum[e] += dist[np.triu_indices(len(slots), 1)].mean()
                    ep_spacing_cnt[e] += 1
                chasers = 0
                for s in slots:
                    if own_is_owner[e, s]:
                        continue
                    d = ((own_u[e, s] - ball_u[e]) ** 2 + (own_v[e, s] - ball_v[e]) ** 2) ** 0.5
                    if d < 6.0:
                        chasers += 1
                ep_chasers_sum[e] += chasers
                if chasers >= 2:
                    ep_crowd_steps[e] += 1
                if home_owns[e]:
                    ep_own_steps[e] += 1
                    if ball_u[e] < 0.0:
                        ep_ownhalf_steps[e] += 1
                for s in range(1, 11):
                    if not own_act[e, s]:
                        continue
                    if run_cd[e, s] > 0:
                        run_cd[e, s] -= 1
                    if home_owns[e] and not own_is_owner[e, s]:
                        run_age[e, s] += 1
                        adv = own_u[e, s] - run_base_u[e, s]
                        if adv >= 4.0 and own_u[e, s] > 8.0:
                            if run_cd[e, s] == 0:
                                ep_forward_runs[e] += 1
                                run_cd[e, s] = 12
                            run_base_u[e, s] = own_u[e, s]
                            run_age[e, s] = 0
                        elif run_age[e, s] > 15:
                            run_base_u[e, s] = own_u[e, s]
                            run_age[e, s] = 0
                    else:
                        run_base_u[e, s] = own_u[e, s]
                        run_age[e, s] = 0
                pressure = False
                if home_owns[e]:
                    opp_slots = np.nonzero(opp_act[e])[0]
                    if len(opp_slots) > 0:
                        os_ = owner_slot[e]
                        dmin = np.sqrt(
                            (opp_u[e, opp_slots] - own_u[e, os_]) ** 2
                            + (opp_v[e, opp_slots] - own_v[e, os_]) ** 2
                        ).min()
                        pressure = bool(dmin < 4.5)
                if pend_active[e]:
                    pend_age[e] += 1
                    if pend_age[e] > 25:
                        pend_active[e] = False
                pressure_flags[e] = pressure
                ball_u_pre[e] = ball_u[e]

            # ---------- policy action ----------
            acts = _idle_actions(n)
            ns, ps = np.nonzero(obs["active_mask"]) if model is not None else ([], [])
            if model is not None and len(ns) > 0:
                ego_t = torch.from_numpy(obs["obs"][ns, ps]).to(device)
                ent_t = torch.from_numpy(obs["entities"][ns, ps]).to(device)
                em_t = torch.from_numpy(obs["entity_mask"][ns, ps]).to(device)
                am_t = torch.from_numpy(obs["action_mask"][ns, ps]).to(device)
                if is_recurrent and actor_h is not None:
                    h_in = torch.from_numpy(actor_h[ns, ps]).to(device)
                    act_t, _, h_out = model.actor.sample_and_logprob(
                        ego_t, ent_t, em_t, am_t, h=h_in, deterministic=True
                    )
                    actor_h[ns, ps] = h_out.cpu().numpy()
                else:
                    act_t, _ = model.actor.sample_and_logprob(
                        ego_t, ent_t, em_t, am_t, deterministic=True
                    )
                act_np = act_t.cpu().numpy()
                acts[ns, ps] = act_np
                home_mask = (ps < 11) & (~finished[ns])
                if home_mask.any():
                    kinds = act_np[home_mask, 0]
                    for k in range(8):
                        action_counts[k] += int((kinds == k).sum())

            out = env.step(acts)
            d_stats = out["stats_delta"]  # [N, 2, 12]
            gs_post = out["global_state"][:, 0, :]
            ball_u_post = gs_post[:, 0] * 52.5

            # ---------- post-step stats accumulation ----------
            for e in active_idx:
                ep_stats[e, 0] += d_stats[e, 0]
                ep_stats[e, 1] += d_stats[e, 1]
                new_att = int(d_stats[e, 0, STAT_IDX["passes"]])
                new_comp = int(d_stats[e, 0, STAT_IDX["passes_completed"]])
                if new_att > 0:
                    pend_active[e] = True
                    pend_start_u[e] = ball_u_pre[e]
                    pend_pressure[e] = bool(pressure_flags[e])
                    pend_age[e] = 0
                    if pressure_flags[e]:
                        ep_pass_att_under_pressure[e] += 1
                if new_comp > 0:
                    if pend_active[e]:
                        if ball_u_post[e] - pend_start_u[e] > 2.0:
                            ep_passes_forward[e] += 1
                        if pend_pressure[e]:
                            ep_passes_under_pressure[e] += 1
                        pend_active[e] = False
                    elif ball_u_post[e] - ball_u_pre[e] > 2.0:
                        ep_passes_forward[e] += 1

            newly_done = (out["dones"] == 1) & (~finished)
            if actor_h is not None:
                d_all = out["dones"] == 1
                if d_all.any():
                    actor_h[d_all] = 0.0
            if rec_path is not None and newly_done[0] and not saved_rec:
                rec_score = (int(out["scores"][0][0]), int(out["scores"][0][1]))
                env.save_recording(0, str(rec_path))
                saved_rec = True
            if newly_done.any():
                final_scores[newly_done] = out["scores"][newly_done]
                for e in np.nonzero(newly_done)[0]:
                    finalize(int(e))
                finished |= newly_done
            obs = out
            if finished.all():
                break

    if (~finished).any():
        for i in np.nonzero(~finished)[0]:
            final_scores[i] = env.env_score(int(i))
            finalize(int(i))
    if rec_path is not None and not saved_rec:
        rec_score = (int(final_scores[0][0]), int(final_scores[0][1]))
        env.save_recording(0, str(rec_path))

    # ---------------- aggregate report ----------------
    total_goals = agg_scores.sum(axis=0).astype(np.float64) / n
    wins = float((agg_scores[:, 0] > agg_scores[:, 1]).mean())
    draws = float((agg_scores[:, 0] == agg_scores[:, 1]).mean())
    losses = float((agg_scores[:, 0] < agg_scores[:, 1]).mean())
    stats_ep = agg_stats.mean(axis=0)  # [2, 12]
    hs = {name: float(stats_ep[0, i]) for i, name in enumerate(STAT_NAMES)}
    as_ = {name: float(stats_ep[1, i]) for i, name in enumerate(STAT_NAMES)}
    att = hs["passes"]
    comp = hs["passes_completed"]
    shots = hs["shots"]
    sot = hs["shots_on_target"]
    home_goals = float(total_goals[0])
    metrics = {
        "episodes": n,
        "scenario": args.scenario,
        "mode": "scripted_baseline" if args.scripted else ("vs_scripted" if args.vs_scripted else "self_play"),
        "goals_per_ep": [round(float(total_goals[0]), 4), round(float(total_goals[1]), 4)],
        "win_draw_loss_pct": [round(wins * 100, 2), round(draws * 100, 2), round(losses * 100, 2)],
        "spacing_m": round(float(agg_spacing.mean()), 3),
        "ball_chasers_mean": round(float(agg_chasers.mean()), 3),
        "crowd_step_pct": round(float(agg_crowd_ratio.mean()) * 100, 2),
        "possession_share_pct": round(float(agg_own_ratio.mean()) * 100, 2),
        "own_half_possession_share_pct": round(float(agg_ownhalf_ratio.mean()) * 100, 2),
        "forward_runs_per_ep": round(float(agg_forward_runs.mean()), 3),
        "passes_att_per_ep": round(att, 3),
        "passes_completed_per_ep": round(comp, 3),
        # stats.passes_completed 同时包含门将/定位球发球成功，可能高于运动战传球次数；
        # 这里以上限 100% 报告运动战传球成功率（原始次数见上两项）。
        "pass_completion_pct": round(min(comp, att) / att * 100, 2) if att > 0 else 0.0,
        "passes_forward_per_ep": round(float(agg_passes_forward.mean()), 3),
        "passes_under_pressure_att_per_ep": round(
            float(agg_pass_att_under_pressure.mean()), 3
        ),
        "passes_under_pressure_completed_per_ep": round(
            float(agg_passes_under_pressure.mean()), 3
        ),
        "through_passes_per_ep": round(hs["through_passes"], 3),
        "long_passes_per_ep": round(hs["long_passes"], 3),
        "back_passes_per_ep": round(hs["back_passes"], 3),
        "shots_per_ep": round(shots, 3),
        "shots_on_target_per_ep": round(sot, 3),
        "shot_accuracy_pct": round(sot / shots * 100, 2) if shots > 0 else 0.0,
        "goal_per_shot_pct": round(home_goals / shots * 100, 2) if shots > 0 else 0.0,
        "tackles_per_ep": round(hs["tackles"], 3),
        "ep_len_steps_mean": round(float(agg_ep_len.mean()), 1),
        "away": {
            "goals_per_ep": round(float(total_goals[1]), 4),
            "shots_per_ep": round(as_["shots"], 3),
            "shots_on_target_per_ep": round(as_["shots_on_target"], 3),
            "passes_att_per_ep": round(as_["passes"], 3),
            "passes_completed_per_ep": round(as_["passes_completed"], 3),
            "tackles_per_ep": round(as_["tackles"], 3),
        },
    }

    tot_act = max(int(action_counts.sum()), 1)
    action_dist = {
        ACTION_NAMES[k]: round(float(action_counts[k]) * 100.0 / tot_act, 2) for k in range(8)
    }
    metrics["action_distribution_pct"] = action_dist

    label = "scripted" if args.scripted else args.ckpt
    print(f"=== EVAL {label} ({args.scenario} {metrics['mode']}, {n} eps, seed={args.seed}) ===")
    print(f"  Goals/ep : {total_goals[0]:.3f} - {total_goals[1]:.3f}")
    print(f"  W/D/L    : {wins*100:.1f}% / {draws*100:.1f}% / {losses*100:.1f}%")
    print(
        f"  Spacing  : {metrics['spacing_m']:.2f} m | ball-chasers(<6m)={metrics['ball_chasers_mean']:.2f}"
        f" | crowd_steps={metrics['crowd_step_pct']:.1f}%"
    )
    print(
        f"  Possess  : home {metrics['possession_share_pct']:.1f}%"
        f" (own-half share {metrics['own_half_possession_share_pct']:.1f}%)"
        f" | forward-runs/ep={metrics['forward_runs_per_ep']:.2f}"
    )
    print(
        f"  Passes/ep: att={att:.2f} comp={comp:.2f} ({metrics['pass_completion_pct']:.1f}%)"
        f" | forward={metrics['passes_forward_per_ep']:.2f}"
        f" under-pressure={metrics['passes_under_pressure_completed_per_ep']:.2f}"
        f" | through={hs['through_passes']:.2f} long={hs['long_passes']:.2f} back={hs['back_passes']:.2f}"
    )
    print(
        f"  Shots/ep : {shots:.2f} (on-target {sot:.2f}, {metrics['shot_accuracy_pct']:.1f}%)"
        f" | goal/shot={metrics['goal_per_shot_pct']:.1f}% | tackles/ep={hs['tackles']:.2f}"
        f" | ep_len={metrics['ep_len_steps_mean']:.1f} steps"
    )
    print("  Actions  : " + " | ".join(f"{k}={v:.1f}%" for k, v in action_dist.items()))

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  AuditJSON: {jp}")

    if rec_path is not None:
        proc = subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "-p",
                "kidbox-soccer",
                "--",
                "--headless",
                "0",
                "--replay",
                str(rec_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        replay_out = proc.stdout.strip()
        metrics["replay_output"] = replay_out
        metrics["replay_episode0_score"] = list(rec_score) if rec_score is not None else None
        m = re.search(r"比分\s*(\d+)-(\d+)", replay_out)
        if m and rec_score is not None:
            replay_score = (int(m.group(1)), int(m.group(2)))
            metrics["replay_score"] = list(replay_score)
            metrics["replay_consistent"] = replay_score == rec_score
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print(
            f"  Replay   : {replay_out}"
            + (
                f"\n  ReplayOK : episode0={rec_score} vs replay={metrics.get('replay_score')} "
                f"consistent={metrics.get('replay_consistent')}"
                if rec_score is not None
                else ""
            )
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate & audit trained MAPPO checkpoint")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--scripted", action="store_true", help="Audit scripted AI baseline instead of a checkpoint")
    parser.add_argument("--scenario", type=str, default="3v3")
    parser.add_argument("--vs-scripted", action="store_true")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=77777)
    parser.add_argument("--save-kbrep", type=str, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    if not args.scripted and not args.ckpt:
        parser.error("--ckpt is required unless --scripted is set")
    run_eval(args)


if __name__ == "__main__":
    main()
