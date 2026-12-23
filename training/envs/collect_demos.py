"""Collect heuristic demonstrations (high-level SemanticAction bytes) for BC warm-start.

Why: in 2v1/3v3 against the strong scripted goalkeeper, cold-start PPO (even with PBRS+xG
shaping) collapses into degenerate local optima (blind long balls / contain drift) because
sustained dribble-into-box-then-shoot trajectories are almost never sampled. We therefore
bootstrap the shared actor by supervised imitation of a compact semantic-level teacher
(only sees the same home-team `global_state` view), then fine-tune with MAPPO.

The teacher emits only legal SemanticAction `[kind, move_dir, flags, param]` bytes using the
same action mask the policy sees; no privileged simulator state is used.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import football_gym as fg
from algo.mappo import _idle_actions

GOAL_U = 52.5
OWN_GOAL_U = -52.5
GOAL_HALF_Z = 3.66


def dir_of(du: float, dv: float) -> int:
    if du * du + dv * dv < 1e-6:
        return 16
    ang = math.atan2(dv, du) % (2.0 * math.pi)
    return int(round(ang / (math.pi / 8.0))) % 16


def heuristic_actions(
    gs: np.ndarray,
    ego_env: np.ndarray | None = None,
    allow_pass: bool = True,
) -> dict[int, list[int]]:
    """Return `{home_slot: [kind, move_dir, sprint, power]}` from home-view global_state."""
    bu = float(gs[0]) * GOAL_U
    bv = float(gs[2]) * 34.0
    own_sign = float(gs[9])

    home: list[int] = []
    home_pos: dict[int, tuple[float, float]] = {}
    home_is_owner: set[int] = set()
    for s in range(1, 11):
        b = 16 + s * 6
        if gs[b] > 0.5:
            home.append(s)
            home_pos[s] = (float(gs[b + 1]) * GOAL_U, float(gs[b + 2]) * 34.0)
            if gs[b + 5] > 0.5:
                home_is_owner.add(s)
    opp_pos: dict[int, tuple[float, float]] = {}
    for s in range(11):
        b = 16 + (11 + s) * 6
        if gs[b] > 0.5:
            opp_pos[s] = (float(gs[b + 1]) * GOAL_U, float(gs[b + 2]) * 34.0)

    gk_z = opp_pos.get(0, (GOAL_U, 0.0))[1]
    aim_z_sign = 1.0 if gk_z <= 0.0 else -1.0
    # Shot aim dir: input_dir.y * (GOAL_HALF_Z * 0.92); dir 2/14 -> |sin|=0.707 -> ~2.4m off center
    corner_dir = 2 if aim_z_sign > 0 else 14
    owner_slot = next(iter(home_is_owner), None)
    home_owns = owner_slot is not None
    away_owns = own_sign < -0.5

    def nearest_opp(u: float, v: float, include_gk: bool = False) -> tuple[float, tuple[float, float] | None]:
        dmin, p = 99.0, None
        for s, (ou, ov) in opp_pos.items():
            if s == 0 and not include_gk:
                continue
            d = math.hypot(u - ou, v - ov)
            if d < dmin:
                dmin, p = d, (ou, ov)
        return dmin, p

    def nearest_home_to_ball() -> int:
        return min(home, key=lambda s: math.hypot(home_pos[s][0] - bu, home_pos[s][1] - bv))

    shoot_range = 17.5 if len(home) > 3 else 4.4
    actions: dict[int, list[int]] = {}
    for s in home:
        u, v = home_pos[s]
        dg = math.hypot(GOAL_U - u, v)
        act: list[int] | None = None

        if s == owner_slot:
            if dg <= shoot_range or u >= 48.8:
                # 1) finish at the far corner (closer in small-sided drills, box edge in 11v11)
                pwr = 2 if dg > 13.0 else 1
                act = [4, corner_dir, 0, pwr]
            else:
                # 2) pass when tightly pressed or when the direct lane is blocked by a defender
                mates = [m for m in home if m != s]
                if allow_pass and mates:
                    ds_opp, p_near = nearest_opp(u, v)
                    blocked = (
                        p_near is not None
                        and ds_opp < 7.0
                        and p_near[0] > u - 0.5
                        and abs(p_near[1] - v) < 3.2
                    )
                    pressured = ds_opp < 3.6
                    if pressured or blocked:
                        best_m, best_score, best_lead = None, -1e9, None
                        for m in mates:
                            mu, mv = home_pos[m]
                            if mu < u - 2.0:
                                continue
                            dm_opp, _ = nearest_opp(mu, mv)
                            if dm_opp < 3.4:
                                continue
                            lead_u = min(mu + (5.5 if mu > u + 2.0 else 2.5), 50.0)
                            lead_v = mv * 0.9 + aim_z_sign * 0.8
                            gain = lead_u - u
                            score = gain + dm_opp * 1.4 - math.hypot(mu - u, mv - v) * 0.15
                            if score > best_score:
                                best_score, best_m, best_lead = score, m, (lead_u, lead_v)
                        if best_m is not None and best_lead is not None:
                            mu, mv = home_pos[best_m]
                            dm_opp, _ = nearest_opp(mu, mv)
                            lu, lv = best_lead
                            dist = math.hypot(lu - u, lv - v)
                            if dist > 26.0:
                                kind = 3
                            elif mu > u + 3.0 and dm_opp > 4.6 and dist > 9.0:
                                kind = 2
                            else:
                                kind = 1
                            act = [kind, dir_of(lu - u, lv - v), 0, 1]
                if act is None:
                    # 3) sprint straight to the far-post point (point-blank before shooting)
                    tu = 50.8
                    tv = aim_z_sign * 2.0
                    act = [0, dir_of(tu - u, tv - v), 1, 1]
        elif home_owns:
            if len(home) > 3 and ego_env is not None:
                # 11v11/5v5: role-conditioned dynamic TeamBlock anchor from obs_v1 ego[30:32], role one-hot ego[32:36]
                du_a = float(ego_env[s, 30]) * GOAL_U
                dv_a = float(ego_env[s, 31]) * 34.0
                is_def = float(ego_env[s, 33]) > 0.5
                is_fwd = float(ego_env[s, 35]) > 0.5
                if is_def:
                    # Defenders strictly hold/track their TeamBlock backline anchor
                    if math.hypot(du_a, dv_a) < 1.5:
                        act = [0, 16, 0, 1]
                    else:
                        act = [0, dir_of(du_a, dv_a), 1 if math.hypot(du_a, dv_a) > 5.0 else 0, 1]
                elif is_fwd:
                    # Forwards blend attacking anchor with modest forward stretch beyond ball
                    tu = min(max(u + du_a, bu + 4.0), 47.0)
                    tv = v + dv_a
                    dd_u, dd_v = tu - u, tv - v
                    if math.hypot(dd_u, dd_v) < 1.8:
                        act = [0, 16, 0, 1]
                    else:
                        act = [0, dir_of(dd_u, dd_v), 1 if math.hypot(dd_u, dd_v) > 5.5 else 0, 1]
                else:
                    if abs(du_a) + abs(dv_a) < 1.8:
                        act = [0, 16, 0, 1]
                    else:
                        act = [0, dir_of(du_a, dv_a), 1 if math.hypot(du_a, dv_a) > 6.0 else 0, 1]
            else:
                # supporting run: wide lane by slot parity (two off-ball mates split flanks)
                lane = -9.0 if (s % 2 == 0) else 9.0
                tv = lane
                tu = min(max(bu + 12.0, u + 2.0), 47.0)
                if abs(tu - u) + abs(tv - v) < 2.0:
                    act = [0, 16, 0, 1]
                else:
                    act = [0, dir_of(tu - u, tv - v), 1 if abs(tu - u) + abs(tv - v) > 4.0 else 0, 1]
        else:
            # opponent owns or loose ball: nearest chases/presses, others hold formation/cover
            nearest = nearest_home_to_ball()
            if s == nearest:
                act = [5, dir_of(bu - u, bv - v), 1, 1]
            elif len(home) > 3 and ego_env is not None:
                du_a = float(ego_env[s, 30]) * GOAL_U
                dv_a = float(ego_env[s, 31]) * 34.0
                is_def = float(ego_env[s, 33]) > 0.5
                tol = 1.4 if is_def else 1.8
                spr_thr = 4.5 if is_def else 7.0
                if math.hypot(du_a, dv_a) < tol:
                    act = [0, 16, 0, 1]
                else:
                    act = [0, dir_of(du_a, dv_a), 1 if math.hypot(du_a, dv_a) > spr_thr else 0, 1]
            else:
                tx = bu + 0.35 * (OWN_GOAL_U - bu)
                tv = bv + 0.35 * (0.0 - bv)
                act = [0, dir_of(tx - u, tv - v), 1, 1]
        actions[s] = act
    return actions


def sanitize(act: list[int], mask: np.ndarray) -> list[int]:
    kind, d, sprint, power = act[0], act[1], act[2], act[3]
    kind = max(0, min(7, int(kind)))
    if mask[kind] < 0.5:
        if mask[0] > 0.5:
            kind = 0
            d = 16
            sprint = 0
        else:
            kind = int(np.argmax(mask))
    d = max(0, min(16, int(d)))
    return [kind, d, 1 if sprint else 0, max(0, min(2, int(power)))]


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect heuristic semantic-action demonstrations")
    ap.add_argument("--scenario", default="3v3", choices=["2v1", "2v2", "3v3", "5v5", "11v11"])
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1200, help="env steps (decisions) per env")
    ap.add_argument("--noise-owner", type=float, default=0.02, help="random legal action on ball carrier")
    ap.add_argument("--noise-offball", type=float, default=0.04, help="random legal action on off-ball players")
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--randomize-positions", action="store_true")
    ap.add_argument("--attr-jitter", type=float, default=0.0)
    ap.add_argument("--mid-swap-prob", type=float, default=0.0)
    ap.add_argument("--randomize-teams", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--policy-ckpt",
        default=None,
        help="DAgger: execute this actor checkpoint for home; labels still come from the teacher",
    )
    args = ap.parse_args()

    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else (180 if args.scenario == "2v1" else (600 if args.scenario == "11v11" else 400))
    )
    out_path = (
        Path(args.out)
        if args.out
        else TRAINING_ROOT / "out" / "bc" / f"{args.scenario}_demos.npz"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    env = fg.VecMatchEnv(
        num_envs=args.num_envs,
        seed=args.seed,
        decision_interval=6,
        max_steps=max_steps,
        external_home=True,
        external_away=False,
        scenario=args.scenario,
        shaping_scale=0.0,
        team_spirit=1.0,
        randomize_positions=args.randomize_positions,
        attr_jitter=args.attr_jitter,
        mid_swap_prob=args.mid_swap_prob,
        randomize_teams=args.randomize_teams,
    )
    obs = env.reset()
    rng = np.random.default_rng(args.seed)

    ego_list, ent_list, em_list, am_list = [], [], [], []
    kind_list, dir_list, sprint_list, power_list = [], [], [], []
    goals = 0
    episodes = 0

    policy_model = None
    policy_device = None
    if args.policy_ckpt:
        import torch

        from models import load_actor_critic_checkpoint

        policy_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        policy_model, _ = load_actor_critic_checkpoint(args.policy_ckpt, policy_device)
        policy_model.eval()
        print(f"[demos] DAgger policy rollout from {args.policy_ckpt}", flush=True)

    for _t in range(args.steps):
        acts = _idle_actions(args.num_envs)
        gs_all = obs["global_state"][:, 0, :]
        pol_acts = None
        if policy_model is not None:
            import torch

            pol_acts = _idle_actions(args.num_envs)
            ns, ps = np.nonzero(obs["active_mask"])
            home_sel = ps < 11
            if home_sel.any():
                ns_h, ps_h = ns[home_sel], ps[home_sel]
                with torch.no_grad():
                    ego_t = torch.from_numpy(obs["obs"][ns_h, ps_h]).to(policy_device)
                    ent_t = torch.from_numpy(obs["entities"][ns_h, ps_h]).to(policy_device)
                    em_t = torch.from_numpy(obs["entity_mask"][ns_h, ps_h]).to(policy_device)
                    am_t = torch.from_numpy(obs["action_mask"][ns_h, ps_h]).to(policy_device)
                    a_t, _ = policy_model.actor.sample_and_logprob(
                        ego_t, ent_t, em_t, am_t, deterministic=True
                    )
                pol_acts[ns_h, ps_h] = a_t.cpu().numpy()
        for e in range(args.num_envs):
            hact = heuristic_actions(
                gs_all[e], ego_env=obs["obs"][e], allow_pass=(args.scenario != "2v1")
            )
            for s, act in hact.items():
                p = s  # home team (0) global index == slot index
                mask = obs["action_mask"][e, p]
                a = act
                if policy_model is None:
                    p_noise = args.noise_owner if obs["obs"][e, p, 7] > 0.5 else args.noise_offball
                    if rng.random() < p_noise:
                        legal = np.nonzero(mask > 0.5)[0]
                        k = int(rng.choice(legal))
                        a = [k, int(rng.integers(0, 17)), int(rng.integers(0, 2)), int(rng.integers(0, 3))]
                a = sanitize(a, mask)
                if pol_acts is not None:
                    pa = pol_acts[e, p]
                    acts[e, p] = [int(pa[0]), int(pa[1]), int(pa[2]), int(pa[3])]
                else:
                    acts[e, p] = [a[0], a[1], a[2], a[3]]
                ego_list.append(obs["obs"][e, p].copy())
                ent_list.append(obs["entities"][e, p].copy())
                em_list.append(obs["entity_mask"][e, p].copy())
                am_list.append(mask.copy())
                kind_list.append(a[0])
                dir_list.append(a[1])
                sprint_list.append(a[2])
                power_list.append(a[3])
        out = env.step(acts)
        done = out["dones"] == 1
        if done.any():
            episodes += int(done.sum())
            goals += int(out["scores"][done, 0].sum())
        obs = out

    n = len(kind_list)
    kind_arr = np.asarray(kind_list, dtype=np.int64)
    print(
        f"[demos] scenario={args.scenario} samples={n} episodes={episodes} "
        f"home_goals={goals} ({goals / max(episodes, 1):.3f}/ep)"
    )
    print(
        "[demos] label mix: "
        + " ".join(
            f"k{k}={int((kind_arr == k).sum())}" for k in range(8) if (kind_arr == k).sum() > 0
        )
    )
    np.savez_compressed(
        out_path,
        ego=np.asarray(ego_list, dtype=np.float32),
        entities=np.asarray(ent_list, dtype=np.float32),
        entity_mask=np.asarray(em_list, dtype=np.uint8),
        action_mask=np.asarray(am_list, dtype=np.uint8),
        kind=kind_arr,
        move_dir=np.asarray(dir_list, dtype=np.int64),
        sprint=np.asarray(sprint_list, dtype=np.int64),
        power=np.asarray(power_list, dtype=np.int64),
    )
    print(f"[demos] saved -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
