#!/usr/bin/env python3
"""M4.1 Stage 1: Counterfactual 360-degree Command Distillation for AttentionGruActor.

Collects real 11v11 states + frozen teacher (m3_2) actions with zeroed command vector,
then builds a balanced counterfactual dataset (~140k rows) covering:
  - 42% Uncommanded (cat=0): exact teacher imitation (preserves football intelligence).
  - 12% RunInBehind (cat=1): off-ball own-team possession, 360-deg coverage (50% fwd bias).
  - 12% DropSupport (cat=2): off-ball own-team possession, 360-deg coverage (50% back/lat bias).
  - 12% PressTarget (cat=3): defending rows with am[5]==1, uniform 360-deg coverage.
  - 12% CallForPass (cat=4): ONLY genuine legal on-ball passing states (ego[7]>0.5 & am[1]==1),
                             uniform 360-deg coverage across all 16 compass directions;
                             keeps teacher shot/action when <=15m from opponent goal!
  - 10% Tactical Sliders (cat=5): def_line (+/-1) and attack_width (+/-1) uncommanded nudges.

Saves a standard SharedActorCritic checkpoint backward-compatible with M1-M3.4.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import football_gym as fg
import numpy as np
import torch
import torch.nn.functional as F

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from algo.mappo import _idle_actions
from models import build_actor_critic, load_actor_critic_checkpoint

TWO_PI = 2.0 * math.pi
DIR_STEP = TWO_PI / 16.0


def _vec_to_dir16(du: float, dv: float) -> int:
    ang = math.atan2(dv, du) % TWO_PI
    return int(round(ang / DIR_STEP)) % 16


def _sample_sliders(rng: np.random.Generator, n: int) -> np.ndarray:
    sl = np.zeros((n, 4), dtype=np.float32)
    active = rng.random(n) < 0.50
    if active.any():
        sl[active] = rng.uniform(-1.0, 1.0, size=(int(active.sum()), 4)).astype(np.float32)
    return sl


def collect_base_states(
    teacher: torch.nn.Module,
    target_base: int,
    target_onball: int,
    num_envs: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    env = fg.VecMatchEnv(
        num_envs=num_envs,
        seed=seed,
        decision_interval=6,
        max_steps=300,
        external_home=True,
        external_away=True,
        scenario="11v11",
        shaping_scale=0.0,
        team_spirit=1.0,
        randomize_positions=True,
        attr_jitter=0.05,
        mid_swap_prob=0.0,
        randomize_teams=True,
        synthetic_commander=False,
    )
    obs = env.reset()
    hd = int(teacher.actor_hidden_dim)
    h_buf = np.zeros((num_envs, 22, hd), dtype=np.float32)

    base = {k: [] for k in ("ego", "ent", "em", "am", "h", "act")}
    onb = {k: [] for k in ("ego", "ent", "em", "am", "h", "act")}
    n_base = 0
    n_onb = 0
    step_num = 0

    while n_base < target_base or n_onb < target_onball:
        # Periodically inject fresh midfield possession so we gather diverse on-ball states
        if step_num > 8 and step_num % 12 == 0 and n_onb < target_onball:
            for e in range(0, num_envs, 2):
                team = int(rng.integers(2))
                slot = int(rng.integers(4, 10))
                env.force_ball_owner(e, team * 11 + slot)
            obs = env.refresh_obs()

        acts = _idle_actions(num_envs)
        ns, ps = np.nonzero(obs["active_mask"])
        if len(ns) > 0:
            ego_act = obs["obs"][ns, ps].copy()
            ego_act[:, 36:48] = 0.0
            ent_act = obs["entities"][ns, ps]
            em_act = obs["entity_mask"][ns, ps]
            am_act = obs["action_mask"][ns, ps]
            h_in_np = h_buf[ns, ps].copy()

            with torch.no_grad():
                ego_t = torch.from_numpy(ego_act).to(device)
                ent_t = torch.from_numpy(ent_act).to(device)
                em_t = torch.from_numpy(em_act).to(device)
                am_t = torch.from_numpy(am_act).to(device)
                h_t = torch.from_numpy(h_in_np).to(device)
                a_t, _, h_out_t = teacher.actor.sample_and_logprob(
                    ego_t, ent_t, em_t, am_t, h=h_t, deterministic=True
                )
                a_np = a_t.cpu().numpy()
                h_buf[ns, ps] = h_out_t.cpu().numpy()

            acts[ns, ps] = a_np

            if n_onb < target_onball:
                om = (ego_act[:, 7] > 0.5) & (am_act[:, 1] == 1)
                if om.any():
                    oi = np.nonzero(om)[0]
                    onb["ego"].append(ego_act[oi].astype(np.float32))
                    onb["ent"].append(ent_act[oi].astype(np.float32))
                    onb["em"].append(em_act[oi].astype(np.uint8))
                    onb["am"].append(am_act[oi].astype(np.uint8))
                    onb["h"].append(h_in_np[oi].astype(np.float32))
                    onb["act"].append(a_np[oi].astype(np.uint8))
                    n_onb += len(oi)

            if n_base < target_base:
                keep = rng.random(len(ns)) < 0.25
                if keep.any():
                    ki = np.nonzero(keep)[0]
                    base["ego"].append(ego_act[ki].astype(np.float32))
                    base["ent"].append(ent_act[ki].astype(np.float32))
                    base["em"].append(em_act[ki].astype(np.uint8))
                    base["am"].append(am_act[ki].astype(np.uint8))
                    base["h"].append(h_in_np[ki].astype(np.float32))
                    base["act"].append(a_np[ki].astype(np.uint8))
                    n_base += len(ki)

        out = env.step(acts)
        dones = out["dones"] == 1
        if dones.any():
            h_buf[dones] = 0.0
        obs = out
        step_num += 1

    def _cat(d: dict[str, list[np.ndarray]], lim: int) -> dict[str, np.ndarray]:
        return {k: np.concatenate(v, axis=0)[:lim] for k, v in d.items()}

    base_arr = _cat(base, target_base)
    onb_arr = _cat(onb, target_onball)
    print(
        f"[cmd_bc] collected base={len(base_arr['ego'])} onball_legal_pass={len(onb_arr['ego'])} steps={step_num}",
        flush=True,
    )
    return base_arr, onb_arr


def _take_subset(pool: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx].copy() for k, v in pool.items()}


def build_counterfactual_dataset(
    base: dict[str, np.ndarray],
    onb: dict[str, np.ndarray],
    total_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 17)
    b_ego = base["ego"]
    b_am = base["am"]

    # Source pools
    idx_atk_off = np.nonzero((b_ego[:, 24] > 0.5) & (b_ego[:, 7] < 0.5))[0]
    idx_def = np.nonzero((b_ego[:, 25] > 0.5) & (b_am[:, 5] == 1))[0]
    idx_def_dm = np.nonzero(
        (b_ego[:, 25] > 0.5) & ((b_ego[:, 33] > 0.5) | (b_ego[:, 34] > 0.5))
    )[0]
    idx_atk_mv = np.nonzero((b_ego[:, 24] > 0.5) & (b_ego[:, 7] < 0.5) & (b_am[:, 0] == 1))[0]

    n_none = int(total_samples * 0.42)
    n_run = int(total_samples * 0.12)
    n_drop = int(total_samples * 0.12)
    n_press = int(total_samples * 0.12)
    n_call = int(total_samples * 0.12)
    n_slider = total_samples - (n_none + n_run + n_drop + n_press + n_call)

    parts = []

    def _push(sub: dict[str, np.ndarray], k, d, s, p, cat_id: int) -> None:
        m = len(sub["ego"])
        parts.append(
            {
                "ego": sub["ego"],
                "ent": sub["ent"],
                "em": sub["em"],
                "am": sub["am"],
                "h": sub["h"],
                "kind": k.astype(np.int64),
                "move_dir": d.astype(np.int64),
                "sprint": s.astype(np.int64),
                "power": p.astype(np.int64),
                "cat": np.full(m, cat_id, dtype=np.int64),
            }
        )

    # 0) Uncommanded (exact teacher imitation, zero command vector)
    sel = rng.integers(0, len(b_ego), size=n_none)
    sub = _take_subset(base, sel)
    sub["ego"][:, 36:48] = 0.0
    a0 = sub["act"]
    _push(sub, a0[:, 0], a0[:, 1], a0[:, 2] & 1, a0[:, 3] & 3, 0)

    # 1) RunInBehind (50% forward bias, 50% full 360 deg)
    sel = rng.choice(idx_atk_off, size=n_run, replace=True)
    sub = _take_subset(base, sel)
    fwd_mask = rng.random(n_run) < 0.50
    theta = np.where(
        fwd_mask,
        rng.uniform(-math.pi * 0.5, math.pi * 0.5, size=n_run),
        rng.uniform(0.0, TWO_PI, size=n_run),
    )
    dist = rng.uniform(4.0, 26.0, size=n_run)
    du = dist * np.cos(theta)
    dv = dist * np.sin(theta)
    sub["ego"][:, 36:48] = 0.0
    sub["ego"][:, 36] = 1.0
    sub["ego"][:, 37] = 1.0
    sub["ego"][:, 41] = np.clip(du / 52.5, -2.0, 2.0)
    sub["ego"][:, 42] = np.clip(dv / 34.0, -2.0, 2.0)
    sub["ego"][:, 43] = rng.uniform(0.15, 1.0, size=n_run)
    sub["ego"][:, 44:48] = _sample_sliders(rng, n_run)
    dirs = np.array([_vec_to_dir16(float(u), float(v)) for u, v in zip(du, dv)], dtype=np.int64)
    _push(sub, np.zeros(n_run), dirs, np.ones(n_run), np.ones(n_run), 1)

    # 2) DropSupport (50% backward/lateral bias, 50% full 360 deg)
    sel = rng.choice(idx_atk_off, size=n_drop, replace=True)
    sub = _take_subset(base, sel)
    back_mask = rng.random(n_drop) < 0.50
    theta = np.where(
        back_mask,
        rng.uniform(math.pi * 0.4, math.pi * 1.6, size=n_drop),
        rng.uniform(0.0, TWO_PI, size=n_drop),
    )
    dist = rng.uniform(4.0, 24.0, size=n_drop)
    du = dist * np.cos(theta)
    dv = dist * np.sin(theta)
    sub["ego"][:, 36:48] = 0.0
    sub["ego"][:, 36] = 1.0
    sub["ego"][:, 38] = 1.0
    sub["ego"][:, 41] = np.clip(du / 52.5, -2.0, 2.0)
    sub["ego"][:, 42] = np.clip(dv / 34.0, -2.0, 2.0)
    sub["ego"][:, 43] = rng.uniform(0.15, 1.0, size=n_drop)
    sub["ego"][:, 44:48] = _sample_sliders(rng, n_drop)
    dirs = np.array([_vec_to_dir16(float(u), float(v)) for u, v in zip(du, dv)], dtype=np.int64)
    spr = (dist > 7.0).astype(np.int64)
    _push(sub, np.zeros(n_drop), dirs, spr, np.ones(n_drop), 2)

    # 3) PressTarget (uniform 360 deg on defending rows with am[5]==1)
    sel = rng.choice(idx_def, size=n_press, replace=True)
    sub = _take_subset(base, sel)
    theta = rng.uniform(0.0, TWO_PI, size=n_press)
    dist = rng.uniform(3.0, 22.0, size=n_press)
    du = dist * np.cos(theta)
    dv = dist * np.sin(theta)
    sub["ego"][:, 36:48] = 0.0
    sub["ego"][:, 36] = 1.0
    sub["ego"][:, 39] = 1.0
    sub["ego"][:, 41] = np.clip(du / 52.5, -2.0, 2.0)
    sub["ego"][:, 42] = np.clip(dv / 34.0, -2.0, 2.0)
    sub["ego"][:, 43] = rng.uniform(0.15, 1.0, size=n_press)
    sub["ego"][:, 44:48] = _sample_sliders(rng, n_press)
    dirs = np.array([_vec_to_dir16(float(u), float(v)) for u, v in zip(du, dv)], dtype=np.int64)
    _push(sub, np.full(n_press, 5), dirs, np.ones(n_press), np.ones(n_press), 3)

    # 4) CallForPass (ONLY genuine legal on-ball passing rows, uniform 360 deg!)
    sel = rng.integers(0, len(onb["ego"]), size=n_call)
    sub = _take_subset(onb, sel)
    theta = rng.uniform(0.0, TWO_PI, size=n_call)
    dist = rng.uniform(7.0, 28.0, size=n_call)
    du = dist * np.cos(theta)
    dv = dist * np.sin(theta)
    sub["ego"][:, 36:48] = 0.0
    sub["ego"][:, 36] = 1.0
    sub["ego"][:, 40] = 1.0
    sub["ego"][:, 41] = np.clip(du / 52.5, -2.0, 2.0)
    sub["ego"][:, 42] = np.clip(dv / 34.0, -2.0, 2.0)
    sub["ego"][:, 43] = rng.uniform(0.15, 1.0, size=n_call)
    sub["ego"][:, 44:48] = _sample_sliders(rng, n_call)

    tk = sub["act"][:, 0].astype(np.int64).copy()
    td = sub["act"][:, 1].astype(np.int64).copy()
    ts = (sub["act"][:, 2] & 1).astype(np.int64).copy()
    tp = (sub["act"][:, 3] & 3).astype(np.int64).copy()
    am_c = sub["am"]
    g_du = sub["ego"][:, 26] * 105.0
    g_dv = sub["ego"][:, 27] * 68.0
    goal_dist = np.hypot(g_du, g_dv)
    for i in range(n_call):
        if goal_dist[i] > 15.0:
            if dist[i] >= 20.0 and am_c[i, 3] == 1:
                tk[i] = 3
                tp[i] = 2
            elif du[i] > 6.0 and am_c[i, 2] == 1:
                tk[i] = 2
                tp[i] = 1
            else:
                tk[i] = 1
                tp[i] = 1 if dist[i] > 12.0 else 0
            td[i] = _vec_to_dir16(float(du[i]), float(dv[i]))
            ts[i] = 0
    _push(sub, tk, td, ts, tp, 4)

    # 5) Tactical Sliders (def_line +/-1 and attack_width +/-1)
    n_dl = n_slider // 2
    n_aw = n_slider - n_dl

    sel_dl = rng.choice(idx_def_dm, size=n_dl, replace=True)
    sub_dl = _take_subset(base, sel_dl)
    sub_dl["ego"][:, 36:48] = 0.0
    dl_sign = np.where(rng.random(n_dl) < 0.5, 1.0, -1.0).astype(np.float32)
    sub_dl["ego"][:, 44] = dl_sign
    tk = sub_dl["act"][:, 0].astype(np.int64).copy()
    td = sub_dl["act"][:, 1].astype(np.int64).copy()
    ts = (sub_dl["act"][:, 2] & 1).astype(np.int64).copy()
    tp = (sub_dl["act"][:, 3] & 3).astype(np.int64).copy()
    anch_du = sub_dl["ego"][:, 30] * 52.5
    for i in range(n_dl):
        if dl_sign[i] > 0.0 and (anch_du[i] + 10.0) > 2.0:
            tk[i], td[i], ts[i], tp[i] = 0, 0, 0, 1
        elif dl_sign[i] < 0.0 and (anch_du[i] - 10.0) < -2.0:
            tk[i], td[i], ts[i], tp[i] = 0, 8, 0, 1
    _push(sub_dl, tk, td, ts, tp, 5)

    sel_aw = rng.choice(idx_atk_mv, size=n_aw, replace=True)
    sub_aw = _take_subset(base, sel_aw)
    sub_aw["ego"][:, 36:48] = 0.0
    aw_sign = np.where(rng.random(n_aw) < 0.5, 1.0, -1.0).astype(np.float32)
    sub_aw["ego"][:, 46] = aw_sign
    tk = sub_aw["act"][:, 0].astype(np.int64).copy()
    td = sub_aw["act"][:, 1].astype(np.int64).copy()
    ts = (sub_aw["act"][:, 2] & 1).astype(np.int64).copy()
    tp = (sub_aw["act"][:, 3] & 3).astype(np.int64).copy()
    pv = sub_aw["ego"][:, 1] * 34.0
    for i in range(n_aw):
        if aw_sign[i] > 0.0 and abs(pv[i]) < 24.0:
            tk[i], td[i], ts[i], tp[i] = 0, (4 if pv[i] >= 0.0 else 12), 0, 1
        elif aw_sign[i] < 0.0 and abs(pv[i]) > 7.0:
            tk[i], td[i], ts[i], tp[i] = 0, (12 if pv[i] >= 0.0 else 4), 0, 1
    _push(sub_aw, tk, td, ts, tp, 5)

    out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
    counts = [int((out["cat"] == c).sum()) for c in range(6)]
    print(f"[cmd_bc] dataset={len(out['ego'])} cats(none/run/drop/press/call/slider)={counts}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="M4.1 Stage-1 counterfactual 360 command BC")
    ap.add_argument("--teacher", type=str, default="training/out/m3_2_11v11_crosspos/best.pt")
    ap.add_argument("--out", type=str, default="training/out/m4_1_commander_11v11/bc_commander.pt")
    ap.add_argument("--samples", type=int, default=140000)
    ap.add_argument("--base-states", type=int, default=60000)
    ap.add_argument("--onball-states", type=int, default=8000)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    teacher, _ = load_actor_critic_checkpoint(args.teacher, device)
    teacher.eval()

    base_pool, onb_pool = collect_base_states(
        teacher, args.base_states, args.onball_states, args.num_envs, args.seed, device
    )
    ds = build_counterfactual_dataset(base_pool, onb_pool, args.samples, args.seed)
    n = len(ds["kind"])
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_val = max(2048, int(n * 0.10))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    student = build_actor_critic(arch="attn_gru").to(device)
    student.actor.load_state_dict(teacher.actor.state_dict())
    actor = student.actor
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    def to_t(idx: np.ndarray):
        return (
            torch.from_numpy(ds["ego"][idx]).to(device),
            torch.from_numpy(ds["ent"][idx]).to(device),
            torch.from_numpy(ds["em"][idx]).to(device),
            torch.from_numpy(ds["am"][idx]).to(device),
            torch.from_numpy(ds["h"][idx]).to(device),
            torch.from_numpy(ds["kind"][idx]).to(device),
            torch.from_numpy(ds["move_dir"][idx]).to(device),
            torch.from_numpy(ds["sprint"][idx]).to(device),
            torch.from_numpy(ds["power"][idx]).to(device),
            torch.from_numpy(ds["cat"][idx]).to(device),
        )

    def compute_loss(lk, ld, ls, lp, k, md, sp, pw, ct):
        w = torch.ones_like(k, dtype=torch.float32)
        w = torch.where((ct >= 1) & (ct <= 4), torch.full_like(w, 2.5), w)
        w = torch.where(ct == 5, torch.full_like(w, 2.0), w)
        l_k = (F.cross_entropy(lk, k, reduction="none") * w).mean()
        l_d = (F.cross_entropy(ld, md, reduction="none") * w).mean()
        sm = ((k == 0) | (k == 5)).float() * w
        pm = ((k >= 1) & (k <= 4)).float() * w
        l_s = (F.cross_entropy(ls, sp, reduction="none") * sm).sum() / sm.sum().clamp(min=1.0)
        l_p = (F.cross_entropy(lp, pw, reduction="none") * pm).sum() / pm.sum().clamp(min=1.0)
        return l_k + 1.5 * l_d + 0.5 * l_s + 0.5 * l_p

    @torch.no_grad()
    def eval_val() -> tuple[float, dict[str, float]]:
        actor.eval()
        cat_names = ["none", "run", "drop", "press", "call", "slider"]
        hit_k = np.zeros(6, dtype=np.int64)
        hit_d = np.zeros(6, dtype=np.int64)
        tot_c = np.zeros(6, dtype=np.int64)
        vloss = 0.0
        nb = 0
        for s in range(0, len(val_idx), 4096):
            e, en, m, a, h, k, md, sp, pw, ct = to_t(val_idx[s : s + 4096])
            lk, ld, ls, lp = actor(e, en, m, a, h=h)[:4]
            vloss += float(compute_loss(lk, ld, ls, lp, k, md, sp, pw, ct).item())
            nb += 1
            kp = lk.argmax(-1).cpu().numpy()
            dp = ld.argmax(-1).cpu().numpy()
            kn = k.cpu().numpy()
            dn = md.cpu().numpy()
            cn = ct.cpu().numpy()
            for c_id in range(6):
                cm = cn == c_id
                if cm.any():
                    tot_c[c_id] += int(cm.sum())
                    hit_k[c_id] += int((kp[cm] == kn[cm]).sum())
                    hit_d[c_id] += int((dp[cm] == dn[cm]).sum())
        metrics = {}
        for c_id, name in enumerate(cat_names):
            t = max(int(tot_c[c_id]), 1)
            metrics[f"{name}_k"] = hit_k[c_id] / t
            metrics[f"{name}_d"] = hit_d[c_id] / t
        return vloss / max(nb, 1), metrics

    best_val = 1e9
    best_state = {kk: vv.detach().cpu().clone() for kk, vv in actor.state_dict().items()}
    for ep in range(1, args.epochs + 1):
        actor.train()
        order = rng.permutation(tr_idx)
        tloss = 0.0
        nb = 0
        for s in range(0, len(order), args.batch):
            b_idx = order[s : s + args.batch]
            e, en, m, a, h, k, md, sp, pw, ct = to_t(b_idx)
            opt.zero_grad(set_to_none=True)
            lk, ld, ls, lp = actor(e, en, m, a, h=h)[:4]
            loss = compute_loss(lk, ld, ls, lp, k, md, sp, pw, ct)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            tloss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 1 or ep % 4 == 0 or ep == args.epochs:
            vloss, met = eval_val()
            if vloss < best_val:
                best_val = vloss
                best_state = {kk: vv.detach().cpu().clone() for kk, vv in actor.state_dict().items()}
            print(
                f"[cmd_bc ep={ep:02d}] tr={tloss/max(nb,1):.3f} val={vloss:.3f} | "
                f"none({met['none_k']:.2f}/{met['none_d']:.2f}) "
                f"run({met['run_k']:.2f}/{met['run_d']:.2f}) "
                f"drop({met['drop_k']:.2f}/{met['drop_d']:.2f}) "
                f"press({met['press_k']:.2f}/{met['press_d']:.2f}) "
                f"call({met['call_k']:.2f}/{met['call_d']:.2f}) "
                f"slider({met['slider_k']:.2f}/{met['slider_d']:.2f})",
                flush=True,
            )

    actor.load_state_dict(best_state)
    _, final_met = eval_val()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    student.save_checkpoint(
        out_path,
        {
            "update": 0,
            "scenario": "11v11",
            "arch": "attn_gru",
            "is_recurrent": True,
            "command_bc": True,
            "teacher": str(args.teacher),
            "cmd_bc_metrics": final_met,
        },
    )
    print(f"[cmd_bc] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
