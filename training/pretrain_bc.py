"""Imitation pre-training for the shared DeepSetsActor from heuristic demos.

Trains only the actor heads (kind / move_dir / sprint / power) with cross-entropy on
`training/envs/collect_demos.py` outputs, then saves a normal SharedActorCritic checkpoint
(critic randomly initialised) that MAPPO can warm-start from via `load_actor_weights`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAINING_ROOT = Path(__file__).resolve().parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from models import build_actor_critic


def main() -> None:
    ap = argparse.ArgumentParser(description="Behavior-clone actor from heuristic demos")
    ap.add_argument("--scenario", default="3v3")
    ap.add_argument("--demos", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--arch", choices=["deepsets", "attn_gru"], default="deepsets")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    demos_path = (
        Path(args.demos)
        if args.demos
        else TRAINING_ROOT / "out" / "bc" / f"{args.scenario}_demos.npz"
    )
    out_path = (
        Path(args.out)
        if args.out
        else TRAINING_ROOT / "out" / "bc" / f"bc_{args.scenario}.pt"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = np.load(demos_path)
    ego = d["ego"].astype(np.float32)
    ent = d["entities"].astype(np.float32)
    em = d["entity_mask"].astype(np.uint8)
    am = d["action_mask"].astype(np.uint8)
    kind = d["kind"].astype(np.int64)
    move_dir = d["move_dir"].astype(np.int64)
    sprint = d["sprint"].astype(np.int64)
    power = d["power"].astype(np.int64)
    n = len(kind)
    print(
        f"[bc] scenario={args.scenario} samples={n} "
        f"(owner_frac={(ego[:, 7] > 0.5).mean():.2f})"
    )

    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    n_val = max(1024, int(n * 0.08))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ac_model = build_actor_critic(arch=args.arch).to(device)
    actor = ac_model.actor
    is_rec = bool(getattr(actor, "is_recurrent", False))
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def to_t(idx: np.ndarray):
        return (
            torch.from_numpy(ego[idx]).to(device),
            torch.from_numpy(ent[idx]).to(device),
            torch.from_numpy(em[idx]).to(device),
            torch.from_numpy(am[idx]).to(device),
            torch.from_numpy(kind[idx]).to(device),
            torch.from_numpy(move_dir[idx]).to(device),
            torch.from_numpy(sprint[idx]).to(device),
            torch.from_numpy(power[idx]).to(device),
        )

    @torch.no_grad()
    def evaluate(idx: np.ndarray) -> dict[str, float]:
        actor.eval()
        kc = dc = sc = pc = tot = 0
        kc_owner = kc_off = tot_owner = tot_off = 0
        sm_tot = pm_tot = 0
        for s in range(0, len(idx), 4096):
            e, en, m, a, k, md, sp, pw = to_t(idx[s : s + 4096])
            lk, ld, ls, lp = actor(e, en, m, a)[:4]
            kp = lk.argmax(-1)
            kc += int((kp == k).sum())
            tot += len(k)
            is_owner = e[:, 7] > 0.5
            kc_owner += int(((kp == k) & is_owner).sum())
            tot_owner += int(is_owner.sum())
            kc_off += int(((kp == k) & (~is_owner)).sum())
            tot_off += int((~is_owner).sum())
            dc += int((ld.argmax(-1) == md).sum())
            sm = (k == 0) | (k == 5)
            pm = (k >= 1) & (k <= 4)
            sc += int(((ls.argmax(-1) == sp) & sm).sum())
            sm_tot += int(sm.sum())
            pc += int(((lp.argmax(-1) == pw) & pm).sum())
            pm_tot += int(pm.sum())
        return {
            "kind_acc": kc / max(tot, 1),
            "kind_acc_owner": kc_owner / max(tot_owner, 1),
            "kind_acc_offball": kc_off / max(tot_off, 1),
            "dir_acc": dc / max(tot, 1),
            "sprint_acc_masked": sc / max(sm_tot, 1),
            "power_acc_masked": pc / max(pm_tot, 1),
        }

    best_val = 1e9
    best_state = None
    for ep in range(1, args.epochs + 1):
        actor.train()
        order = rng.permutation(tr_idx)
        tot_loss = 0.0
        nb = 0
        for s in range(0, len(order), args.batch):
            e, en, m, a, k, md, sp, pw = to_t(order[s : s + args.batch])
            lk, ld, ls, lp = actor(e, en, m, a)[:4]
            loss_k = F.cross_entropy(lk, k)
            loss_d = F.cross_entropy(ld, md)
            sm = (k == 0) | (k == 5)
            pm = (k >= 1) & (k <= 4)
            loss_s = F.cross_entropy(ls[sm], sp[sm]) if sm.any() else torch.tensor(0.0, device=device)
            loss_p = F.cross_entropy(lp[pm], pw[pm]) if pm.any() else torch.tensor(0.0, device=device)
            loss = loss_k + loss_d + 0.3 * loss_s + 0.3 * loss_p
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()
        # validation loss for checkpoint selection
        actor.eval()
        with torch.no_grad():
            vloss = 0.0
            vnb = 0
            for s in range(0, len(val_idx), 4096):
                ii = val_idx[s : s + 4096]
                e, en, m, a, k, md, sp, pw = to_t(ii)
                lk, ld, ls, lp = actor(e, en, m, a)[:4]
                vl = F.cross_entropy(lk, k) + F.cross_entropy(ld, md)
                vloss += float(vl.item())
                vnb += 1
            vloss /= max(vnb, 1)
        if vloss < best_val:
            best_val = vloss
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in actor.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            acc = evaluate(val_idx)
            print(
                f"[bc ep={ep:02d}] loss={tot_loss / max(nb, 1):.3f} val_ce={vloss:.3f} "
                + " ".join(f"{kk}={vv:.3f}" for kk, vv in acc.items()),
                flush=True,
            )

    actor.load_state_dict(best_state)
    final_acc = evaluate(val_idx)
    print("[bc] best val metrics: " + " ".join(f"{kk}={vv:.3f}" for kk, vv in final_acc.items()))
    ac = build_actor_critic(arch=args.arch)
    ac.actor.load_state_dict(actor.state_dict())
    ac.save_checkpoint(
        out_path,
        {
            "update": 0,
            "scenario": args.scenario,
            "bc": True,
            "bc_val_metrics": final_acc,
            "is_recurrent": is_rec,
        },
    )
    print(f"[bc] saved -> {out_path}")


if __name__ == "__main__":
    main()
