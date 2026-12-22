#!/usr/bin/env python3
"""PyTorch MAPPO checkpoint → 纯 Rust `.kbm` 扁平权重 + Golden 张量导出脚本（M2.4）。

`.kbm` 格式（全部小端序）：
    magic "KBM1" | version u32 | meta_len u32 | tensor_count u32 | meta UTF-8
    重复 tensor_count 次: name_len u32 | name | ndim u32 | dims[ndim] u32 | data f32[prod(dims)]
Golden 张量 `.bin` 格式（`KBG1`，供 Rust `football-ai-runtime` 数值对齐测试）：
    magic "KBG1" | version u32=1 | n u32 | dims[9] u32
      (ego_dim, entity_dim, max_entities, ent_hidden, hidden_dim,
       num_kinds, num_dirs, num_sprint, num_power)
    ego f32[n*ego_dim] | entities f32[n*max_entities*entity_dim]
    entity_mask u8[n*max_entities] | action_mask u8[n*num_kinds]
    expected_logits f32[n*out_dim] | expected_actions u8[n*4]

用法：
    python training/export/export_kbm.py \
        --ckpt training/out/m2_curriculum/stage3_3v3_selfplay/latest.pt \
        --out examples/soccer/assets/models/m2_3v3.kbm \
        --name m2_3v3 --scenario 3v3 --description "M2.3 3v3 self-play final" \
        --golden-out crates/football-ai-runtime/tests/data/golden_m2_3v3.bin
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from models.baseline_actor_critic import (  # noqa: E402
    EGO_OBS_DIM,
    ENTITY_DIM,
    MAX_ENTITIES,
    NUM_ACTION_KINDS,
    NUM_MOVE_DIRS,
    NUM_POWER,
    NUM_SPRINT,
    DeepSetsActor,
    SharedActorCritic,
)

KBM_MAGIC = b"KBM1"
KBM_VERSION = 1
KBG_MAGIC = b"KBG1"
KBG_VERSION = 1

# 固定张量顺序（与 football-ai-runtime::nn::ActorNet::from_kbm 对齐）
ACTOR_TENSOR_ORDER = [
    "ent_fc.weight",
    "ent_fc.bias",
    "fc1.weight",
    "fc1.bias",
    "ln1.weight",
    "ln1.bias",
    "fc2.weight",
    "fc2.bias",
    "ln2.weight",
    "ln2.bias",
    "head_kind.weight",
    "head_kind.bias",
    "head_dir.weight",
    "head_dir.bias",
    "head_sprint.weight",
    "head_sprint.bias",
    "head_power.weight",
    "head_power.bias",
]


def _sanitize_meta_value(v: str) -> str:
    return " ".join(str(v).replace("\r", " ").replace("\n", " ").split())


def build_kbm_bytes(meta: dict[str, str], tensors: list[tuple[str, np.ndarray]]) -> bytes:
    lines = [f"{k}={_sanitize_meta_value(v)}" for k, v in meta.items()]
    meta_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    out = bytearray()
    out += KBM_MAGIC
    out += struct.pack("<III", KBM_VERSION, len(meta_bytes), len(tensors))
    out += meta_bytes
    for name, arr in tensors:
        a = np.ascontiguousarray(arr, dtype="<f4")
        nb = name.encode("utf-8")
        out += struct.pack("<I", len(nb))
        out += nb
        out += struct.pack("<I", a.ndim)
        out += struct.pack(f"<{a.ndim}I", *a.shape)
        out += a.tobytes(order="C")
    return bytes(out)


def actor_tensors(actor: DeepSetsActor) -> list[tuple[str, np.ndarray]]:
    sd = actor.state_dict()
    missing = [k for k in ACTOR_TENSOR_ORDER if k not in sd]
    extra = [k for k in sd.keys() if k not in ACTOR_TENSOR_ORDER]
    if missing or extra:
        raise RuntimeError(f"actor state_dict mismatch: missing={missing} extra={extra}")
    tensors = []
    for name in ACTOR_TENSOR_ORDER:
        arr = sd[name].detach().to("cpu", torch.float32).numpy()
        tensors.append((name, arr))
    return tensors


def make_golden(actor: DeepSetsActor, n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ego = rng.standard_normal((n, EGO_OBS_DIM)).astype(np.float32)
    emask = (rng.random((n, MAX_ENTITIES)) < 0.72).astype(np.uint8)
    entities = (rng.standard_normal((n, MAX_ENTITIES, ENTITY_DIM)) * 0.55).astype(np.float32)
    # 覆盖边界：全有效 / 全空实体掩码 / 空队约束
    if n >= 4:
        emask[0] = 1
        emask[1] = 0
        emask[2, :10] = 0
    entities *= emask[:, :, None].astype(np.float32)

    amask = (rng.random((n, NUM_ACTION_KINDS)) < 0.55).astype(np.uint8)
    if n >= 4:
        amask[0] = 1
        amask[2] = 0  # 整行全非法：应回退为仅 kind 0 合法
    # 注意：保留 amask[2] 为全 0 行，专门验证「整行非法时回退 kind 0 合法」的防御分支
    ego_t = torch.from_numpy(ego)
    ent_t = torch.from_numpy(entities)
    em_t = torch.from_numpy(emask)
    am_t = torch.from_numpy(amask)

    actor.eval()
    with torch.no_grad():
        lk, ld, ls, lp = actor(ego_t, ent_t, em_t, am_t)
        logits = torch.cat([lk, ld, ls, lp], dim=-1).to(torch.float32).numpy()
        acts, _ = actor.sample_and_logprob(ego_t, ent_t, em_t, am_t, deterministic=True)
    return {
        "ego": ego,
        "entities": entities,
        "entity_mask": emask,
        "action_mask": amask,
        "logits": logits.astype(np.float32),
        "actions": acts.numpy().astype(np.uint8),
    }


def write_golden(path: Path, actor: DeepSetsActor, g: dict[str, np.ndarray]) -> None:
    n = g["ego"].shape[0]
    out_dim = g["logits"].shape[1]
    dims = [
        EGO_OBS_DIM,
        ENTITY_DIM,
        MAX_ENTITIES,
        int(actor.ent_hidden),
        int(actor.hidden_dim),
        NUM_ACTION_KINDS,
        NUM_MOVE_DIRS,
        NUM_SPRINT,
        NUM_POWER,
    ]
    assert g["logits"].shape == (n, out_dim) and out_dim == sum(dims[5:])
    assert g["ego"].shape == (n, EGO_OBS_DIM)
    assert g["entities"].shape == (n, MAX_ENTITIES, ENTITY_DIM)
    assert g["entity_mask"].shape == (n, MAX_ENTITIES)
    assert g["action_mask"].shape == (n, NUM_ACTION_KINDS)
    assert g["actions"].shape == (n, 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(KBG_MAGIC)
        f.write(struct.pack("<III", KBG_VERSION, n, len(dims)))
        f.write(struct.pack(f"<{len(dims)}I", *dims))
        f.write(np.ascontiguousarray(g["ego"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(g["entities"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(g["entity_mask"], dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(g["action_mask"], dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(g["logits"], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(g["actions"], dtype=np.uint8).tobytes())


def export(ckpt: Path, out: Path, name: str, scenario: str, description: str,
           golden_out: Path | None, golden_n: int) -> dict[str, object]:
    model, _meta = SharedActorCritic.load_checkpoint(str(ckpt), "cpu")
    actor = model.actor
    actor.eval()
    tensors = actor_tensors(actor)
    params = int(sum(t.size for _, t in tensors))
    dims = {
        "ego_dim": EGO_OBS_DIM,
        "entity_dim": ENTITY_DIM,
        "max_entities": MAX_ENTITIES,
        "ent_hidden": int(actor.ent_hidden),
        "hidden_dim": int(actor.hidden_dim),
        "num_kinds": NUM_ACTION_KINDS,
        "num_dirs": NUM_MOVE_DIRS,
        "num_sprint": NUM_SPRINT,
        "num_power": NUM_POWER,
    }
    rel_src = ckpt.as_posix()
    try:
        rel_src = ckpt.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except Exception:
        pass
    meta = {
        "name": name,
        "scenario": scenario,
        "description": description,
        "source": rel_src,
        "params": str(params),
        "dims": ",".join(f"{k}:{v}" for k, v in dims.items()),
        "format": "KBM1",
    }
    data = build_kbm_bytes(meta, tensors)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    result: dict[str, object] = {
        "out": str(out),
        "bytes": len(data),
        "params": params,
        "dims": dims,
    }
    if golden_out is not None:
        g = make_golden(actor, golden_n, seed=20261222)
        write_golden(golden_out, actor, g)
        result["golden_out"] = str(golden_out)
        result["golden_n"] = golden_n
        result["golden_max_logit_abs"] = float(np.abs(g["logits"]).max())
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Export PyTorch MAPPO actor checkpoint to .kbm + golden tensors")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--scenario", type=str, default="")
    ap.add_argument("--description", type=str, default="")
    ap.add_argument("--golden-out", type=Path, default=None)
    ap.add_argument("--golden-n", type=int, default=48)
    args = ap.parse_args()
    res = export(
        args.ckpt,
        args.out,
        args.name,
        args.scenario,
        args.description,
        args.golden_out,
        args.golden_n,
    )
    print(
        f"[export_kbm] {res['out']} ({res['bytes']} bytes, {res['params']} params)"
        + (
            f" | golden {res['golden_out']} n={res['golden_n']}"
            if "golden_out" in res
            else ""
        )
    )


if __name__ == "__main__":
    main()
