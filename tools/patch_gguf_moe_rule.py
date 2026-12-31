#!/usr/bin/env python3
"""Patch a Qwen4Exp GGUF (shard 1) with optional dynamic MoE rule KVs and per-layer tensors.

Consumes `winner_*_spec.json` and optional `winner_*_tensors.pt` exported by
`tools/qwen4-routing-oracle/cli.py rules`, writing a new GGUF with:
  - `qwen4exp.moe_rule` (+ `.renorm`, `.k_min`, `.k_max`, `.base_k`)
  - optional `qwen4exp.expert_used_count` raised to `k_max`
  - optional per-layer tensors `blk.N.ffn_moe_k`, `blk.N.ffn_moe_tau`,
    `blk.N.ffn_moe_damage`, and `blk.N.ffn_moe_affine` (2 x n_embd F32)
updating `split.tensors.count` automatically for multi-shard GGUFs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parents[1] / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from test_moe_rule_mask import (  # noqa: E402
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    patch_gguf_file,
)

GGML_TYPE_F32 = 0
GGML_TYPE_I32 = 26
SUPPORTED_ENGINE_RULES = {"fixed_k", "top_p", "top_p_raw", "ratio", "elbow", "damage_drop"}


def patch_from_rule_spec(
    in_gguf: Path,
    spec_path: Path,
    out_gguf: Path,
    *,
    tensors_path: Path | None = None,
    set_expert_used_count: int | None = None,
) -> dict[str, Any]:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    kv_updates: dict[str, tuple[int, Any]] = {}
    extra_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    rule_name = str(spec["qwen4exp.moe_rule"])
    if rule_name not in SUPPORTED_ENGINE_RULES:
        raise ValueError(
            f"Unsupported engine rule {rule_name!r}; supported engine rules are {sorted(SUPPORTED_ENGINE_RULES)}"
        )
    kv_updates["qwen4exp.moe_rule"] = (GGUF_TYPE_STRING, rule_name)
    kv_updates["qwen4exp.moe_rule.renorm"] = (GGUF_TYPE_BOOL, bool(spec.get("qwen4exp.moe_rule.renorm", True)))
    if "qwen4exp.moe_rule.k_min" in spec:
        kv_updates["qwen4exp.moe_rule.k_min"] = (GGUF_TYPE_UINT32, int(spec["qwen4exp.moe_rule.k_min"]))
    if "qwen4exp.moe_rule.k_max" in spec:
        kv_updates["qwen4exp.moe_rule.k_max"] = (GGUF_TYPE_UINT32, int(spec["qwen4exp.moe_rule.k_max"]))
    if "qwen4exp.moe_rule.base_k" in spec:
        kv_updates["qwen4exp.moe_rule.base_k"] = (GGUF_TYPE_UINT32, int(spec["qwen4exp.moe_rule.base_k"]))
    if "qwen4exp.moe_rule.k" in spec:
        kv_updates["qwen4exp.moe_rule.k"] = (GGUF_TYPE_UINT32, int(spec["qwen4exp.moe_rule.k"]))
    if "qwen4exp.moe_rule.tau" in spec:
        kv_updates["qwen4exp.moe_rule.tau"] = (GGUF_TYPE_FLOAT32, float(spec["qwen4exp.moe_rule.tau"]))
    if "qwen4exp.moe_rule.tau_add" in spec:
        kv_updates["qwen4exp.moe_rule.tau_add"] = (GGUF_TYPE_FLOAT32, float(spec["qwen4exp.moe_rule.tau_add"]))
    if set_expert_used_count is not None:
        kv_updates["qwen4exp.expert_used_count"] = (GGUF_TYPE_UINT32, int(set_expert_used_count))

    if "blk_ffn_moe_k" in spec:
        for il, k_val in enumerate(spec["blk_ffn_moe_k"]):
            arr = np.atleast_1d(np.asarray(k_val, dtype=np.int32))
            extra_tensors.append((f"blk.{il}.ffn_moe_k", (int(arr.size),), GGML_TYPE_I32, arr.tobytes()))

    if "blk_ffn_moe_tau" in spec:
        for il, t_val in enumerate(spec["blk_ffn_moe_tau"]):
            arr = np.atleast_1d(np.asarray(t_val, dtype=np.float32))
            extra_tensors.append((f"blk.{il}.ffn_moe_tau", (int(arr.size),), GGML_TYPE_F32, arr.tobytes()))

    if tensors_path is not None and Path(tensors_path).is_file():
        td = torch.load(tensors_path, map_location="cpu", weights_only=False)
        for name, tensor in sorted(td.items()):
            arr = tensor.detach().cpu().float().contiguous().numpy()
            if arr.ndim == 1:
                ne = (int(arr.shape[0]),)
            elif arr.ndim == 2:
                # ggml ne[0] is fastest-varying (n_embd), ne[1] is rows (2)
                ne = (int(arr.shape[1]), int(arr.shape[0]))
            else:
                raise ValueError(f"Unsupported tensor ndim={arr.ndim} for {name}")
            extra_tensors.append((str(name), ne, GGML_TYPE_F32, arr.tobytes()))

    out_gguf = Path(out_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    patch_gguf_file(Path(in_gguf), out_gguf, kv_updates=kv_updates, extra_tensors=extra_tensors)
    return {
        "in_gguf": str(in_gguf),
        "out_gguf": str(out_gguf),
        "rule": rule_name,
        "n_kv_updates": len(kv_updates),
        "n_extra_tensors": len(extra_tensors),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-gguf", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--tensors", type=Path, default=None)
    ap.add_argument("--expert-used-count", type=int, default=None, help="Optionally raise qwen4exp.expert_used_count to k_max")
    ap.add_argument("--out-gguf", type=Path, required=True)
    a = ap.parse_args(argv)
    info = patch_from_rule_spec(
        a.in_gguf, a.spec, a.out_gguf, tensors_path=a.tensors, set_expert_used_count=a.expert_used_count
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
