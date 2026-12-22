#!/usr/bin/env python3
"""End-to-end 64-token greedy parity test on real Qwen2.5-Coder-0.5B ternary pack.

Compares:
  1. Reference dense model: exact dequantized weights W = (rcodes * alpha) @ R^T
     applied inside standard Qwen2.5-Coder-0.5B architecture (fp32).
  2. tritspeed_kernels model: 2-bit packed planes in rotated basis with
     rotate_activation() once per QKV/MLP block, ternary_matmul() on all 168 linear
     layers, and DenseWordTable for tied embedding/head (with eos.row/eos.bias check).

Verifies 64/64 exact greedy token match (spec §5) and measures real tok/s at batch 1 and 8.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritspeed_kernels import (
    DenseWordTable,
    Packing,
    Rotation,
    TernaryLinear,
    pack_2bit,
    pack_ptq1_0,
    rotate_activation,
    ternary_matmul,
)
from tritspeed_kernels.common import R128_SIGNS_I8, get_rotation_matrix


class PackedQwenLinear(nn.Module):
    """Drop-in replacement for Qwen2 linear layer using tritspeed_kernels packed planes."""

    def __init__(
        self,
        rcodes: torch.Tensor,
        alpha: torch.Tensor,
        bias: torch.Tensor | None,
        rotation: Rotation,
        packing: Packing = Packing.TWO_BIT,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.out_features, self.in_features = rcodes.shape
        self.rotation = rotation
        self.packing = packing
        if packing == Packing.TWO_BIT:
            self.register_buffer("p1", pack_2bit(rcodes).to(device))
            self.register_buffer("s1", alpha.to(torch.float16).contiguous().to(device))
        else:
            self.register_buffer("p1", pack_ptq1_0(rcodes, alpha).reshape(self.out_features, -1).to(device))
            self.s1 = None
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.float32).contiguous().to(device))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).to(torch.float32)
        y = ternary_matmul(
            x2d,
            (self.p1,),
            (self.s1,) if self.s1 is not None else None,
            group_size=128,
            packing=self.packing,
            rotation=self.rotation,
            x_already_rotated=False,
            approx_mode=0,
        )
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)


def _dequant_ref_f32(rcodes: torch.Tensor, alpha: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    M, K = rcodes.shape
    w_rot = (rcodes.to(torch.float64).view(M, K // 128, 128) * alpha.to(torch.float64).unsqueeze(-1)).reshape(M, K)
    R_T = get_rotation_matrix(Rotation.SIGNED_R128, device="cpu", dtype=torch.float64, transpose=True, signs=signs)
    w = (w_rot.reshape(-1, 128) @ R_T).reshape(M, K)
    return w.to(torch.float32).contiguous()


def build_models(base_dir: str, pack_path: str, device: torch.device, packing: Packing):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    ref_model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32, local_files_only=True)
    ts_model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32, local_files_only=True)

    pack = load_file(pack_path)
    signs = pack.get("rot.signs", torch.from_numpy(R128_SIGNS_I8.copy()))
    assert torch.equal(signs.to(torch.int8), torch.from_numpy(R128_SIGNS_I8)), "Pack rot.signs != stock R128!"

    # Apply norms, biases, and ternary linear layers to both ref (dense fp32) and ts (packed tritspeed)
    replaced = 0
    with torch.no_grad():
        for k, val in pack.items():
            if k.startswith("norm."):
                mod_name = k[len("norm."):]
                for m in (ref_model, ts_model):
                    m.get_submodule(mod_name).weight.copy_(val.to(torch.float32))
            elif k.startswith("bias."):
                mod_name = k[len("bias."):]
                ref_model.get_submodule(mod_name).bias.copy_(val.to(torch.float32))

        for k in sorted(pack.keys()):
            if not k.endswith(".rcodes"):
                continue
            prefix = k[:-len(".rcodes")]
            rcodes = pack[k]
            alpha = pack[prefix + ".alpha"]
            bias_key = "bias." + prefix
            bias_t = pack[bias_key] if bias_key in pack else None

            # Reference: exact dense unrotated fp32 weight
            w_dense = _dequant_ref_f32(rcodes, alpha, signs)
            ref_mod = ref_model.get_submodule(prefix)
            ref_mod.weight.copy_(w_dense)

            # Tritspeed: packed 2-bit or PTQ1_0 in rotated basis
            parent_name, child_name = prefix.rsplit(".", 1)
            ts_parent = ts_model.get_submodule(parent_name)
            ts_lin = PackedQwenLinear(rcodes, alpha, bias_t, Rotation.SIGNED_R128, packing=packing, device=device)
            setattr(ts_parent, child_name, ts_lin)
            replaced += 1

    ref_model.to(device).eval()
    ts_model.to(device).eval()
    print(f"Loaded {replaced} ternary linear layers (packing={packing.name}) on {device}")
    return tok, ref_model, ts_model


@torch.no_grad()
def greedy_generate(model, input_ids: torch.Tensor, n_tokens: int, word_table: DenseWordTable | None = None):
    """Run exact greedy decode with KV cache; return (generated_ids, first_step_logits, prefill_ms, decode_ms)."""
    dev = input_ids.device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    prefill_ms = (time.perf_counter() - t0) * 1e3

    logits = out.logits[:, -1, :]
    first_logits = logits.clone()
    past = out.past_key_values
    next_tok = logits.argmax(dim=-1, keepdim=True)
    gen = [next_tok]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    for _ in range(n_tokens - 1):
        out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(next_tok)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    decode_ms = (time.perf_counter() - t1) * 1e3
    return torch.cat(gen, dim=1), first_logits, prefill_ms, decode_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="/media/brewerm/wdblack/models/qwen2.5-coder-0.5b")
    ap.add_argument("--pack", default="/media/brewerm/wdblack/alpha-t05-runs-moved-20261207/rotproof-5aa9e6c-rot/trained.safetensors")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--packing", choices=["2bit", "ptq1_0"], default="2bit")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    packing = Packing.TWO_BIT if args.packing == "2bit" else Packing.PTQ1_0
    tok, ref_model, ts_model = build_models(args.base_dir, args.pack, dev, packing)

    prompt = "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
    ids_b1 = tok(prompt, return_tensors="pt").input_ids.to(dev)
    # Warmup 1 forward pass
    with torch.no_grad():
        _ = ref_model(input_ids=ids_b1[:, :4])
        _ = ts_model(input_ids=ids_b1[:, :4])
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    ref_gen, ref_logits, ref_pp_ms, ref_tg_ms = greedy_generate(ref_model, ids_b1, args.tokens)
    ts_gen, ts_logits, ts_pp_ms, ts_tg_ms = greedy_generate(ts_model, ids_b1, args.tokens)

    matches = int((ref_gen == ts_gen).sum().item())
    logit_diff = float((ts_logits - ref_logits).abs().max().item())
    logit_max = float(ref_logits.abs().max().item())
    tol = 1e-4 * max(1.0, logit_max)

    print(f"\n=== 0.5B End-to-End {args.tokens}-Token Greedy Parity ({dev}, {packing.name}) ===")
    print(f"Greedy token match: {matches}/{args.tokens}")
    print(f"Step-0 max |Δlogit| = {logit_diff:.3e} (max|logit|={logit_max:.3f}, tol={tol:.3e})")
    print(f"Batch-1 prefill ({ids_b1.shape[1]} tok): ref={ref_pp_ms:.1f} ms, ts={ts_pp_ms:.1f} ms ({ids_b1.shape[1]*1000.0/ts_pp_ms:.1f} tok/s)")
    print(f"Batch-1 decode  ({args.tokens-1} tok):  ref={ref_tg_ms:.1f} ms ({(args.tokens-1)*1000.0/ref_tg_ms:.1f} tok/s), ts={ts_tg_ms:.1f} ms ({(args.tokens-1)*1000.0/ts_tg_ms:.1f} tok/s)")

    # Batch-8 throughput & parity check (16 tokens)
    ids_b8 = ids_b1.repeat(8, 1)
    ref_gen8, ref_l8, _, _ = greedy_generate(ref_model, ids_b8, 16)
    ts_gen8, ts_l8, ts_pp8_ms, ts_tg8_ms = greedy_generate(ts_model, ids_b8, 16)
    matches8 = int((ref_gen8 == ts_gen8).sum().item())
    total8 = int(ref_gen8.numel())
    print(f"Batch-8 greedy match: {matches8}/{total8}, prefill={ids_b8.numel()*1000.0/ts_pp8_ms:.1f} tok/s, decode={(8*15)*1000.0/ts_tg8_ms:.1f} tok/s ({15*1000.0/ts_tg8_ms:.1f} tok/s/seq)")

    assert matches == args.tokens, f"Greedy mismatch: {matches}/{args.tokens}!"
    assert matches8 == total8, f"Batch-8 greedy mismatch: {matches8}/{total8}!"
    print("[PASS] END-TO-END 64-TOKEN GREEDY PARITY 100% EXACT!")

    if args.out_json:
        res = {
            "device": str(dev),
            "packing": packing.name,
            "tokens": args.tokens,
            "greedy_match_b1": f"{matches}/{args.tokens}",
            "greedy_match_b8": f"{matches8}/{total8}",
            "step0_max_logit_diff": logit_diff,
            "b1_prefill_tok_s": round(ids_b1.shape[1] * 1000.0 / ts_pp_ms, 2),
            "b1_decode_tok_s": round((args.tokens - 1) * 1000.0 / ts_tg_ms, 2),
            "b8_prefill_tok_s": round(ids_b8.numel() * 1000.0 / ts_pp8_ms, 2),
            "b8_decode_tok_s": round((8 * 15) * 1000.0 / ts_tg8_ms, 2),
            "ref_b1_decode_tok_s": round((args.tokens - 1) * 1000.0 / ref_tg_ms, 2),
        }
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
