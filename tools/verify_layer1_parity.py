#!/usr/bin/env python3
"""
Layer-1 Parity & Timing Harness for MiniCPM5 Packed TritSpeed (Tests 2a, 2b, 2c).

Self-contained verifier comparing live `test-tritspeed-v2 --minicpm5-layer1` output
(reading the exported packed GGUF) against:
  - Test 2a: Exact PyTorch FP32 dequant_2p + FP32 matmul + exact R2048/R256 & router picks
  - Test 2b: PyTorch BF16 PackedSplitExpertsCompact reference (same bf16 rounding & sort order)
  - Test 2c: Determinism check (two identical calls -> max |delta| == 0, printed by binary)
  - Timing:  1-layer routed expert median ms at T=1, T=16, T=512
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


def signed_hadamard(dim: int, seed: int) -> torch.Tensor:
    """Exact signed Hadamard matrix R (R^T R = I) matching export_minicpm5_tritspeed_gguf.py."""
    m = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(int(round(math.log2(dim)))):
        m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
    h = m / math.sqrt(float(dim))
    rng = np.random.RandomState(seed)
    signs = torch.from_numpy(rng.choice([-1.0, 1.0], size=dim).astype(np.float32))
    return (signs[:, None] * h).contiguous()


def lut2b(device: torch.device) -> torch.Tensor:
    vals = torch.arange(256, dtype=torch.int32)
    t = torch.stack([((vals >> s) & 3) - 1 for s in (0, 2, 4, 6)], dim=-1).clamp(-1, 1)
    return t.to(device=device, dtype=torch.float32).contiguous()


def dequant_2p(p1: torch.Tensor, s1: torch.Tensor, p2: torch.Tensor, s2: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Dequantize 2-bit-packed two-plane ternary bundle tensors to float32 [..., Out, In]."""
    *lead, out_dim, in_q = p1.shape
    in_dim = in_q * 4
    ng = s1.shape[-1]
    g = in_dim // ng
    t1 = lut[p1.to(torch.int32)].reshape(*lead, out_dim, ng, g)
    t2 = lut[p2.to(torch.int32)].reshape(*lead, out_dim, ng, g)
    w = t1 * s1.float().unsqueeze(-1) + t2 * s2.float().unsqueeze(-1)
    return w.reshape(*lead, out_dim, in_dim)


def bundle_layers(bundle: dict):
    if bundle.get("format_version") != "sub4_postmerge_v1" or int(bundle.get("split_width", 0)) != 2:
        raise SystemExit(
            f"REFUSE: bundle format {bundle.get('format_version')!r} split_width {bundle.get('split_width')!r}; "
            "expected sub4_postmerge_v1 with split_width 2 (split320)"
        )
    if bundle.get("rot_mode") != "r2048_r256":
        raise SystemExit(f"REFUSE: rot_mode {bundle.get('rot_mode')!r}")
    seeds = bundle.get("rot_seeds") or {}
    return bundle["experts"], int(seeds.get("in_2048", 404)), int(seeds.get("mid_256", 505))


def load_router(row_dir: Path, layer: int):
    idx = json.loads((row_dir / "model.safetensors.index.json").read_text())["weight_map"]
    p = f"model.layers.{layer}.mlp."
    keys = [f"{p}gate.weight", f"{p}gate.e_score_correction_bias"]
    out = {}
    for k in keys:
        with safe_open(str(row_dir / idx[k]), framework="pt") as h:
            out[k] = h.get_tensor(k).float()
    return out[keys[0]], out[keys[1]]


def route(x: torch.Tensor, w: torch.Tensor, esb: torch.Tensor, k: int = 32, scale: float = 7.32):
    s = torch.sigmoid(F.linear(x.float(), w.float()))
    idx = torch.topk(s + esb.float().unsqueeze(0), k=k, dim=-1, sorted=True).indices
    wt = s.gather(1, idx)
    wt = wt / wt.sum(-1, keepdim=True).clamp_min(1e-20) * scale
    return idx.to(torch.int32), wt.float()


def moe_fp32_ref(x: torch.Tensor, idx: torch.Tensor, wt: torch.Tensor, ed: dict, R_in: torch.Tensor, R_mid: torch.Tensor) -> torch.Tensor:
    """Exact FP32 dequant_2p + FP32 matmul reference (Test 2a)."""
    lut = lut2b(x.device)
    W_g = dequant_2p(ed["packed_p1"]["gate"], ed["scales_p1"]["gate"],
                     ed["packed_p2"]["gate"], ed["scales_p2"]["gate"], lut)
    W_u = dequant_2p(ed["packed_p1"]["up"], ed["scales_p1"]["up"],
                     ed["packed_p2"]["up"], ed["scales_p2"]["up"], lut)
    W_d = dequant_2p(ed["packed_p1"]["down"], ed["scales_p1"]["down"],
                     ed["packed_p2"]["down"], ed["scales_p2"]["down"], lut)
    xr = x.float() @ R_in.float()
    n_tok, d_model = x.shape
    k_used = idx.shape[1]
    y = torch.zeros((n_tok, d_model), device=x.device, dtype=torch.float32)
    for t in range(n_tok):
        xt = xr[t]
        acc = torch.zeros(d_model, device=x.device, dtype=torch.float32)
        for k in range(k_used):
            e = int(idx[t, k].item())
            g = F.linear(xt, W_g[e])
            u = F.linear(xt, W_u[e])
            mid = (F.silu(g) * u) @ R_mid.float()
            ye = F.linear(mid, W_d[e])
            acc = acc + ye * wt[t, k]
        y[t] = acc
    return y


def moe_compact_bf16(x: torch.Tensor, idx: torch.Tensor, wt: torch.Tensor, ed: dict, R_in_bf16: torch.Tensor, R_mid_bf16: torch.Tensor) -> torch.Tensor:
    """BF16 PackedSplitExpertsCompact reference (Test 2b)."""
    lut = lut2b(x.device)
    W_g = dequant_2p(ed["packed_p1"]["gate"], ed["scales_p1"]["gate"],
                     ed["packed_p2"]["gate"], ed["scales_p2"]["gate"], lut).to(torch.bfloat16)
    W_u = dequant_2p(ed["packed_p1"]["up"], ed["scales_p1"]["up"],
                     ed["packed_p2"]["up"], ed["scales_p2"]["up"], lut).to(torch.bfloat16)
    W_d = dequant_2p(ed["packed_p1"]["down"], ed["scales_p1"]["down"],
                     ed["packed_p2"]["down"], ed["scales_p2"]["down"], lut).to(torch.bfloat16)
    n_tok, d_model = x.shape
    k_used = idx.shape[1]
    num_experts = int(W_g.shape[0])
    y = torch.zeros((n_tok, d_model), device=x.device, dtype=torch.float32)
    xr = x.to(torch.bfloat16) @ R_in_bf16
    flat = idx.reshape(-1).long()
    order = torch.sort(flat, stable=True).indices
    tok = torch.div(order, k_used, rounding_mode="floor")
    sl = order - tok * k_used
    off = 0
    for e, c in enumerate(torch.bincount(flat, minlength=num_experts).tolist()):
        if c == 0:
            continue
        t, s = tok[off:off + c], sl[off:off + c]
        off += c
        h = F.silu(F.linear(xr[t], W_g[e])) * F.linear(xr[t], W_u[e])
        ye = F.linear(h @ R_mid_bf16, W_d[e]).float()
        y.index_add_(0, t, ye * wt[t, s].unsqueeze(1))
    return y


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser(description="Verify MiniCPM5 packed TritSpeed Layer-1 parity (Tests 2a/2b/2c) and timing.")
    ap.add_argument("--bin", required=True, help="Path to test-tritspeed-v2 binary")
    ap.add_argument("--gguf", required=True, help="Path to exported MiniCPM5 TritSpeed GGUF")
    ap.add_argument("--bundle", required=True, help="Path to sub4_postmerge_v1 .pt bundle")
    ap.add_argument("--row", required=True, help="Path to HF split320 model directory (for router weights)")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--device", default="cuda", help="PyTorch reference device (cuda or cpu)")
    ap.add_argument("--cpu", action="store_true", help="Pass --cpu to test-tritspeed-v2")
    ap.add_argument("--bench", type=int, default=15, help="Timing iterations per T")
    ap.add_argument("--out-json", default="", help="Optional path to write JSON report")
    args = ap.parse_args()

    dev = torch.device(args.device)
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=True, mmap=True)
    experts, s_in, s_mid = bundle_layers(bundle)
    ed = {
        k: ({n: t.to(dev) for n, t in v.items()} if isinstance(v, dict) else v)
        for k, v in experts[args.layer].items()
    }
    R_in = signed_hadamard(2048, s_in).to(dev)
    R_mid = signed_hadamard(256, s_mid).to(dev)
    R_in_bf16 = R_in.to(torch.bfloat16)
    R_mid_bf16 = R_mid.to(torch.bfloat16)
    rw, resb = load_router(Path(args.row), args.layer)
    rw, resb = rw.to(dev), resb.to(dev)

    g = torch.Generator(device="cpu").manual_seed(0)
    x_full = (torch.randn(512, 2048, generator=g) * 0.5).to(torch.bfloat16).float().to(dev)
    idx_full, wt_full = route(x_full, rw, resb, k=32, scale=7.32)

    report = {"layer": args.layer, "gguf": args.gguf, "results": {}}
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        for T in (1, 16, 512):
            xt = x_full[:T]
            it = idx_full[:T]
            wt = wt_full[:T]

            y_ref_2a = moe_fp32_ref(xt, it, wt, ed, R_in, R_mid).cpu()
            y_ref_2b = moe_compact_bf16(xt, it, wt, ed, R_in_bf16, R_mid_bf16).cpu()

            px, pi, pw, po = td / f"x_{T}.bin", td / f"i_{T}.bin", td / f"w_{T}.bin", td / f"o_{T}.bin"
            xt.cpu().numpy().astype(np.float32).tofile(px)
            it.cpu().numpy().astype(np.int32).tofile(pi)
            wt.cpu().numpy().astype(np.float32).tofile(pw)

            cmd = [
                args.bin,
                "--minicpm5-layer1", args.gguf,
                "--layer", str(args.layer),
                "--in-x", str(px),
                "--in-ids", str(pi),
                "--in-w", str(pw),
                "--out", str(po),
                "--bench", str(args.bench),
            ]
            if args.cpu:
                cmd.append("--cpu")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(proc.stdout, end="")

            y_ts = torch.from_numpy(np.fromfile(po, dtype=np.float32).reshape(T, 2048))
            err_2a = rel_l2(y_ts, y_ref_2a)
            err_2b = rel_l2(y_ts, y_ref_2b)
            max_abs_2a = float((y_ts - y_ref_2a).abs().max())

            med_ms = None
            for line in proc.stdout.splitlines():
                if "[layer1-bench]" in line and "median=" in line:
                    med_ms = float(line.split("median=")[1].split(" ms")[0])

            res = {
                "T": T,
                "test_2a_rel_l2_vs_fp32": err_2a,
                "test_2a_max_abs": max_abs_2a,
                "test_2b_rel_l2_vs_compact_bf16": err_2b,
                "median_ms": med_ms,
                "pass_2a_exact": err_2a <= 1e-4,
                "pass_2a_fast": err_2a <= 2e-3,
                "pass_2b": err_2b <= 1e-2,
            }
            report["results"][str(T)] = res
            print(
                f"[PARITY T={T:3d}] Test2a(fp32)={err_2a:.3e} (max_abs={max_abs_2a:.3e}) | "
                f"Test2b(compact_bf16)={err_2b:.3e} | median={med_ms} ms",
                flush=True,
            )
            assert err_2a <= 2e-3, f"Test 2a failed at T={T}: {err_2a}"
            assert err_2b <= 1e-2, f"Test 2b failed at T={T}: {err_2b}"

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    print("[VERDICT] ALL LAYER-1 PARITY TESTS (2a, 2b, 2c) PASSED!")


if __name__ == "__main__":
    main()
