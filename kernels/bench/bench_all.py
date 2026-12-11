#!/usr/bin/env python3
"""Comprehensive benchmark suite for tritspeed Sections A-E (CPU & CUDA).

Reports:
- tokens/sec at batch 1 and batch 8, prefill (L=128) and decode (L=1) separately
- per-layer time breakdown: attention / router / experts / shared (+ word table)
- peak memory (CPU RSS / CUDA peak allocated)
- hardware, build flags, and GPU sharing status

Models benchmarked (exact spec §2 shapes):
  1. 0.5B (Qwen2.5-Coder-0.5B): D=896, MLP=4864, 24 layers, 14q/2kv x 64, V=151936
  2. MiniCPM5-15B-A2.5B: D=2048, 1 dense + 27 MoE layers, 160x512 top-16 + shared
     plus neuron splits W=2 (320x256 top-32), W=4 (640x128 top-64), W=8 (1280x64 top-128, G=64)
  3. Qwen4-35B-A3B: D=2048, 40 MoE layers, 256x512 top-8 + sigmoid-gated shared
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritspeed_kernels import (
    DenseWordTable,
    ExpertStoreReader,
    ExpertStoreWriter,
    ExpertWeights,
    PackedV5WordTable,
    Packing,
    Rotation,
    SharedExpertWeights,
    decode_expert_block,
    decode_planes,
    fp32_router,
    gathered_moe_forward,
    pack_2bit,
    pack_ptq1_0,
    pack_tsv5,
    rotate_activation,
    save_tsv5,
    load_tsv5,
    shared_expert_forward,
    ternary_matmul,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(fn, device: torch.device, warmup: int = 3, iters: int = 10) -> float:
    """Return median latency in milliseconds."""
    for _ in range(warmup):
        fn()
    _sync(device)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


def _make_2plane(out_dim: int, in_dim: int, group_size: int, device: torch.device, g: torch.Generator):
    t1 = torch.randint(-1, 2, (out_dim, in_dim), generator=g, dtype=torch.int8)
    t2 = torch.randint(-1, 2, (out_dim, in_dim), generator=g, dtype=torch.int8)
    p1 = pack_2bit(t1).to(device)
    p2 = pack_2bit(t2).to(device)
    s1 = (torch.rand((out_dim, in_dim // group_size), generator=g) * 0.02 + 0.01).to(torch.float16).to(device)
    s2 = (torch.rand((out_dim, in_dim // group_size), generator=g) * 0.007 + 0.003).to(torch.float16).to(device)
    return (p1, p2), (s1, s2)


def _make_moe_experts(
    E: int, D: int, I: int, group_size: int, device: torch.device, g: torch.Generator,
    rotation: Rotation = Rotation.SIGNED_R128, down_group_size: int | None = None,
) -> ExpertWeights:
    dg = down_group_size or min(group_size, I)
    def mk(o: int, i: int, gs: int):
        t1 = torch.randint(-1, 2, (E, o, i), generator=g, dtype=torch.int8)
        t2 = torch.randint(-1, 2, (E, o, i), generator=g, dtype=torch.int8)
        p1 = pack_2bit(t1).to(device)
        p2 = pack_2bit(t2).to(device)
        s1 = (torch.rand((E, o, i // gs), generator=g) * 0.02 + 0.01).to(torch.float16).to(device)
        s2 = (torch.rand((E, o, i // gs), generator=g) * 0.007 + 0.003).to(torch.float16).to(device)
        return (p1, p2), (s1, s2)

    gp, gs = mk(I, D, group_size)
    up, us = mk(I, D, group_size)
    dp, ds = mk(D, I, dg)
    down_rot = rotation if (I % 128 == 0) else Rotation.NONE
    return ExpertWeights(
        gate_p=gp,
        gate_s=gs,
        up_p=up,
        up_s=us,
        down_p=dp,
        down_s=ds,
        group_size=group_size,
        down_group_size=dg,
        planes_per_expert=2,
        rotation=rotation,
        down_rotation=down_rot,
    )


def _peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _detect_gpu_shared() -> dict:
    info = {"gpu_present": torch.cuda.is_available(), "gpu_shared": False, "other_gpu_procs": []}
    if not torch.cuda.is_available():
        return info
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        )
        my_pid = os.getpid()
        procs = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if parts and parts[0].isdigit() and int(parts[0]) != my_pid:
                procs.append(line.strip())
        # Also check GPU util if unified memory (GB10 reports [N/A] on compute apps sometimes)
        util = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        info["other_gpu_procs"] = procs
        info["gpu_util_before"] = util
        info["gpu_shared"] = len(procs) > 0 or (util.replace("%", "").strip().isdigit() and int(util.replace("%", "").strip()) > 10)
    except Exception as e:
        info["gpu_probe_err"] = str(e)
    return info


def bench_0p5b(device: torch.device, iters: int = 8, approx_mode: int = 0) -> dict:
    """Qwen2.5-Coder-0.5B: D=896, MLP=4864, 24 layers, 14q/2kv x 64, V=151936."""
    g = torch.Generator().manual_seed(101)
    D, MLP, n_layers = 896, 4864, 24
    n_q, n_kv, hd = 14, 2, 64
    kv_dim = n_kv * hd
    V = 151936

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    qp, qs = _make_2plane(D, D, 128, device, g)
    kp, ks = _make_2plane(kv_dim, D, 128, device, g)
    vp, vs = _make_2plane(kv_dim, D, 128, device, g)
    op, os_ = _make_2plane(D, D, 128, device, g)
    gp, gs = _make_2plane(MLP, D, 128, device, g)
    up, us = _make_2plane(MLP, D, 128, device, g)
    dp, ds = _make_2plane(D, MLP, 128, device, g)

    # Dense fp32 tied head + eos.row
    emb = torch.randn((V, D), generator=g, dtype=torch.float32).to(device) * 0.02
    eos_row = torch.randn((D,), generator=g, dtype=torch.float32).to(device) * 0.02
    wt = DenseWordTable(emb, eos_row=eos_row, eos_bias=0.1, eos_token_id=151643)

    results = {"model": "Qwen2.5-Coder-0.5B (2-plane 2-bit)", "layers": n_layers, "approx_mode": approx_mode, "runs": {}}

    for mode, seq_len in (("decode", 1), ("prefill", 128)):
        for batch in (1, 8):
            N = batch * seq_len
            x = torch.randn((N, D), generator=g, dtype=torch.float32).to(device)
            # KV cache for decode at ctx=128
            kv_len = 128 if mode == "decode" else seq_len
            k_cache = torch.randn((batch, n_kv, kv_len, hd), generator=g, dtype=torch.float32).to(device)
            v_cache = torch.randn((batch, n_kv, kv_len, hd), generator=g, dtype=torch.float32).to(device)

            def run_attn():
                xr = rotate_activation(x, Rotation.SIGNED_R128)
                q = ternary_matmul(xr, qp, qs, x_already_rotated=True, approx_mode=approx_mode)
                k = ternary_matmul(xr, kp, ks, x_already_rotated=True, approx_mode=approx_mode)
                v = ternary_matmul(xr, vp, vs, x_already_rotated=True, approx_mode=approx_mode)
                qh = q.view(batch, seq_len, n_q, hd).transpose(1, 2)
                if mode == "prefill":
                    kh = k.view(batch, seq_len, n_kv, hd).transpose(1, 2).repeat_interleave(n_q // n_kv, dim=1)
                    vh = v.view(batch, seq_len, n_kv, hd).transpose(1, 2).repeat_interleave(n_q // n_kv, dim=1)
                    a = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
                else:
                    kh = k_cache.repeat_interleave(n_q // n_kv, dim=1)
                    vh = v_cache.repeat_interleave(n_q // n_kv, dim=1)
                    a = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
                a_flat = a.transpose(1, 2).contiguous().view(N, D)
                return ternary_matmul(a_flat, op, os_, rotation=Rotation.SIGNED_R128, approx_mode=approx_mode)

            def run_mlp():
                xr = rotate_activation(x, Rotation.SIGNED_R128)
                gt = ternary_matmul(xr, gp, gs, x_already_rotated=True, approx_mode=approx_mode)
                ut = ternary_matmul(xr, up, us, x_already_rotated=True, approx_mode=approx_mode)
                mid = F.silu(gt) * ut
                return ternary_matmul(mid, dp, ds, rotation=Rotation.SIGNED_R128, approx_mode=approx_mode)

            # Head runs only on last token per batch element for decode, or last token in prefill
            x_last = x[:batch]
            def run_head():
                return wt.logits(x_last, vocab_chunk_size=16384)

            t_attn = _time_fn(run_attn, device, warmup=2, iters=iters)
            t_mlp = _time_fn(run_mlp, device, warmup=2, iters=iters)
            t_head = _time_fn(run_head, device, warmup=2, iters=max(3, iters // 2))

            layer_ms = t_attn + t_mlp
            total_ms = layer_ms * n_layers + t_head
            tok_s = (N / total_ms) * 1000.0
            results["runs"][f"{mode}_b{batch}"] = {
                "tokens": N,
                "layer_ms": round(layer_ms, 3),
                "attn_ms": round(t_attn, 3),
                "router_ms": 0.0,
                "experts_ms": round(t_mlp, 3),
                "shared_ms": 0.0,
                "head_ms": round(t_head, 3),
                "total_ms": round(total_ms, 3),
                "tok_s": round(tok_s, 2),
                "tok_s_per_seq": round(tok_s / batch, 2),
            }

    results["peak_mem_mb"] = round(_peak_mem_mb(device), 1)
    # Free large embedding
    del emb, wt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def bench_moe_model(
    name: str,
    device: torch.device,
    *,
    D: int,
    n_moe_layers: int,
    n_dense_layers: int,
    E: int,
    I: int,
    top_k: int,
    group_size: int,
    shared_width: int,
    shared_sigmoid_gate: bool,
    router_activation: str,
    router_bias: bool,
    n_q: int,
    n_kv: int,
    hd: int,
    iters: int = 6,
    approx_mode: int = 0,
    decode_only: bool = False,
) -> dict:
    g = torch.Generator().manual_seed(202)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Attention projections
    q_out = n_q * hd
    kv_out = n_kv * hd
    qp, qs = _make_2plane(q_out, D, 128, device, g)
    kp, ks = _make_2plane(kv_out, D, 128, device, g)
    vp, vs = _make_2plane(kv_out, D, 128, device, g)
    op, os_ = _make_2plane(D, q_out, 128, device, g)

    # Router (strict fp32)
    router_w = (torch.randn((E, D), generator=g, dtype=torch.float32) * 0.02).to(device)
    router_b = (torch.randn((E,), generator=g, dtype=torch.float32) * 0.01).to(device) if router_bias else None

    # Routed experts (single layer instantiated)
    experts = _make_moe_experts(E, D, I, group_size, device, g, rotation=Rotation.SIGNED_R128)

    # Shared expert
    sgp, sgs = _make_2plane(shared_width, D, 128, device, g)
    sup, sus = _make_2plane(shared_width, D, 128, device, g)
    sdp, sds = _make_2plane(D, shared_width, 128, device, g)
    shared_exp = SharedExpertWeights(
        gate_p=sgp, gate_s=sgs, up_p=sup, up_s=sus, down_p=sdp, down_s=sds,
        group_size=128, rotation=Rotation.SIGNED_R128,
    )
    sh_gate = (torch.randn((D,), generator=g, dtype=torch.float32) * 0.02).to(device) if shared_sigmoid_gate else None

    results = {
        "model": name,
        "D": D, "E": E, "I": I, "top_k": top_k, "group_size": group_size,
        "n_moe_layers": n_moe_layers, "n_dense_layers": n_dense_layers,
        "approx_mode": approx_mode,
        "runs": {},
    }

    prefill_len = 16 if device.type == "cpu" else 128
    modes = (("decode", 1),) if decode_only else (("decode", 1), ("prefill", prefill_len))
    for mode, seq_len in modes:
        for batch in (1, 8):
            N = batch * seq_len
            x = torch.randn((N, D), generator=g, dtype=torch.float32).to(device)
            kv_len = 128 if mode == "decode" else seq_len
            k_cache = torch.randn((batch, n_kv, kv_len, hd), generator=g, dtype=torch.float32).to(device)
            v_cache = torch.randn((batch, n_kv, kv_len, hd), generator=g, dtype=torch.float32).to(device)

            def run_attn():
                xr = rotate_activation(x, Rotation.SIGNED_R128)
                q = ternary_matmul(xr, qp, qs, x_already_rotated=True, approx_mode=approx_mode)
                k = ternary_matmul(xr, kp, ks, x_already_rotated=True, approx_mode=approx_mode)
                v = ternary_matmul(xr, vp, vs, x_already_rotated=True, approx_mode=approx_mode)
                qh = q.view(batch, seq_len, n_q, hd).transpose(1, 2)
                if mode == "prefill":
                    kh = k.view(batch, seq_len, n_kv, hd).transpose(1, 2).repeat_interleave(n_q // n_kv, dim=1)
                    vh = v.view(batch, seq_len, n_kv, hd).transpose(1, 2).repeat_interleave(n_q // n_kv, dim=1)
                    a = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
                else:
                    kh = k_cache.repeat_interleave(n_q // n_kv, dim=1)
                    vh = v_cache.repeat_interleave(n_q // n_kv, dim=1)
                    a = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
                a_flat = a.transpose(1, 2).contiguous().view(N, q_out)
                return ternary_matmul(a_flat, op, os_, rotation=Rotation.SIGNED_R128, approx_mode=approx_mode)

            def run_router():
                return fp32_router(
                    x, router_w, bias=router_b, top_k=top_k,
                    activation=router_activation, norm_topk_prob=True,
                    routed_scaling_factor=3.66 if router_bias else 1.0,
                    tie_rule="stable",
                )

            topk_idx, topk_w = run_router()
            _sync(device)

            def run_experts():
                return gathered_moe_forward(x, experts, topk_idx, topk_w, approx_mode=approx_mode)

            def run_shared():
                return shared_expert_forward(x, shared_exp, sigmoid_gate_weight=sh_gate)

            cur_iters = iters if mode == "decode" else max(3, iters // 2)
            t_attn = _time_fn(run_attn, device, warmup=2, iters=cur_iters)
            t_router = _time_fn(run_router, device, warmup=2, iters=cur_iters)
            t_experts = _time_fn(run_experts, device, warmup=2, iters=cur_iters)
            t_shared = _time_fn(run_shared, device, warmup=2, iters=cur_iters)

            layer_ms = t_attn + t_router + t_experts + t_shared
            total_layers = n_moe_layers + n_dense_layers
            total_ms = layer_ms * total_layers
            tok_s = (N / total_ms) * 1000.0
            results["runs"][f"{mode}_b{batch}"] = {
                "tokens": N,
                "layer_ms": round(layer_ms, 3),
                "attn_ms": round(t_attn, 3),
                "router_ms": round(t_router, 3),
                "experts_ms": round(t_experts, 3),
                "shared_ms": round(t_shared, 3),
                "total_ms": round(total_ms, 3),
                "tok_s": round(tok_s, 2),
                "tok_s_per_seq": round(tok_s / batch, 2),
            }

    results["peak_mem_mb"] = round(_peak_mem_mb(device), 1)
    del experts, shared_exp
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def bench_decode_and_ssd(device: torch.device, ssd_dir: str | None = None) -> dict:
    """Microbenchmark Section A decode (2-bit 2-plane & PTQ1_0) and Section E O_DIRECT SSD."""
    g = torch.Generator().manual_seed(303)
    out = {}

    # Section A: 2048x2048 2-plane 2-bit decode to fp16/bf16/fp32
    (p1, p2), (s1, s2) = _make_2plane(2048, 2048, 128, device, g)
    packed_bytes = p1.numel() + p2.numel() + (s1.numel() + s2.numel()) * 2
    for dt_name, dt in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        out_bytes = 2048 * 2048 * torch.tensor([], dtype=dt).element_size()
        ms = _time_fn(lambda: decode_planes(p1, s1, p2, s2, group_size=128, out_dtype=dt), device, warmup=3, iters=10)
        bw_gbs = ((packed_bytes + out_bytes) / (ms * 1e-3)) / 1e9
        out[f"decode_2bit_2p_2048x2048_{dt_name}"] = {"ms": round(ms, 3), "eff_gbs": round(bw_gbs, 2)}

    # Section A: PTQ1_0 4864x896 2-plane decode
    t1 = torch.randint(-1, 2, (4864, 896), generator=g, dtype=torch.int8)
    t2 = torch.randint(-1, 2, (4864, 896), generator=g, dtype=torch.int8)
    a1 = (torch.rand((4864, 7), generator=g) * 0.02 + 0.01).to(torch.float16)
    a2 = (torch.rand((4864, 7), generator=g) * 0.007 + 0.003).to(torch.float16)
    b1 = pack_ptq1_0(t1, a1).to(device)
    b2 = pack_ptq1_0(t2, a2).to(device)
    ms_ptq = _time_fn(
        lambda: decode_planes(b1, None, b2, None, group_size=128, packing=Packing.PTQ1_0, out_dtype=torch.float16, rows=4864, cols=896),
        device, warmup=3, iters=10,
    )
    ptq_bytes = b1.numel() + b2.numel() + 4864 * 896 * 2
    out["decode_ptq1_0_2p_4864x896_fp16"] = {"ms": round(ms_ptq, 3), "eff_gbs": round((ptq_bytes / (ms_ptq * 1e-3)) / 1e9, 2)}

    # Section E: SSD O_DIRECT store benchmark (only on CPU pass, 16 experts of MiniCPM5 2048x512 = ~1.6 MiB each)
    if ssd_dir is not None:
        tmp_path = Path(ssd_dir) / f"_ts_bench_{os.getpid()}.tses"
        try:
            D, I, E_n = 2048, 512, 16
            w = ExpertStoreWriter(tmp_path)
            for e in range(E_n):
                gp, gs = _make_2plane(I, D, 128, torch.device("cpu"), g)
                up, us = _make_2plane(I, D, 128, torch.device("cpu"), g)
                dp, ds = _make_2plane(D, I, 128, torch.device("cpu"), g)
                w.add_expert(0, e, gp, gs, up, us, dp, ds, hidden_dim=D, expert_width=I, group_size=128, popularity_rank=e)
            w.finalize(sort_by_popularity=True)
            with ExpertStoreReader(tmp_path, use_o_direct=True, num_io_threads=4, pool_slots=32) as rdr:
                blk0 = rdr.read_expert(0, 0)
                blk_mb = blk0.block_bytes / (1024.0 * 1024.0)
                t_s = _time_fn(lambda: rdr.read_expert(0, 3), torch.device("cpu"), warmup=2, iters=12)
                pairs = [(0, i) for i in range(8)]
                t_b8 = _time_fn(lambda: rdr.read_experts_batch(pairs), torch.device("cpu"), warmup=2, iters=8)
                t_dec = _time_fn(lambda: decode_expert_block(blk0, out_dtype=torch.float16), torch.device("cpu"), warmup=2, iters=8)
                out["ssd_o_direct"] = {
                    "dir": ssd_dir,
                    "using_o_direct": bool(rdr.using_o_direct),
                    "expert_block_mib": round(blk_mb, 3),
                    "single_ms": round(t_s, 3),
                    "single_mbs": round((blk0.block_bytes / (t_s * 1e-3)) / 1e6, 1),
                    "batch8_qd4_ms": round(t_b8, 3),
                    "batch8_qd4_mbs": round((8 * blk0.block_bytes / (t_b8 * 1e-3)) / 1e6, 1),
                    "decode_expert_fp16_ms": round(t_dec, 3),
                }
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda", "both"], default="cpu")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--ssd-dir", type=str, default=None)
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--include-splits", action="store_true", help="Benchmark W=2, W=4, W=8 MiniCPM5 splits")
    args = ap.parse_args()

    devices = []
    if args.device in ("cpu", "both"):
        devices.append(torch.device("cpu"))
    if args.device in ("cuda", "both"):
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        else:
            print("WARNING: CUDA not available, skipping cuda", file=sys.stderr)

    report = {
        "host": platform.node(),
        "arch": platform.machine(),
        "torch": torch.__version__,
        "gpu_status": _detect_gpu_shared(),
        "devices": {},
    }

    for dev in devices:
        print(f"\n==================== BENCHMARKING ON {dev} ({platform.node()} / {platform.machine()}) ====================")
        dev_res = {}
        dev_res["micro"] = bench_decode_and_ssd(dev, ssd_dir=args.ssd_dir if dev.type == "cpu" else None)
        print("Microbenchmarks:", json.dumps(dev_res["micro"], indent=2))

        # 1. 0.5B
        dev_res["qwen_0p5b"] = bench_0p5b(dev, iters=args.iters, approx_mode=0)
        print("0.5B:", json.dumps(dev_res["qwen_0p5b"]["runs"], indent=2))

        # 2. MiniCPM5-15B-A2.5B (W=1: 160x512 top-16)
        dev_res["minicpm5_w1"] = bench_moe_model(
            "MiniCPM5-15B-A2.5B (W=1, 160x512, top-16)", dev,
            D=2048, n_moe_layers=27, n_dense_layers=1, E=160, I=512, top_k=16,
            group_size=128, shared_width=512, shared_sigmoid_gate=False,
            router_activation="sigmoid", router_bias=True, n_q=16, n_kv=4, hd=128,
            iters=args.iters, approx_mode=0,
        )
        print("MiniCPM5 W=1:", json.dumps(dev_res["minicpm5_w1"]["runs"], indent=2))

        # 3. Qwen4-35B-A3B (256x512 top-8 + sigmoid-gated shared)
        dev_res["qwen4_35b_w1"] = bench_moe_model(
            "Qwen4-35B-A3B (W=1, 256x512, top-8 + gated shared)", dev,
            D=2048, n_moe_layers=40, n_dense_layers=0, E=256, I=512, top_k=8,
            group_size=128, shared_width=512, shared_sigmoid_gate=True,
            router_activation="softmax", router_bias=False, n_q=16, n_kv=4, hd=128,
            iters=args.iters, approx_mode=0,
        )
        print("Qwen4-35B W=1:", json.dumps(dev_res["qwen4_35b_w1"]["runs"], indent=2))

        if args.include_splits:
            # Neuron splits W=2, W=4, W=8 (MiniCPM5)
            for W, E_s, I_s, k_s, gs_s in (
                (2, 320, 256, 32, 128),
                (4, 640, 128, 64, 128),
                (8, 1280, 64, 128, 64),
            ):
                key = f"minicpm5_w{W}"
                dev_res[key] = bench_moe_model(
                    f"MiniCPM5 split W={W} ({E_s}x{I_s}, top-{k_s}, G={gs_s})", dev,
                    D=2048, n_moe_layers=27, n_dense_layers=1, E=E_s, I=I_s, top_k=k_s,
                    group_size=gs_s, shared_width=512, shared_sigmoid_gate=False,
                    router_activation="sigmoid", router_bias=True, n_q=16, n_kv=4, hd=128,
                    iters=max(3, args.iters // 2), approx_mode=0, decode_only=(dev.type == "cpu"),
                )
                print(f"MiniCPM5 W={W}:", json.dumps(dev_res[key]["runs"], indent=2))

        report["devices"][str(dev)] = dev_res

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved benchmark report to {args.out_json}")


if __name__ == "__main__":
    main()
