#!/usr/bin/env python3
"""CUDA (GB10 Blackwell + Triton) parity & zero-host-sync verification for Sections A-D."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tritspeed_kernels import (
    DenseWordTable,
    ExpertWeights,
    Packing,
    Rotation,
    SharedExpertWeights,
    decode_planes,
    decode_ptq1_0,
    fp32_router,
    gathered_moe_forward,
    pack_2bit,
    pack_ptq1_0,
    pack_tsv5,
    rotate_activation,
    shared_expert_forward,
    ternary_matmul,
)
from tritspeed_kernels.common import default_vectors_path


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available on this host")
    dev = torch.device("cuda")
    print(f"Running CUDA parity suite on: {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    v = load_file(str(default_vectors_path()))

    # --- Section A on CUDA ---
    p1 = v["A_p1_packed"].to(dev)
    p2 = v["A_p2_packed"].to(dev)
    s1 = v["A_s1_f16"].to(dev)
    s2 = v["A_s2_f16"].to(dev)
    w_ref = v["A_W_dense_f32"].to(dev)
    w_dec = decode_planes(p1, s1, p2, s2, group_size=128, rotation=Rotation.SIGNED_R128, unrotate=True, out_dtype=torch.float32)
    diff_a_w = float((w_dec - w_ref).abs().max().item())
    assert diff_a_w <= 1e-5, f"CUDA Section A W diff too large: {diff_a_w}"
    # Bit-exact Vector B PTQ1_0 on CUDA
    b_blocks = v["B_blocks_u8"].to(dev)
    bt_dec, bs_dec = decode_ptq1_0(b_blocks, 64, 256)
    assert torch.equal(bt_dec.cpu(), v["B_trits_i8"]), "CUDA Vector B trits mismatch!"
    assert torch.equal(bs_dec.cpu().view(torch.uint16), v["B_scales_f16"].view(torch.uint16)), "CUDA Vector B scales mismatch!"
    print(f"[PASS] CUDA Section A: Vector A W max|Δ| = {diff_a_w:.3e}, Vector B PTQ1_0 16384/16384 trits & 128/128 scales bit-exact")

    # --- Section B on CUDA ---
    for b in (1, 8):
        x = v[f"A_x_b{b}"].to(dev)
        y_ref = v[f"A_y_b{b}"].to(dev)
        tol = 1e-4 * max(1.0, float(y_ref.abs().max().item()))
        y = ternary_matmul(x, (p1, p2), (s1, s2), group_size=128, rotation=Rotation.SIGNED_R128, approx_mode=0)
        err = float((y - y_ref).abs().max().item())
        assert err <= tol, f"CUDA Section B b={b} err={err} > tol={tol}"
        xr = rotate_activation(x, Rotation.SIGNED_R128)
        y2 = ternary_matmul(xr, (p1, p2), (s1, s2), group_size=128, rotation=Rotation.SIGNED_R128, x_already_rotated=True)
        assert float((y2 - y).abs().max().item()) <= 1e-6
        y_approx = ternary_matmul(x, (p1, p2), (s1, s2), group_size=128, rotation=Rotation.SIGNED_R128, approx_mode=1)
        err_approx = float((y_approx - y_ref).abs().max().item())
        print(f"[PASS] CUDA Section B: Vector A b={b} exact max|Δ| = {err:.3e} <= {tol:.3e} | opt-in approx_mode=1 max|Δ| = {err_approx:.3e}")

    # Test prefill B=128 tiled Triton GEMM on CUDA
    g = torch.Generator().manual_seed(99)
    x128 = torch.randn((128, 512), generator=g, dtype=torch.float32).to(dev)
    y128_ref = x128 @ w_ref.T
    y128 = ternary_matmul(x128, (p1, p2), (s1, s2), group_size=128, rotation=Rotation.SIGNED_R128)
    err128 = float((y128 - y128_ref).abs().max().item())
    tol128 = 1e-4 * max(1.0, float(y128_ref.abs().max().item()))
    assert err128 <= tol128, f"CUDA Section B B=128 err={err128} > {tol128}"
    print(f"[PASS] CUDA Section B: prefill B=128 tiled Triton GEMM max|Δ| = {err128:.3e} <= {tol128:.3e}")

    # --- Section C on CUDA (WITH STRICT ZERO-HOST-SYNC ENFORCEMENT!) ---
    experts = ExpertWeights(
        gate_p=(v["C_gate_p1"].to(dev), v["C_gate_p2"].to(dev)),
        gate_s=(v["C_gate_s1"].to(dev), v["C_gate_s2"].to(dev)),
        up_p=(v["C_up_p1"].to(dev), v["C_up_p2"].to(dev)),
        up_s=(v["C_up_s1"].to(dev), v["C_up_s2"].to(dev)),
        down_p=(v["C_down_p1"].to(dev), v["C_down_p2"].to(dev)),
        down_s=(v["C_down_s1"].to(dev), v["C_down_s2"].to(dev)),
        group_size=128, planes_per_expert=2, rotation=Rotation.SIGNED_R128,
    )
    cx = v["C_x"].to(dev)
    cidx = v["C_topk_idx"].to(dev)
    cw = v["C_topk_w"].to(dev)
    cy_ref = v["C_y"].to(dev)
    rw = torch.randn((8, 256), generator=g, dtype=torch.float32).to(dev)
    rb = torch.randn((8,), generator=g, dtype=torch.float32).to(dev)

    # Warmup Triton JIT compilation before enabling strict sync debug mode
    _ = fp32_router(cx, rw, bias=rb, top_k=2, activation="sigmoid", tie_rule="stable")
    _ = gathered_moe_forward(cx, experts, cidx, cw, approx_mode=0)
    torch.cuda.synchronize()

    # Enable PyTorch's strict CUDA sync error mode! Any .item()/.nonzero()/.cpu()/device-to-host sync raises RuntimeError!
    torch.cuda.set_sync_debug_mode("error")
    try:
        r_idx, r_w = fp32_router(cx, rw, bias=rb, top_k=2, activation="sigmoid", tie_rule="stable")
        cy = gathered_moe_forward(cx, experts, cidx, cw, approx_mode=0)
        _ = gathered_moe_forward(cx, experts, r_idx, r_w, approx_mode=0)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    tol_c = 1e-4 * max(1.0, float(cy_ref.abs().max().item()))
    err_c = float((cy - cy_ref).abs().max().item())
    assert err_c <= tol_c, f"CUDA Section C err={err_c} > tol={tol_c}"
    print(f"[PASS] CUDA Section C: Vector C max|Δ| = {err_c:.3e} <= {tol_c:.3e} (STRICT ZERO HOST SYNC verified via torch.cuda.set_sync_debug_mode('error')!)")

    # Also test W=8 (I=64, group_size=64) on CUDA under zero-sync mode!
    E8, D8, I8, k8 = 64, 256, 64, 16
    def mk_e(o, i, gs):
        t1 = torch.randint(-1, 2, (E8, o, i), generator=g, dtype=torch.int8)
        t2 = torch.randint(-1, 2, (E8, o, i), generator=g, dtype=torch.int8)
        s1 = (torch.rand((E8, o, i // gs), generator=g) * 0.02 + 0.01).to(torch.float16).to(dev)
        s2 = (torch.rand((E8, o, i // gs), generator=g) * 0.007 + 0.003).to(torch.float16).to(dev)
        return (pack_2bit(t1).to(dev), pack_2bit(t2).to(dev)), (s1, s2)

    gp8, gs8 = mk_e(I8, D8, 64)
    up8, us8 = mk_e(I8, D8, 64)
    dp8, ds8 = mk_e(D8, I8, 64)
    exp8 = ExpertWeights(
        gate_p=gp8, gate_s=gs8, up_p=up8, up_s=us8, down_p=dp8, down_s=ds8,
        group_size=64, down_group_size=64, planes_per_expert=2,
        rotation=Rotation.SIGNED_R128, down_rotation=Rotation.NONE,
    )
    rw8 = torch.randn((E8, D8), generator=g, dtype=torch.float32).to(dev)
    idx8, w8 = fp32_router(cx, rw8, top_k=k8, activation="sigmoid", tie_rule="stable")
    _ = gathered_moe_forward(cx, exp8, idx8, w8)  # JIT warmup
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        y8_cuda = gathered_moe_forward(cx, exp8, idx8, w8)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    # Compare against CPU exact
    exp8_cpu = ExpertWeights(
        gate_p=(gp8[0].cpu(), gp8[1].cpu()), gate_s=(gs8[0].cpu(), gs8[1].cpu()),
        up_p=(up8[0].cpu(), up8[1].cpu()), up_s=(us8[0].cpu(), us8[1].cpu()),
        down_p=(dp8[0].cpu(), dp8[1].cpu()), down_s=(ds8[0].cpu(), ds8[1].cpu()),
        group_size=64, down_group_size=64, planes_per_expert=2,
        rotation=Rotation.SIGNED_R128, down_rotation=Rotation.NONE,
    )
    y8_cpu = gathered_moe_forward(cx.cpu(), exp8_cpu, idx8.cpu(), w8.cpu())
    err8 = float((y8_cuda.cpu() - y8_cpu).abs().max().item())
    tol8 = 1e-4 * max(1.0, float(y8_cpu.abs().max().item()))
    assert err8 <= tol8, f"CUDA W=8 G=64 err={err8} > {tol8}"
    print(f"[PASS] CUDA Section C W=8 (E=64, I=64, k=16, G=64): max|Δ| = {err8:.3e} <= {tol8:.3e} (zero-sync verified!)")

    # --- Section D on CUDA ---
    V_d, D_d = 16384, 896
    emb = (torch.randn((V_d, D_d), generator=g, dtype=torch.float32) * 0.02).to(dev)
    eos_r = (torch.randn((D_d,), generator=g, dtype=torch.float32) * 0.02).to(dev)
    dwt = DenseWordTable(emb, eos_row=eos_r, eos_bias=0.25, eos_token_id=100)
    h_in = torch.randn((8, D_d), generator=g, dtype=torch.float32).to(dev)
    lg_cuda = dwt.logits(h_in, vocab_chunk_size=4096)
    lg_ref = h_in @ emb.T
    lg_ref[:, 100] = h_in @ eos_r + 0.25
    err_d = float((lg_cuda - lg_ref).abs().max().item())
    assert err_d <= 1e-4 * max(1.0, float(lg_ref.abs().max().item()))
    print(f"[PASS] CUDA Section D DenseWordTable + eos.row/bias: max|Δ| = {err_d:.3e}")

    print("\nALL CUDA (GB10 BLACKWELL) PARITY & ZERO-HOST-SYNC TESTS PASSED!")


if __name__ == "__main__":
    main()
