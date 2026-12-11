#!/usr/bin/env python3
"""Section A unit, bit-exact parity, and CPU throughput benchmark suite."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

# Ensure kernels package is importable regardless of cwd
_KERNELS_DIR = Path(__file__).resolve().parent.parent
if str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

from tritspeed_kernels import decode as dec
from tritspeed_kernels.common import (
    BLOCK_PTQ1_0_BYTES,
    BLOCK_TP2_0_BYTES,
    Packing,
    Rotation,
    SSD_ALIGN,
    default_vectors_path,
    get_rotation_matrix,
)


def _ref_dequant_f64(
    planes_t: list[torch.Tensor],
    planes_s: list[torch.Tensor],
    group_size: int,
    rotation: Rotation,
    unrotate: bool,
) -> torch.Tensor:
    acc = torch.zeros_like(planes_t[0], dtype=torch.float64)
    for t, s in zip(planes_t, planes_s):
        acc = acc + t.to(torch.float64) * s.to(torch.float64).repeat_interleave(group_size, dim=-1)
    if unrotate and rotation != Rotation.NONE:
        r_t = get_rotation_matrix(rotation, device="cpu", dtype=torch.float64, transpose=True)
        orig = acc.shape
        acc = (acc.reshape(-1, 128) @ r_t).reshape(orig)
    return acc


def test_vector_a_parity(vecs: dict[str, torch.Tensor]) -> dict[str, float]:
    p1 = vecs["A_p1_packed"]
    p2 = vecs["A_p2_packed"]
    s1 = vecs["A_s1_f16"]
    s2 = vecs["A_s2_f16"]
    w_ref = vecs["A_W_dense_f32"]

    # 1. Bit-exact 2-bit unpack + pack roundtrip
    t1 = dec.unpack_2bit(p1)
    t2 = dec.unpack_2bit(p2)
    assert t1.dtype == torch.int8 and t1.shape == (256, 512)
    assert int(t1.min()) >= -1 and int(t1.max()) <= 1
    assert int(t2.min()) >= -1 and int(t2.max()) <= 1
    assert torch.equal(dec.pack_2bit(t1), p1), "A_p1_packed pack/unpack roundtrip mismatch"
    assert torch.equal(dec.pack_2bit(t2), p2), "A_p2_packed pack/unpack roundtrip mismatch"

    # Also verify arbitrary tail lengths (non-multiples of 128)
    g = torch.Generator().manual_seed(42)
    for n_trits in (4, 8, 12, 28, 64, 100, 128, 132, 260, 516):
        rt = torch.randint(-1, 2, (n_trits,), generator=g, dtype=torch.int8)
        rp = dec.pack_2bit(rt)
        ru = dec.unpack_2bit(rp)
        assert torch.equal(ru, rt), f"2-bit tail mismatch for n_trits={n_trits}"

    # 2. Fused 2-plane decode + signed R128 unrotation vs A_W_dense_f32
    w_dec = dec.decode_planes(
        p1, s1, p2, s2,
        group_size=128,
        packing=Packing.TWO_BIT,
        rotation=Rotation.SIGNED_R128,
        unrotate=True,
        out_dtype=torch.float32,
    )
    max_w_diff = float((w_dec - w_ref).abs().max().item())
    assert max_w_diff <= 1e-6, f"Vector A dense W max diff {max_w_diff} > 1e-6"

    # Check matmul parity on batch 1 and batch 8
    max_y_err = 0.0
    for b in (1, 8):
        x = vecs[f"A_x_b{b}"]
        y_ref = vecs[f"A_y_b{b}"]
        y = x @ w_dec.T
        err = float((y - y_ref).abs().max().item())
        tol = 1e-4 * max(1.0, float(y_ref.abs().max().item()))
        assert err <= tol, f"Vector A batch {b} matmul err {err} > {tol}"
        max_y_err = max(max_y_err, err)

    # 3. GGUF TS_GGML_TYPE_TS_TP2_0 = 202 pack / unpack / dequant parity
    tp2_blocks = dec.pack_tp2_0_blocks(p1, s1, p2, s2)
    assert tp2_blocks.shape == (256 * 4, BLOCK_TP2_0_BYTES)
    up1, us1, up2, us2 = dec.unpack_tp2_0_blocks(tp2_blocks, 256, 512)
    assert torch.equal(up1, p1) and torch.equal(up2, p2)
    assert torch.equal(us1.view(torch.uint16), s1.view(torch.uint16))
    assert torch.equal(us2.view(torch.uint16), s2.view(torch.uint16))

    w_tp2 = dec.dequant_tp2_0_blocks(
        tp2_blocks, 256, 512,
        out_dtype=torch.float32,
        rotation=Rotation.SIGNED_R128,
        unrotate=True,
    )
    max_tp2_diff = float((w_tp2 - w_ref).abs().max().item())
    assert max_tp2_diff <= 1e-6, f"TP2_0 dense W max diff {max_tp2_diff} > 1e-6"

    return {
        "vecA_W_max_diff": max_w_diff,
        "vecA_y_max_diff": max_y_err,
        "vecA_tp2_0_max_diff": max_tp2_diff,
    }


def test_vector_b_parity(vecs: dict[str, torch.Tensor]) -> dict[str, int]:
    blocks = vecs["B_blocks_u8"]
    trits_ref = vecs["B_trits_i8"]
    scales_ref = vecs["B_scales_f16"]

    # Bit-exact decode
    dt, ds = dec.decode_ptq1_0(blocks, 64, 256)
    trit_mismatches = int((dt != trits_ref).sum().item())
    scale_mismatches = int((ds.view(torch.uint16) != scales_ref.view(torch.uint16)).sum().item())
    assert trit_mismatches == 0, f"Vector B trit mismatches: {trit_mismatches}"
    assert scale_mismatches == 0, f"Vector B scale bit mismatches: {scale_mismatches}"

    # Bit-exact re-encode
    reenc = dec.pack_ptq1_0(trits_ref, scales_ref)
    byte_mismatches = int((reenc != blocks).sum().item())
    assert byte_mismatches == 0, f"Vector B re-encode byte mismatches: {byte_mismatches}"

    # Fused PTQ1_0 n-plane decode (1, 2, 3 planes, all dtypes, all rotations)
    g = torch.Generator().manual_seed(777)
    t2 = torch.randint(-1, 2, (64, 256), generator=g, dtype=torch.int8)
    s2 = (torch.rand((64, 2), generator=g) * 0.01 + 0.002).to(torch.float16)
    b2 = dec.pack_ptq1_0(t2, s2)
    t3 = torch.randint(-1, 2, (64, 256), generator=g, dtype=torch.int8)
    s3 = (torch.rand((64, 2), generator=g) * 0.003 + 0.0005).to(torch.float16)
    b3 = dec.pack_ptq1_0(t3, s3)

    for n_planes in (1, 2, 3):
        b_args = [blocks, b2, b3][:n_planes]
        t_args = [trits_ref, t2, t3][:n_planes]
        s_args = [scales_ref, s2, s3][:n_planes]
        for rot in (Rotation.NONE, Rotation.SIGNED_R128, Rotation.PLAIN_H128):
            unrot = rot != Rotation.NONE
            ref_f64 = _ref_dequant_f64(t_args, s_args, 128, rot, unrot)
            for out_dtype in (torch.float32, torch.float16, torch.bfloat16):
                out = dec.decode_planes(
                    b_args[0],
                    None,
                    b_args[1] if n_planes >= 2 else None,
                    None,
                    b_args[2] if n_planes >= 3 else None,
                    None,
                    packing=Packing.PTQ1_0,
                    rotation=rot,
                    unrotate=unrot,
                    out_dtype=out_dtype,
                    rows=64,
                    cols=256,
                )
                ref_cast = ref_f64.to(torch.float32).to(out_dtype).to(torch.float32)
                diff = float((out.to(torch.float32) - ref_cast).abs().max().item())
                tol = 1e-6 if out_dtype == torch.float32 else (2e-4 if out_dtype == torch.float16 else 1e-3)
                assert diff <= tol, (
                    f"PTQ1_0 n_planes={n_planes} rot={rot} dtype={out_dtype}: diff={diff} > {tol}"
                )

    return {
        "vecB_trits_checked": int(trits_ref.numel()),
        "vecB_trit_mismatches": trit_mismatches,
        "vecB_scales_checked": int(scales_ref.numel()),
        "vecB_scale_mismatches": scale_mismatches,
        "vecB_reenc_byte_mismatches": byte_mismatches,
    }


def test_parameterized_2bit_matrix() -> dict[str, float]:
    g = torch.Generator().manual_seed(2026)
    M, K = 48, 256
    max_f32_err = 0.0
    cases = 0

    for group_size in (32, 64, 128):
        n_groups = K // group_size
        t_all = [torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8) for _ in range(3)]
        p_all = [dec.pack_2bit(t) for t in t_all]
        s_all = [
            (torch.rand((M, n_groups), generator=g) * (0.04 / (i + 1)) + 0.001).to(torch.float16)
            for i in range(3)
        ]

        for n_planes in (1, 2, 3):
            for rot in (Rotation.NONE, Rotation.SIGNED_R128, Rotation.PLAIN_H128):
                for unrotate in (False, True):
                    ref_f64 = _ref_dequant_f64(t_all[:n_planes], s_all[:n_planes], group_size, rot, unrotate)
                    for out_dtype in (torch.float32, torch.float16, torch.bfloat16):
                        out = dec.decode_planes(
                            p_all[0],
                            s_all[0],
                            p_all[1] if n_planes >= 2 else None,
                            s_all[1] if n_planes >= 2 else None,
                            p_all[2] if n_planes >= 3 else None,
                            s_all[2] if n_planes >= 3 else None,
                            group_size=group_size,
                            packing=Packing.TWO_BIT,
                            rotation=rot,
                            unrotate=unrotate,
                            out_dtype=out_dtype,
                        )
                        assert out.shape == (M, K) and out.dtype == out_dtype
                        ref_cast = ref_f64.to(torch.float32).to(out_dtype).to(torch.float32)
                        diff = float((out.to(torch.float32) - ref_cast).abs().max().item())
                        if out_dtype == torch.float32:
                            assert diff <= 1e-6, (
                                f"2-bit G={group_size} P={n_planes} rot={rot} unrot={unrotate}: diff={diff}"
                            )
                            max_f32_err = max(max_f32_err, diff)
                        elif out_dtype == torch.float16:
                            assert diff <= 2e-4, f"fp16 diff={diff}"
                        else:
                            assert diff <= 1e-3, f"bf16 diff={diff}"
                        cases += 1

    # Also test 3D batched expert shapes [E, M, K] with group_size=64 (W=8 neuron split!)
    E, M3, K3, G3 = 4, 32, 64, 64
    tb1 = torch.randint(-1, 2, (E, M3, K3), generator=g, dtype=torch.int8)
    tb2 = torch.randint(-1, 2, (E, M3, K3), generator=g, dtype=torch.int8)
    sb1 = (torch.rand((E, M3, 1), generator=g) * 0.03 + 0.005).to(torch.float16)
    sb2 = (torch.rand((E, M3, 1), generator=g) * 0.01 + 0.001).to(torch.float16)
    out3 = dec.decode_planes(dec.pack_2bit(tb1), sb1, dec.pack_2bit(tb2), sb2, group_size=G3)
    ref3 = _ref_dequant_f64([tb1, tb2], [sb1, sb2], G3, Rotation.NONE, False).to(torch.float32)
    diff3 = float((out3 - ref3).abs().max().item())
    assert out3.shape == (E, M3, K3) and diff3 <= 1e-6, f"3D W=8 split diff={diff3}"
    max_f32_err = max(max_f32_err, diff3)
    cases += 1

    return {"param_cases_passed": cases, "param_max_f32_err": max_f32_err}


@dataclass
class _MockExpertBlock:
    buffer: bytearray


@dataclass
class _MockExpertBlockRaw:
    raw_bytes: bytes


def test_ssd_expert_block_decode(vecs: dict[str, torch.Tensor]) -> dict[str, float]:
    # 1. Build a 2-bit expert block from Vector C expert 0 (D=256, I=128, G=128, signed R128)
    e = 0
    D, I, G = 256, 128, 128
    gate_planes = [(vecs["C_gate_p1"][e], vecs["C_gate_s1"][e]), (vecs["C_gate_p2"][e], vecs["C_gate_s2"][e])]
    up_planes = [(vecs["C_up_p1"][e], vecs["C_up_s1"][e]), (vecs["C_up_p2"][e], vecs["C_up_s2"][e])]
    down_planes = [(vecs["C_down_p1"][e], vecs["C_down_s1"][e]), (vecs["C_down_p2"][e], vecs["C_down_s2"][e])]

    blk = dec.build_expert_block(
        gate_planes,
        up_planes,
        down_planes,
        layer_id=5,
        expert_id=e,
        hidden_dim=D,
        expert_width=I,
        group_size=G,
        packing=Packing.TWO_BIT,
        rotation=Rotation.SIGNED_R128,
        folded_gain=(1.0, 1.0, 1.0),
        folded_gain_applied=True,
    )
    assert len(blk) % SSD_ALIGN == 0, f"Expert block not {SSD_ALIGN}-byte aligned: {len(blk)}"

    # Test all accepted input wrapper forms
    res_cpp = dec.decode_expert_block(blk, out_dtype=torch.float32, unrotate=True)
    res_bytes = dec.decode_expert_block(bytes(blk), out_dtype=torch.float32, unrotate=True)
    res_mv = dec.decode_expert_block(memoryview(blk), out_dtype=torch.float32, unrotate=True)
    res_tensor = dec.decode_expert_block(torch.frombuffer(blk, dtype=torch.uint8), out_dtype=torch.float32, unrotate=True)
    res_obj1 = dec.decode_expert_block(_MockExpertBlock(blk), out_dtype=torch.float32, unrotate=True)
    res_obj2 = dec.decode_expert_block(_MockExpertBlockRaw(bytes(blk)), out_dtype=torch.float32, unrotate=True)

    for tag, r in (
        ("bytes", res_bytes),
        ("memoryview", res_mv),
        ("tensor", res_tensor),
        ("ExpertBlock.buffer", res_obj1),
        ("ExpertBlock.raw_bytes", res_obj2),
    ):
        for k in ("gate", "up", "down"):
            assert torch.equal(r[k], res_cpp[k]), f"Wrapper {tag} mismatch on {k}"

    # Verify against direct decode_planes
    wg_ref = dec.decode_planes(
        vecs["C_gate_p1"][e], vecs["C_gate_s1"][e], vecs["C_gate_p2"][e], vecs["C_gate_s2"][e],
        group_size=G, rotation=Rotation.SIGNED_R128, unrotate=True,
    )
    wu_ref = dec.decode_planes(
        vecs["C_up_p1"][e], vecs["C_up_s1"][e], vecs["C_up_p2"][e], vecs["C_up_s2"][e],
        group_size=G, rotation=Rotation.SIGNED_R128, unrotate=True,
    )
    wd_ref = dec.decode_planes(
        vecs["C_down_p1"][e], vecs["C_down_s1"][e], vecs["C_down_p2"][e], vecs["C_down_s2"][e],
        group_size=G, rotation=Rotation.SIGNED_R128, unrotate=True,
    )
    assert torch.equal(res_cpp["gate"], wg_ref)
    assert torch.equal(res_cpp["up"], wu_ref)
    assert torch.equal(res_cpp["down"], wd_ref)
    assert res_cpp["header"]["layer_id"] == 5 and res_cpp["header"]["expert_id"] == e

    # 2. Mixed plane counts [2, 3, 1], group_size=64, non-trivial folded_gain, plain H128, C++ vs Python fallback
    g = torch.Generator().manual_seed(999)
    D2, I2, G2 = 256, 128, 64

    def _make_proj(M: int, K: int, n_pl: int):
        pl = []
        ts, ss = [], []
        for _ in range(n_pl):
            t = torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8)
            s = (torch.rand((M, K // G2), generator=g) * 0.02 + 0.003).to(torch.float16)
            pl.append((dec.pack_2bit(t), s))
            ts.append(t)
            ss.append(s)
        return pl, ts, ss

    gp, g_t, g_s = _make_proj(I2, D2, 2)
    up, u_t, u_s = _make_proj(I2, D2, 3)
    dp, d_t, d_s = _make_proj(D2, I2, 1)
    gains = (1.25, 0.75, 1.5)

    blk2 = dec.build_expert_block(
        gp, up, dp,
        layer_id=12,
        expert_id=77,
        hidden_dim=D2,
        expert_width=I2,
        group_size=G2,
        packing=Packing.TWO_BIT,
        rotation=Rotation.PLAIN_H128,
        folded_gain=gains,
        folded_gain_applied=False,
    )

    out_cpp = dec.decode_expert_block(blk2, out_dtype=torch.float32, unrotate=True)

    # Compare against pure Python fallback path by temporarily disabling _LIB_CPU
    saved_lib, saved_tried = dec._LIB_CPU, dec._LIB_CPU_TRIED
    try:
        dec._LIB_CPU = None
        dec._LIB_CPU_TRIED = True
        out_py = dec.decode_expert_block(blk2, out_dtype=torch.float32, unrotate=True)
    finally:
        dec._LIB_CPU = saved_lib
        dec._LIB_CPU_TRIED = saved_tried

    max_cpp_py_diff = 0.0
    for idx, (name, ts, ss) in enumerate((("gate", g_t, g_s), ("up", u_t, u_s), ("down", d_t, d_s))):
        ref = (_ref_dequant_f64(ts, ss, G2, Rotation.PLAIN_H128, True) * gains[idx]).to(torch.float32)
        err_cpp = float((out_cpp[name] - ref).abs().max().item())
        err_py = float((out_py[name] - ref).abs().max().item())
        err_cross = float((out_cpp[name] - out_py[name]).abs().max().item())
        assert err_cpp <= 1e-6, f"Expert block C++ {name} err={err_cpp}"
        assert err_py <= 1e-6, f"Expert block Py {name} err={err_py}"
        assert err_cross <= 1e-6, f"Expert block C++ vs Py {name} err={err_cross}"
        max_cpp_py_diff = max(max_cpp_py_diff, err_cross)

    # 3. PTQ1_0 expert block (2 planes gate/up/down)
    def _make_ptq_proj(M: int, K: int, n_pl: int):
        pl, ts, ss = [], [], []
        for _ in range(n_pl):
            t = torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8)
            s = (torch.rand((M, K // 128), generator=g) * 0.02 + 0.002).to(torch.float16)
            pl.append((dec.pack_ptq1_0(t, s), None))
            ts.append(t)
            ss.append(s)
        return pl, ts, ss

    gp_q, gq_t, gq_s = _make_ptq_proj(I2, D2, 2)
    up_q, uq_t, uq_s = _make_ptq_proj(I2, D2, 2)
    dp_q, dq_t, dq_s = _make_ptq_proj(D2, I2, 2)
    blk_ptq = dec.build_expert_block(
        gp_q, up_q, dp_q,
        layer_id=3,
        expert_id=9,
        hidden_dim=D2,
        expert_width=I2,
        group_size=128,
        packing=Packing.PTQ1_0,
        rotation=Rotation.SIGNED_R128,
        folded_gain=(1.0, 1.0, 1.0),
        folded_gain_applied=True,
    )
    out_ptq = dec.decode_expert_block(blk_ptq, out_dtype=torch.float32, unrotate=True)
    for name, ts, ss in (("gate", gq_t, gq_s), ("up", uq_t, uq_s), ("down", dq_t, dq_s)):
        ref = _ref_dequant_f64(ts, ss, 128, Rotation.SIGNED_R128, True).to(torch.float32)
        err = float((out_ptq[name] - ref).abs().max().item())
        assert err <= 1e-6, f"PTQ1_0 expert block {name} err={err}"

    # 4. Corruption detection: flip 1 bit -> must raise ValueError
    corrupted = bytearray(blk)
    corrupted[300] ^= 0x01
    raised = False
    try:
        dec.decode_expert_block(corrupted)
    except ValueError:
        raised = True
    assert raised, "Corrupted expert block failed to trigger CRC32C error"

    return {"expert_block_cpp_vs_py_max_diff": max_cpp_py_diff}


def benchmark_cpu_decode() -> dict[str, dict[str, float]]:
    g = torch.Generator().manual_seed(1234)
    results: dict[str, dict[str, float]] = {}

    # 1. 2-bit 2-plane dequant (2048 x 2048 = 4,194,304 weights, MiniCPM5/Qwen4 scale)
    M, K = 2048, 2048
    p1 = dec.pack_2bit(torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8))
    p2 = dec.pack_2bit(torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8))
    s1 = (torch.rand((M, K // 128), generator=g) * 0.02 + 0.005).to(torch.float16)
    s2 = (torch.rand((M, K // 128), generator=g) * 0.01 + 0.001).to(torch.float16)
    in_bytes_2p = p1.numel() + p2.numel() + s1.numel() * 2 + s2.numel() * 2

    for label, out_dtype, unrotate in (
        ("2bit_2plane_fp32_norot", torch.float32, False),
        ("2bit_2plane_fp16_norot", torch.float16, False),
        ("2bit_2plane_fp32_r128", torch.float32, True),
    ):
        out = torch.zeros((M, K), dtype=out_dtype)
        for _ in range(5):
            dec.decode_planes(
                p1, s1, p2, s2,
                group_size=128,
                rotation=Rotation.SIGNED_R128 if unrotate else Rotation.NONE,
                unrotate=unrotate,
                out_dtype=out_dtype,
                out=out,
            )
        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            dec.decode_planes(
                p1, s1, p2, s2,
                group_size=128,
                rotation=Rotation.SIGNED_R128 if unrotate else Rotation.NONE,
                unrotate=unrotate,
                out_dtype=out_dtype,
                out=out,
            )
        dt = (time.perf_counter() - t0) / iters
        out_bytes = out.numel() * out.element_size()
        results[label] = {
            "ms": dt * 1e3,
            "in_GBs": (in_bytes_2p / dt) / 1e9,
            "out_GBs": (out_bytes / dt) / 1e9,
            "total_GBs": ((in_bytes_2p + out_bytes) / dt) / 1e9,
        }

    # 2. PTQ1_0 1-plane and 2-plane decode (4864 x 896 = 4,358,144 weights, 0.5B MLP shape)
    Mp, Kp = 4864, 896
    t_a = torch.randint(-1, 2, (Mp, Kp), generator=g, dtype=torch.int8)
    s_a = (torch.rand((Mp, Kp // 128), generator=g) * 0.02 + 0.005).to(torch.float16)
    b_a = dec.pack_ptq1_0(t_a, s_a)
    t_b = torch.randint(-1, 2, (Mp, Kp), generator=g, dtype=torch.int8)
    s_b = (torch.rand((Mp, Kp // 128), generator=g) * 0.01 + 0.001).to(torch.float16)
    b_b = dec.pack_ptq1_0(t_b, s_b)

    # PTQ1_0 raw i8 decode
    for _ in range(5):
        dec.decode_ptq1_0(b_a, Mp, Kp)
    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        dt_t, dt_s = dec.decode_ptq1_0(b_a, Mp, Kp)
    dt = (time.perf_counter() - t0) / iters
    out_bytes_i8 = dt_t.numel() + dt_s.numel() * 2
    results["ptq1_0_decode_i8"] = {
        "ms": dt * 1e3,
        "in_GBs": (b_a.numel() / dt) / 1e9,
        "out_GBs": (out_bytes_i8 / dt) / 1e9,
        "total_GBs": ((b_a.numel() + out_bytes_i8) / dt) / 1e9,
    }

    # PTQ1_0 2-plane fused dequant to fp32 (pre-allocated)
    out_p = torch.zeros((Mp, Kp), dtype=torch.float32)
    for _ in range(5):
        dec.decode_planes(b_a, None, b_b, None, packing=Packing.PTQ1_0, rows=Mp, cols=Kp, out=out_p)
    t0 = time.perf_counter()
    for _ in range(iters):
        dec.decode_planes(b_a, None, b_b, None, packing=Packing.PTQ1_0, rows=Mp, cols=Kp, out=out_p)
    dt = (time.perf_counter() - t0) / iters
    in_b = b_a.numel() + b_b.numel()
    out_b = out_p.numel() * out_p.element_size()
    results["ptq1_0_2plane_fp32_norot"] = {
        "ms": dt * 1e3,
        "in_GBs": (in_b / dt) / 1e9,
        "out_GBs": (out_b / dt) / 1e9,
        "total_GBs": ((in_b + out_b) / dt) / 1e9,
    }

    return results


def main() -> None:
    vec_path = default_vectors_path()
    print(f"Loading test vectors from: {vec_path}")
    print(f"Active CPU decode ISA:     {dec.cpu_isa()}")
    vecs = load_file(str(vec_path))

    res_a = test_vector_a_parity(vecs)
    print(
        f"[PASS] Vector A: W max |Δ| = {res_a['vecA_W_max_diff']:.3e}, "
        f"y(b1/b8) max |Δ| = {res_a['vecA_y_max_diff']:.3e}, "
        f"TP2_0(202) W max |Δ| = {res_a['vecA_tp2_0_max_diff']:.3e}"
    )

    res_b = test_vector_b_parity(vecs)
    print(
        f"[PASS] Vector B: trits {res_b['vecB_trits_checked'] - res_b['vecB_trit_mismatches']}/"
        f"{res_b['vecB_trits_checked']} bit-exact, "
        f"scales {res_b['vecB_scales_checked'] - res_b['vecB_scale_mismatches']}/"
        f"{res_b['vecB_scales_checked']} bit-exact, "
        f"re-encode mismatches = {res_b['vecB_reenc_byte_mismatches']}"
    )

    res_p = test_parameterized_2bit_matrix()
    print(
        f"[PASS] Parameterized 2-bit matrix: {res_p['param_cases_passed']} configs passed "
        f"(G=32/64/128, planes=1/2/3, fp32/fp16/bf16, NONE/SIGNED_R128/PLAIN_H128), "
        f"max fp32 |Δ| = {res_p['param_max_f32_err']:.3e}"
    )

    res_e = test_ssd_expert_block_decode(vecs)
    print(
        f"[PASS] SSD expert block decode (2-bit + PTQ1_0 + mixed planes + folded_gain + CRC32C): "
        f"C++ vs Python max |Δ| = {res_e['expert_block_cpp_vs_py_max_diff']:.3e}"
    )

    bench = benchmark_cpu_decode()
    print("\nCPU Decode Microbenchmark (single-thread):")
    print(f"  {'kernel':<28} {'ms':>8} {'in GB/s':>10} {'out GB/s':>10} {'total GB/s':>12}")
    for name, m in bench.items():
        print(
            f"  {name:<28} {m['ms']:8.3f} {m['in_GBs']:10.2f} "
            f"{m['out_GBs']:10.2f} {m['total_GBs']:12.2f}"
        )

    print("\nALL SECTION A TESTS PASSED!")


if __name__ == "__main__":
    main()
