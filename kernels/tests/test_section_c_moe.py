"""Unit & parity test suite for Section C: gathered small experts & strict fp32 top-k routing.

Run with:
    /home/brewerm/venvs/t05-build/bin/python kernels/tests/test_section_c_moe.py
"""
from __future__ import annotations

import ast
import inspect
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

# Ensure kernels/ is importable whether invoked directly or via pytest
_KERNELS_DIR = Path(__file__).resolve().parent.parent
if str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

from tritspeed_kernels.common import (  # noqa: E402
    R128_SIGNS_I8,
    Rotation,
    default_vectors_path,
    get_sylvester_h128_np,
)
from tritspeed_kernels.moe import (  # noqa: E402
    ExpertWeights,
    SharedExpertWeights,
    fp32_router,
    gathered_moe_forward,
    group_tokens_by_expert,
    pack_trits_2bit,
    shared_expert_forward,
    unpack_trits_2bit,
)


# ---------------------------------------------------------------------------
# Exact Float64 Reference Helpers (Independent of moe.py!)
# ---------------------------------------------------------------------------
def _ref_rot_matrix_f64(rotation: Rotation | str, dim_block: int = 128) -> torch.Tensor:
    if rotation == Rotation.NONE:
        return torch.eye(dim_block, dtype=torch.float64)
    if isinstance(rotation, str) and rotation in ("plain_h64", "signed_r64"):
        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(6):
            h = np.block([[h, h], [h, -h]])
        h = h / math.sqrt(64.0)
        if rotation == "signed_r64":
            h = R128_SIGNS_I8[:64].astype(np.float64)[:, None] * h
        return torch.from_numpy(np.ascontiguousarray(h))
    h128 = get_sylvester_h128_np()
    if rotation == Rotation.SIGNED_R128:
        r = R128_SIGNS_I8.astype(np.float64)[:, None] * h128
    elif rotation == Rotation.PLAIN_H128:
        r = h128
    else:
        raise ValueError(f"Unsupported rotation {rotation}")
    return torch.from_numpy(np.ascontiguousarray(r))


def _ref_unrotate_f64(w_rot: torch.Tensor, rotation: Rotation | str) -> torch.Tensor:
    if rotation == Rotation.NONE:
        return w_rot
    blk = 64 if isinstance(rotation, str) and rotation in ("plain_h64", "signed_r64") else 128
    r_mat = _ref_rot_matrix_f64(rotation, blk)
    orig = w_rot.shape
    return (w_rot.reshape(-1, blk) @ r_mat.T).reshape(orig)


def _ref_dequant_expert_f64(
    packed_list: list[torch.Tensor],
    scale_list: list[torch.Tensor],
    group_size: int,
    planes_per_expert: list[int],
    rotation: Rotation | str,
) -> torch.Tensor:
    e_dim, out_dim, k_bytes = packed_list[0].shape
    in_dim = k_bytes * 4
    w_rot = torch.zeros((e_dim, out_dim, in_dim), dtype=torch.float64)
    for e in range(e_dim):
        for p in range(planes_per_expert[e]):
            t = unpack_trits_2bit(packed_list[p][e]).double()
            s = scale_list[p][e].double()
            w_rot[e] += (t.view(out_dim, in_dim // group_size, group_size) * s.unsqueeze(-1)).reshape(out_dim, in_dim)
    return _ref_unrotate_f64(w_rot, rotation)


def _ref_moe_f64(
    x: torch.Tensor,
    experts: ExpertWeights,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
) -> torch.Tensor:
    planes_list = experts.planes_tensor.cpu().tolist()
    assert experts.gate_p is not None and experts.gate_s is not None
    assert experts.up_p is not None and experts.up_s is not None
    assert experts.down_group_size is not None
    wg = _ref_dequant_expert_f64(
        list(experts.gate_p), list(experts.gate_s), experts.group_size, planes_list, experts.rotation
    )
    wu = _ref_dequant_expert_f64(
        list(experts.up_p), list(experts.up_s), experts.group_size, planes_list, experts.rotation
    )
    wd = _ref_dequant_expert_f64(
        list(experts.down_p), list(experts.down_s), experts.down_group_size, planes_list, experts.effective_down_rotation
    )
    n_tok, d_dim = x.shape
    k_top = topk_idx.shape[1]
    x64 = x.double()
    y = torch.zeros((n_tok, d_dim), dtype=torch.float64)
    for n in range(n_tok):
        for j in range(k_top):
            e = int(topk_idx[n, j])
            h = F.silu(wg[e] @ x64[n]) * (wu[e] @ x64[n])
            y[n] += float(topk_w[n, j]) * (wd[e] @ h)
    return y.float()


def _make_synthetic_experts(
    g: torch.Generator,
    *,
    E: int,
    D: int,
    I: int,
    max_planes: int = 2,
    planes_per_expert: int | list[int] | torch.Tensor | None = None,
    group_size: int = 128,
    down_group_size: int | None = None,
    rotation: Rotation = Rotation.SIGNED_R128,
    down_rotation: Rotation | str | None = None,
    fused_gate_up: bool = False,
) -> ExpertWeights:
    d_gs = down_group_size if down_group_size is not None else group_size

    def _gen_proj(out_dim: int, in_dim: int, gs: int):
        ps, ss = [], []
        for p in range(max_planes):
            t = torch.randint(-1, 2, (E, out_dim, in_dim), generator=g, dtype=torch.int8)
            lo = 0.01 / (3.0 ** p)
            hi = 0.03 / (3.0 ** p)
            s = (torch.rand((E, out_dim, in_dim // gs), generator=g) * (hi - lo) + lo).to(torch.float16)
            ps.append(pack_trits_2bit(t))
            ss.append(s)
        return ps, ss

    gp, gs = _gen_proj(I, D, group_size)
    up, us = _gen_proj(I, D, group_size)
    dp, ds = _gen_proj(D, I, d_gs)

    if fused_gate_up:
        gup = [torch.cat([a, b], dim=1).contiguous() for a, b in zip(gp, up)]
        gus = [torch.cat([a, b], dim=1).contiguous() for a, b in zip(gs, us)]
        return ExpertWeights(
            gate_up_p=gup,
            gate_up_s=gus,
            down_p=dp,
            down_s=ds,
            group_size=group_size,
            down_group_size=d_gs,
            planes_per_expert=planes_per_expert,
            rotation=rotation,
            down_rotation=down_rotation,
        )
    return ExpertWeights(
        gate_p=gp,
        gate_s=gs,
        up_p=up,
        up_s=us,
        down_p=dp,
        down_s=ds,
        group_size=group_size,
        down_group_size=d_gs,
        planes_per_expert=planes_per_expert,
        rotation=rotation,
        down_rotation=down_rotation,
    )


def _check_tol(y: torch.Tensor, y_ref: torch.Tensor, label: str) -> tuple[float, float]:
    diff = (y.float() - y_ref.float()).abs().max().item()
    tol = 1e-4 * max(1.0, y_ref.float().abs().max().item())
    assert diff <= tol, f"[{label}] FAILED parity: max |Δ| = {diff:.6e} > tol = {tol:.6e}"
    return diff, tol


# ---------------------------------------------------------------------------
# Test 1: Vector C Parity (Exact fp32 default + Fused gate_up + Opt-in approx)
# ---------------------------------------------------------------------------
def test_vector_c_parity() -> dict[str, float]:
    vecs = load_file(str(default_vectors_path()))
    experts = ExpertWeights(
        gate_p=[vecs["C_gate_p1"], vecs["C_gate_p2"]],
        gate_s=[vecs["C_gate_s1"], vecs["C_gate_s2"]],
        up_p=[vecs["C_up_p1"], vecs["C_up_p2"]],
        up_s=[vecs["C_up_s1"], vecs["C_up_s2"]],
        down_p=[vecs["C_down_p1"], vecs["C_down_p2"]],
        down_s=[vecs["C_down_s1"], vecs["C_down_s2"]],
        group_size=128,
        planes_per_expert=2,
        rotation=Rotation.SIGNED_R128,
    )
    x = vecs["C_x"]
    idx = vecs["C_topk_idx"]
    w = vecs["C_topk_w"]
    y_ref = vecs["C_y"]

    # Warmup + timing on CPU
    y = gathered_moe_forward(x, experts, idx, w)
    diff_sep, tol = _check_tol(y, y_ref, "Vector C (separate gate/up)")

    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        _ = gathered_moe_forward(x, experts, idx, w)
    ms_vec_c = (time.perf_counter() - t0) * 1000.0 / iters

    # Fused gate_up representation must also match Vector C within tolerance
    experts_fused = ExpertWeights(
        gate_up_p=[
            torch.cat([vecs["C_gate_p1"], vecs["C_up_p1"]], dim=1).contiguous(),
            torch.cat([vecs["C_gate_p2"], vecs["C_up_p2"]], dim=1).contiguous(),
        ],
        gate_up_s=[
            torch.cat([vecs["C_gate_s1"], vecs["C_up_s1"]], dim=1).contiguous(),
            torch.cat([vecs["C_gate_s2"], vecs["C_up_s2"]], dim=1).contiguous(),
        ],
        down_p=[vecs["C_down_p1"], vecs["C_down_p2"]],
        down_s=[vecs["C_down_s1"], vecs["C_down_s2"]],
        group_size=128,
        planes_per_expert=2,
        rotation=Rotation.SIGNED_R128,
    )
    y_fused = gathered_moe_forward(x, experts_fused, idx, w)
    diff_fused, _ = _check_tol(y_fused, y_ref, "Vector C (fused gate_up)")

    # 3D [B, T, D] input shape support
    y_3d = gathered_moe_forward(x.view(2, 8, 256), experts, idx.view(2, 8, 2), w.view(2, 8, 2))
    assert y_3d.shape == (2, 8, 256)
    _check_tol(y_3d.reshape(16, 256), y_ref, "Vector C (3D [B,T,D])")

    # Opt-in approx_mode=1 runs cleanly and reports its deviation
    y_approx = gathered_moe_forward(x, experts, idx, w, approx_mode=1)
    diff_approx = (y_approx - y_ref).abs().max().item()
    assert torch.isfinite(y_approx).all()

    print(
        f"[PASS] Vector C parity: max |Δ| = {diff_sep:.3e} (fused={diff_fused:.3e}, tol={tol:.3e}) "
        f"| opt-in approx_mode=1 max |Δ| = {diff_approx:.3e} | CPU avg = {ms_vec_c:.3f} ms"
    )
    return {"vec_c_diff": diff_sep, "vec_c_tol": tol, "vec_c_approx_diff": diff_approx, "vec_c_ms": ms_vec_c}


# ---------------------------------------------------------------------------
# Test 2: Strict FP32 Router
# ---------------------------------------------------------------------------
def test_fp32_router() -> dict[str, float]:
    g = torch.Generator().manual_seed(42)
    x = torch.randn((8, 64), generator=g, dtype=torch.float32)
    w_f32 = torch.randn((32, 64), generator=g, dtype=torch.float32)
    b_f32 = torch.randn((32,), generator=g, dtype=torch.float32)

    # 1. Refuses non-fp32 router_weight
    for bad_dt in (torch.bfloat16, torch.float16, torch.float64):
        try:
            fp32_router(x, w_f32.to(bad_dt), top_k=4)
            raise AssertionError(f"Expected ValueError for router_weight dtype {bad_dt}")
        except ValueError:
            pass

    # 2. Refuses non-fp32 bias (e_score_correction_bias)
    for bad_dt in (torch.bfloat16, torch.float16, torch.float64):
        try:
            fp32_router(x, w_f32, bias=b_f32.to(bad_dt), top_k=4)
            raise AssertionError(f"Expected ValueError for bias dtype {bad_dt}")
        except ValueError:
            pass

    # 3. Bias affects SELECTION ONLY (output weights gathered from unbiased scores!)
    # Force huge positive bias on experts [28, 29, 30, 31] so they are selected even if logits are low
    huge_bias = torch.zeros(32, dtype=torch.float32)
    huge_bias[28:32] = 100.0
    idx_b, w_b = fp32_router(
        x, w_f32, bias=huge_bias, top_k=4, activation="sigmoid", norm_topk_prob=False, routed_scaling_factor=1.0
    )
    assert idx_b.dtype == torch.int32 and w_b.dtype == torch.float32
    assert set(idx_b[0].tolist()) == {28, 29, 30, 31}
    unbiased_scores = torch.sigmoid(x @ w_f32.T)
    expected_w = unbiased_scores.gather(1, idx_b.long())
    assert torch.allclose(w_b, expected_w, atol=1e-7, rtol=0.0), "Bias leaked into output routing weights!"

    # 4. Stable tie-breaking: exact identical logits MUST pick lower index first!
    w_zero = torch.zeros((16, 64), dtype=torch.float32)
    idx_tie_all, w_tie_all = fp32_router(x, w_zero, top_k=6, activation="sigmoid", tie_rule="stable")
    expected_tie = torch.arange(6, dtype=torch.int32).unsqueeze(0).expand(8, 6)
    assert torch.equal(idx_tie_all, expected_tie), f"Stable tie-break failed on all-equal logits: {idx_tie_all[0]}"

    # Partial ties: experts {2, 5, 9, 12} tie for highest score (1.0 bias), {1, 3, 7} tie for second (0.5 bias)
    tie_bias = torch.zeros(16, dtype=torch.float32)
    for e in (2, 5, 9, 12):
        tie_bias[e] = 1.0
    for e in (1, 3, 7):
        tie_bias[e] = 0.5
    idx_ptie, _ = fp32_router(x[:2], w_zero, bias=tie_bias, top_k=6, activation="sigmoid", tie_rule="stable")
    assert torch.equal(idx_ptie[0], torch.tensor([2, 5, 9, 12, 1, 3], dtype=torch.int32)), (
        f"Partial tie-break mismatch: {idx_ptie[0]}"
    )

    # 5. tie_rule="topk" matches torch.topk
    idx_tk, w_tk = fp32_router(
        x, w_f32, bias=b_f32, top_k=8, activation="softmax", norm_topk_prob=True, routed_scaling_factor=3.66, tie_rule="topk"
    )
    scores_sm = torch.softmax(x @ w_f32.T, dim=-1)
    ref_idx_tk = torch.topk(scores_sm + b_f32.unsqueeze(0), k=8, dim=-1, sorted=True).indices.to(torch.int32)
    assert torch.equal(idx_tk, ref_idx_tk)
    assert torch.allclose(w_tk.sum(dim=-1), torch.full((8,), 3.66), atol=1e-5)

    # 6. Both sigmoid and softmax, norm_topk_prob=True/False, routed_scaling_factor, and bf16 input x
    idx_bf16, w_bf16 = fp32_router(
        x.to(torch.bfloat16), w_f32, bias=b_f32, top_k=8, activation="sigmoid", norm_topk_prob=True, routed_scaling_factor=3.66
    )
    assert idx_bf16.dtype == torch.int32 and w_bf16.dtype == torch.float32
    assert torch.allclose(w_bf16.sum(dim=-1), torch.full((8,), 3.66), atol=1e-5)

    # 7. Large split-model router: E=1280, top_k=128 (MiniCPM5 W=8 neuron split!)
    x_big = torch.randn((8, 256), generator=g, dtype=torch.float32)
    w_big = torch.randn((1280, 256), generator=g, dtype=torch.float32)
    b_big = torch.randn((1280,), generator=g, dtype=torch.float32)
    t0 = time.perf_counter()
    idx_128, w_128 = fp32_router(
        x_big, w_big, bias=b_big, top_k=128, activation="sigmoid", norm_topk_prob=True, routed_scaling_factor=3.66 * 8, tie_rule="stable"
    )
    ms_router_1280 = (time.perf_counter() - t0) * 1000.0
    assert idx_128.shape == (8, 128) and w_128.shape == (8, 128)
    assert torch.allclose(w_128.sum(dim=-1), torch.full((8,), 3.66 * 8), atol=1e-4)
    # Check unique experts per token
    for row in range(8):
        assert len(set(idx_128[row].tolist())) == 128

    # 8. 3D [B, T, D] input shape
    idx_3d, w_3d = fp32_router(x.view(2, 4, 64), w_f32, top_k=4, activation="softmax")
    assert idx_3d.shape == (2, 4, 4) and w_3d.shape == (2, 4, 4)

    print(f"[PASS] fp32_router: all strict checks, bias-only, stable ties, E=1280/k=128 ({ms_router_1280:.3f} ms)")
    return {"router_1280_ms": ms_router_1280}


# ---------------------------------------------------------------------------
# Test 3: Zero-Host-Sync Token Grouping
# ---------------------------------------------------------------------------
def test_group_tokens_by_expert() -> None:
    topk_idx = torch.tensor(
        [[3, 1, 0], [1, 4, 3], [0, 3, 4], [1, 0, 3]], dtype=torch.int32
    )
    E = 6
    perm, token_ids, slot_ids, expert_counts, expert_offsets = group_tokens_by_expert(topk_idx, E)

    assert perm.dtype == torch.int64 and perm.shape == (12,)
    assert token_ids.dtype == torch.int64 and token_ids.shape == (12,)
    assert slot_ids.dtype == torch.int64 and slot_ids.shape == (12,)
    assert expert_counts.dtype == torch.int32 and expert_counts.shape == (6,)
    assert expert_offsets.dtype == torch.int32 and expert_offsets.shape == (6,)

    flat_e = topk_idx.reshape(-1)
    sorted_e = flat_e.index_select(0, perm)
    assert torch.equal(sorted_e, torch.tensor([0, 0, 0, 1, 1, 1, 3, 3, 3, 3, 4, 4], dtype=torch.int32))
    assert torch.equal(expert_counts, torch.tensor([3, 3, 0, 4, 2, 0], dtype=torch.int32))
    assert torch.equal(expert_offsets, torch.tensor([3, 6, 6, 10, 12, 12], dtype=torch.int32))
    assert torch.equal(token_ids, perm // 3)
    assert torch.equal(slot_ids, perm % 3)

    # Stability: within expert 3, token order must remain [0, 1, 2, 3]
    e3_tokens = token_ids[6:10]
    assert torch.equal(e3_tokens, torch.tensor([0, 1, 2, 3], dtype=torch.int64))

    # Empty batch edge case
    empty_idx = torch.empty((0, 4), dtype=torch.int32)
    ep, et, es, ec, eo = group_tokens_by_expert(empty_idx, 8)
    assert ep.numel() == 0 and et.numel() == 0 and es.numel() == 0
    assert torch.equal(ec, torch.zeros(8, dtype=torch.int32))
    assert torch.equal(eo, torch.zeros(8, dtype=torch.int32))

    print("[PASS] group_tokens_by_expert: exact stable grouping, counts, offsets, empty-expert & empty-batch")


# ---------------------------------------------------------------------------
# Test 4: All Moving Parameters (W=1/2/4/8, Mixed Planes, Pruned E, Rotations)
# ---------------------------------------------------------------------------
def test_moving_parameters() -> dict[str, float]:
    g = torch.Generator().manual_seed(2026)
    max_err_overall = 0.0

    # 4a. Split widths W = 1, 2, 4, 8 (including W=8 with I=64 and group_size=64!)
    split_configs = [
        ("W=1 (E=16, I=512, k=4, G=128)", 16, 256, 512, 4, 128, None, Rotation.SIGNED_R128, None),
        ("W=2 (E=32, I=256, k=8, G=128)", 32, 256, 256, 8, 128, None, Rotation.SIGNED_R128, None),
        ("W=4 (E=64, I=128, k=16, G=128)", 64, 256, 128, 16, 128, None, Rotation.PLAIN_H128, None),
        ("W=8 (E=128, I=64, k=32, G=64)", 128, 256, 64, 32, 64, 64, Rotation.SIGNED_R128, None),
        ("W=8 (E=128, I=64, k=32, G=128/64, plain_h64)", 128, 256, 64, 32, 128, 64, Rotation.PLAIN_H128, "plain_h64"),
        ("W=8 (E=128, I=64, k=32, G=64, signed_r64)", 128, 256, 64, 32, 64, 64, Rotation.SIGNED_R128, "signed_r64"),
    ]
    for name, E, D, I, k, gs, d_gs, rot, d_rot in split_configs:
        experts = _make_synthetic_experts(
            g, E=E, D=D, I=I, max_planes=2, group_size=gs, down_group_size=d_gs, rotation=rot, down_rotation=d_rot
        )
        N = 4
        x = torch.randn((N, D), generator=g, dtype=torch.float32)
        idx = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(N)]).to(torch.int32)
        w = torch.softmax(torch.randn((N, k), generator=g), dim=-1).to(torch.float32)

        t0 = time.perf_counter()
        y = gathered_moe_forward(x, experts, idx, w)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        y_ref = _ref_moe_f64(x, experts, idx, w)
        diff, tol = _check_tol(y, y_ref, name)
        max_err_overall = max(max_err_overall, diff)
        print(f"[PASS] {name}: max |Δ| = {diff:.3e} <= {tol:.3e} ({dt_ms:.2f} ms)")

    # 4b. Mixed planes_per_expert = [1, 2, 3, 2, 1, 3, 2, 2] in ONE layer!
    mixed_planes = [1, 2, 3, 2, 1, 3, 2, 2]
    for rot in (Rotation.SIGNED_R128, Rotation.PLAIN_H128, Rotation.NONE):
        for fused in (False, True):
            experts_mix = _make_synthetic_experts(
                g,
                E=8,
                D=256,
                I=128,
                max_planes=3,
                planes_per_expert=torch.tensor(mixed_planes, dtype=torch.int32),
                group_size=128,
                rotation=rot,
                fused_gate_up=fused,
            )
            x = torch.randn((12, 256), generator=g, dtype=torch.float32)
            # Ensure every single expert 0..7 is exercised!
            idx = torch.stack([torch.randperm(8, generator=g)[:3] for _ in range(12)]).to(torch.int32)
            idx[0] = torch.tensor([0, 1, 2], dtype=torch.int32)
            idx[1] = torch.tensor([3, 4, 5], dtype=torch.int32)
            idx[2] = torch.tensor([6, 7, 0], dtype=torch.int32)
            w = torch.softmax(torch.randn((12, 3), generator=g), dim=-1).to(torch.float32)

            y = gathered_moe_forward(x, experts_mix, idx, w)
            y_ref = _ref_moe_f64(x, experts_mix, idx, w)
            label = f"Mixed planes {mixed_planes} ({rot.name}, fused={fused})"
            diff, tol = _check_tol(y, y_ref, label)
            max_err_overall = max(max_err_overall, diff)
    print(f"[PASS] Mixed planes_per_expert={mixed_planes} across SIGNED_R128/PLAIN_H128/NONE & fused/sep")

    # 4c. Uniform 1-plane and 3-plane experts
    for p_cnt in (1, 3):
        exp_p = _make_synthetic_experts(g, E=6, D=256, I=128, max_planes=p_cnt, planes_per_expert=p_cnt)
        x = torch.randn((8, 256), generator=g, dtype=torch.float32)
        idx = torch.stack([torch.randperm(6, generator=g)[:2] for _ in range(8)]).to(torch.int32)
        w = torch.softmax(torch.randn((8, 2), generator=g), dim=-1).to(torch.float32)
        diff, _ = _check_tol(gathered_moe_forward(x, exp_p, idx, w), _ref_moe_f64(x, exp_p, idx, w), f"Uniform {p_cnt}-plane")
        max_err_overall = max(max_err_overall, diff)
    print("[PASS] Uniform 1-plane and 3-plane experts parity")

    # 4d. Pruned variable E across layers (E=13, E=7, E=1)
    for E_pruned, k_pruned in ((13, 4), (7, 2), (1, 1)):
        exp_pr = _make_synthetic_experts(g, E=E_pruned, D=256, I=128, max_planes=2, rotation=Rotation.SIGNED_R128)
        x = torch.randn((5, 256), generator=g, dtype=torch.float32)
        idx = torch.stack([torch.randperm(E_pruned, generator=g)[:k_pruned] for _ in range(5)]).to(torch.int32)
        w = torch.softmax(torch.randn((5, k_pruned), generator=g), dim=-1).to(torch.float32)
        diff, _ = _check_tol(
            gathered_moe_forward(x, exp_pr, idx, w), _ref_moe_f64(x, exp_pr, idx, w), f"Pruned E={E_pruned}"
        )
        max_err_overall = max(max_err_overall, diff)
    print("[PASS] Pruned variable expert counts (E=13, E=7, E=1) parity")

    return {"moving_params_max_err": max_err_overall}


# ---------------------------------------------------------------------------
# Test 5: Shared Expert + Qwen4 Per-Token FP32 Sigmoid Gate
# ---------------------------------------------------------------------------
def test_shared_expert_and_qwen4_gate() -> None:
    g = torch.Generator().manual_seed(777)
    N, D, I_s = 10, 256, 128
    x = torch.randn((N, D), generator=g, dtype=torch.float32)
    gate_vec = torch.randn((D,), generator=g, dtype=torch.float32)  # Qwen4 ffn_gate_inp_shexp [D] fp32

    # 5a. Dense SharedExpertWeights + Qwen4 sigmoid gate
    wg = torch.randn((I_s, D), generator=g, dtype=torch.float32) * 0.05
    wu = torch.randn((I_s, D), generator=g, dtype=torch.float32) * 0.05
    wd = torch.randn((D, I_s), generator=g, dtype=torch.float32) * 0.05
    sh_dense = SharedExpertWeights(gate_weight=wg, up_weight=wu, down_weight=wd)

    y_sh = shared_expert_forward(x, sh_dense, sigmoid_gate_weight=gate_vec)
    # Exact fp64 reference
    x64 = x.double()
    ref_dense = ((F.silu(x64 @ wg.double().T) * (x64 @ wu.double().T)) @ wd.double().T)
    ref_gate = torch.sigmoid(x64 @ gate_vec.double()).unsqueeze(-1)
    ref_dense_gated = (ref_dense * ref_gate).float()
    diff_d, _ = _check_tol(y_sh, ref_dense_gated, "Shared dense + Qwen4 gate")

    # 5b. Packed-plane SharedExpertWeights (2-plane SIGNED_R128) + Qwen4 sigmoid gate
    sh_exp1 = _make_synthetic_experts(g, E=1, D=D, I=I_s, max_planes=2, rotation=Rotation.SIGNED_R128)
    sh_packed = SharedExpertWeights(
        gate_p=[t[0] for t in sh_exp1.gate_p],  # type: ignore[index]
        gate_s=[t[0] for t in sh_exp1.gate_s],  # type: ignore[index]
        up_p=[t[0] for t in sh_exp1.up_p],      # type: ignore[index]
        up_s=[t[0] for t in sh_exp1.up_s],      # type: ignore[index]
        down_p=[t[0] for t in sh_exp1.down_p],
        down_s=[t[0] for t in sh_exp1.down_s],
        group_size=128,
        rotation=Rotation.SIGNED_R128,
    )
    y_sh_p = shared_expert_forward(x, sh_packed, sigmoid_gate_weight=gate_vec)
    ref_packed = _ref_moe_f64(x, sh_exp1, torch.zeros((N, 1), dtype=torch.int32), torch.ones((N, 1), dtype=torch.float32))
    ref_packed_gated = (ref_packed.double() * ref_gate).float()
    diff_p, _ = _check_tol(y_sh_p, ref_packed_gated, "Shared packed 2-plane + Qwen4 gate")

    # 5c. nn.Module shared expert + nn.Linear gate
    class _SwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, I_s, bias=False)
            self.up_proj = nn.Linear(D, I_s, bias=False)
            self.down_proj = nn.Linear(I_s, D, bias=False)
            with torch.no_grad():
                self.gate_proj.weight.copy_(wg)
                self.up_proj.weight.copy_(wu)
                self.down_proj.weight.copy_(wd)

    lin_gate = nn.Linear(D, 1, bias=False)
    with torch.no_grad():
        lin_gate.weight.copy_(gate_vec.unsqueeze(0))
    y_mod = shared_expert_forward(x, _SwiGLU(), sigmoid_gate_weight=lin_gate)
    _check_tol(y_mod, ref_dense_gated, "Shared nn.Module + nn.Linear gate")

    # 5d. End-to-end gathered_moe_forward WITH shared expert + Qwen4 gate (reusing x_rot!)
    routed_exp = _make_synthetic_experts(g, E=8, D=D, I=I_s, max_planes=2, rotation=Rotation.SIGNED_R128)
    r_w = torch.randn((8, D), generator=g, dtype=torch.float32)
    r_b = torch.randn((8,), generator=g, dtype=torch.float32)
    topk_idx, topk_w = fp32_router(x, r_w, bias=r_b, top_k=2, activation="sigmoid", routed_scaling_factor=3.66)
    y_total = gathered_moe_forward(
        x, routed_exp, topk_idx, topk_w, shared_expert=sh_packed, shared_gate_weight=gate_vec
    )
    y_ref_total = _ref_moe_f64(x, routed_exp, topk_idx, topk_w) + ref_packed_gated
    diff_tot, tol_tot = _check_tol(y_total, y_ref_total, "End-to-end routed + shared + Qwen4 gate")

    print(
        f"[PASS] Shared expert + Qwen4 fp32 sigmoid gate: dense Δ={diff_d:.3e}, "
        f"packed Δ={diff_p:.3e}, end-to-end Δ={diff_tot:.3e} <= {tol_tot:.3e}"
    )


# ---------------------------------------------------------------------------
# Test 6: ZERO Per-Expert Host Sync Verification (Static AST + Runtime Guard)
# ---------------------------------------------------------------------------
def test_zero_host_sync() -> None:
    import tritspeed_kernels.moe as moe_mod

    # 6a. Static AST inspection of all forward-path functions in moe.py
    forward_funcs = [
        moe_mod.fp32_router,
        moe_mod.group_tokens_by_expert,
        moe_mod.gathered_moe_forward,
        moe_mod.shared_expert_forward,
        moe_mod._grouped_ternary_mm_pytorch,
        moe_mod._dequant_indexed_planes_fp32,
        moe_mod._dequant_all_experts_fp32,
        moe_mod._triton_gathered_ternary_mm,
        moe_mod._triton_dequant_multiplane_bf16,
        moe_mod._try_cuda_grouped_mm_forward,
    ]
    forbidden_attrs = {"nonzero", "item", "tolist", "cpu"}
    for fn in forward_funcs:
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in forbidden_attrs:
                    raise AssertionError(
                        f"Host-sync call `.{node.func.attr}()` found in forward function `{fn.__name__}`!"
                    )

    # 6b. Runtime monkey-patch guard on Tensor.nonzero / Tensor.item / Tensor.tolist
    g = torch.Generator().manual_seed(999)
    experts = _make_synthetic_experts(
        g,
        E=16,
        D=256,
        I=64,
        max_planes=3,
        planes_per_expert=torch.tensor([1, 2, 3, 2] * 4, dtype=torch.int32),
        group_size=64,
        rotation=Rotation.SIGNED_R128,
    )
    x = torch.randn((8, 256), generator=g, dtype=torch.float32)
    r_w = torch.randn((16, 256), generator=g, dtype=torch.float32)
    r_b = torch.randn((16,), generator=g, dtype=torch.float32)
    sh_w = SharedExpertWeights(
        gate_weight=torch.randn((64, 256), generator=g),
        up_weight=torch.randn((64, 256), generator=g),
        down_weight=torch.randn((256, 64), generator=g),
    )
    sh_gate = torch.randn((256,), generator=g)

    sync_calls: list[str] = []
    orig_nonzero = torch.Tensor.nonzero
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def _forbid(name):
        def _wrapper(self, *args, **kwargs):
            sync_calls.append(name)
            raise RuntimeError(f"Forbidden host-sync Tensor.{name}() called in MoE forward!")
        return _wrapper

    try:
        torch.Tensor.nonzero = _forbid("nonzero")  # type: ignore[method-assign]
        torch.Tensor.item = _forbid("item")        # type: ignore[method-assign]
        torch.Tensor.tolist = _forbid("tolist")    # type: ignore[method-assign]

        topk_idx, topk_w = fp32_router(x, r_w, bias=r_b, top_k=4, activation="sigmoid", tie_rule="stable")
        _ = group_tokens_by_expert(topk_idx, experts.E)
        _ = gathered_moe_forward(x, experts, topk_idx, topk_w, shared_expert=sh_w, shared_gate_weight=sh_gate)
    finally:
        torch.Tensor.nonzero = orig_nonzero  # type: ignore[method-assign]
        torch.Tensor.item = orig_item        # type: ignore[method-assign]
        torch.Tensor.tolist = orig_tolist    # type: ignore[method-assign]

    assert len(sync_calls) == 0, f"Detected host-sync calls: {sync_calls}"

    # 6c. CUDA strict sync debug mode test (runs automatically on GB10 / any CUDA GPU)
    cuda_tested = False
    if torch.cuda.is_available():
        cuda_tested = True
        vecs = load_file(str(default_vectors_path()))
        experts_gpu = ExpertWeights(
            gate_p=[vecs["C_gate_p1"], vecs["C_gate_p2"]],
            gate_s=[vecs["C_gate_s1"], vecs["C_gate_s2"]],
            up_p=[vecs["C_up_p1"], vecs["C_up_p2"]],
            up_s=[vecs["C_up_s1"], vecs["C_up_s2"]],
            down_p=[vecs["C_down_p1"], vecs["C_down_p2"]],
            down_s=[vecs["C_down_s1"], vecs["C_down_s2"]],
            group_size=128,
            planes_per_expert=2,
            rotation=Rotation.SIGNED_R128,
        ).to("cuda")
        x_gpu = vecs["C_x"].cuda()
        idx_gpu = vecs["C_topk_idx"].cuda()
        w_gpu = vecs["C_topk_w"].cuda()
        # Warmup JIT compilation before enabling error-on-sync mode
        y_gpu = gathered_moe_forward(x_gpu, experts_gpu, idx_gpu, w_gpu)
        _check_tol(y_gpu.cpu(), vecs["C_y"], "CUDA Triton Vector C")

        experts_mix_gpu = experts.to("cuda")
        x_m_gpu = x.cuda()
        r_w_gpu = r_w.cuda()
        r_b_gpu = r_b.cuda()
        _ = gathered_moe_forward(
            x_m_gpu,
            experts_mix_gpu,
            *fp32_router(x_m_gpu, r_w_gpu, bias=r_b_gpu, top_k=4),
        )
        torch.cuda.synchronize()

        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            t_idx, t_w = fp32_router(x_m_gpu, r_w_gpu, bias=r_b_gpu, top_k=4, tie_rule="stable")
            _ = group_tokens_by_expert(t_idx, experts_mix_gpu.E)
            _ = gathered_moe_forward(x_m_gpu, experts_mix_gpu, t_idx, t_w)
            _ = gathered_moe_forward(x_gpu, experts_gpu, idx_gpu, w_gpu)
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)

        y_mix_gpu = gathered_moe_forward(
            x_m_gpu, experts_mix_gpu, *fp32_router(x_m_gpu, r_w_gpu, bias=r_b_gpu, top_k=4)
        ).cpu()
        y_mix_cpu = gathered_moe_forward(x, experts, *fp32_router(x, r_w, bias=r_b, top_k=4))
        _check_tol(y_mix_gpu, y_mix_cpu, "CUDA Triton mixed-planes vs CPU")

    print(
        f"[PASS] Zero-host-sync verified: AST static check (0 forbidden calls), "
        f"runtime Tensor guard (0 syncs), CUDA sync_debug_mode={'TESTED' if cuda_tested else 'skipped (CPU-only host)'}"
    )


def main() -> None:
    print("=" * 72)
    print("Section C Test Suite: Gathered Small Experts & FP32 Top-K Routing")
    print("=" * 72)
    test_vector_c_parity()
    test_fp32_router()
    test_group_tokens_by_expert()
    test_moving_parameters()
    test_shared_expert_and_qwen4_gate()
    test_zero_host_sync()
    print("=" * 72)
    print("ALL SECTION C TESTS PASSED (100%)")
    print("=" * 72)


if __name__ == "__main__":
    main()
