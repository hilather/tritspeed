"""Arch-free twinplane MoE conversion math (spec §4.1 & §4.4, MIT, tritspeed).

Ported from the research twinplane converter (`qwen4_convert.py`) with all architecture-specific
forward/capture/eval/research code stripped out. Operates strictly on:
  - W_gate [E, I, D], W_up [E, I, D], W_down [E, D, I]
  - X [N, D] (bf16), topk_idx [N, K] (int64/int32), topk_w [N, K] (float32)

Recipe defaults (spec §4.1):
  - Rotation: unsigned H128/sqrt(128) blockwise (`prism.hadamard`, block_size=128, identity signs)
  - Two ternary planes per row, fp16 scale per 128 weights (`g=128`, `lam=0.0`)
  - Per-expert GPTQ with Empirical-Bayes Hessian shrinkage toward layer mean (`shrink_n0=64.0`, `damp=0.01`)
  - Scale polish: `diag_h_legacy` (default, the measured champion) or `full_h` (or `none`)
  - Per-expert Bussgang gain folded into down scales of both planes (`prior=32.0`, clamp `[0.90, 1.18]`)
  - One-plane share: lowest `drop_sum = sum_t w_te^2 ||f_2p(x_t) - g_1p * f_p1(x_t)||^2`, with
    diagonal-second-moment weighted LS plane-1 refit (`shrink_n0=64.0`) and 1-plane Bussgang gain
    (`prior=32.0`, clamp `[0.90, 1.30]`) folded into 1p down scales.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

POLISH_MODES = ("diag_h_legacy", "full_h", "none")
DEFAULT_POLISH = "diag_h_legacy"  # spec §4.1: measured champion is the default
ROT_MODES = ("h128", "r2048_r256")
DEFAULT_ROT = "h128"

# ---------------------------------------------------------------------------
# Fast Hadamard-128 and Optional Signed-Hadamard Rotation
# ---------------------------------------------------------------------------
_H128_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_RMAT_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}
_ROT_STATE = {"mode": DEFAULT_ROT}


def set_rot_mode(mode: str) -> None:
    if mode not in ROT_MODES:
        raise ValueError(f"rot mode must be one of {ROT_MODES}, got {mode!r}")
    _ROT_STATE["mode"] = mode


def get_h128(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (device, dtype)
    h = _H128_CACHE.get(key)
    if h is None:
        m = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(7):  # 2^7 = 128
            m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
        m = (m / math.sqrt(128.0)).to(device=device, dtype=dtype).contiguous()
        _H128_CACHE[key] = m
        h = m
    return h


def apply_h128(x: torch.Tensor) -> torch.Tensor:
    """Apply normalized orthogonal H128/sqrt(128) along the last dimension (must be divisible by 128)."""
    orig_shape = x.shape
    if orig_shape[-1] % 128 != 0:
        raise ValueError(f"apply_h128 requires last dim divisible by 128, got {orig_shape[-1]}")
    h = get_h128(x.device, x.dtype)
    return torch.matmul(x.reshape(-1, orig_shape[-1] // 128, 128), h).reshape(orig_shape)


def _signed_hadamard_signs(dim: int, seed: int) -> np.ndarray:
    return np.random.RandomState(seed).choice([-1, 1], size=dim).astype(np.int8)


def _signed_hadamard(dim: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (dim, seed, str(device), dtype)
    m = _RMAT_CACHE.get(key)
    if m is None:
        if dim <= 0 or (dim & (dim - 1)) != 0:
            raise ValueError(f"signed_hadamard dim must be a power of 2, got {dim}")
        h = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(int(round(math.log2(dim)))):
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = h / math.sqrt(float(dim))
        signs = torch.from_numpy(_signed_hadamard_signs(dim, seed).astype(np.float32))
        m = (signs[:, None] * h).to(device=device, dtype=dtype).contiguous()
        _RMAT_CACHE[key] = m
    return m


def _blockwise(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    b = m.shape[0]
    sh = x.shape
    return torch.matmul(x.reshape(-1, sh[-1] // b, b), m).reshape(sh)


def rot_in(x: torch.Tensor, rot_mode: str | None = None) -> torch.Tensor:
    """Rotate along the last axis = gate/up input dimension."""
    mode = rot_mode or _ROT_STATE["mode"]
    if mode == "h128":
        return apply_h128(x)
    return torch.matmul(x, _signed_hadamard(x.shape[-1], 404, x.device, x.dtype))


def rot_mid(x: torch.Tensor, rot_mode: str | None = None) -> torch.Tensor:
    """Rotate along the last axis = expert intermediate (down_proj input) dimension."""
    mode = rot_mode or _ROT_STATE["mode"]
    if mode == "h128":
        return apply_h128(x)
    return _blockwise(x, _signed_hadamard(min(256, x.shape[-1]), 505, x.device, x.dtype))


def unrot_in(w: torch.Tensor, rot_mode: str | None = None) -> torch.Tensor:
    mode = rot_mode or _ROT_STATE["mode"]
    if mode == "h128":
        return apply_h128(w)
    return torch.matmul(w, _signed_hadamard(w.shape[-1], 404, w.device, w.dtype).T)


def unrot_mid(w: torch.Tensor, rot_mode: str | None = None) -> torch.Tensor:
    mode = rot_mode or _ROT_STATE["mode"]
    if mode == "h128":
        return apply_h128(w)
    return _blockwise(w, _signed_hadamard(min(256, w.shape[-1]), 505, w.device, w.dtype).T)


# ---------------------------------------------------------------------------
# 2-bit Packed Balanced Ternary Primitives (matches §3.4 plane file wire format)
# ---------------------------------------------------------------------------
_LUT2B_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def get_lut2b(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (device, dtype)
    lut = _LUT2B_CACHE.get(key)
    if lut is None:
        vals = torch.arange(256, dtype=torch.int32)
        t0 = ((vals >> 0) & 3) - 1
        t1 = ((vals >> 2) & 3) - 1
        t2 = ((vals >> 4) & 3) - 1
        t3 = ((vals >> 6) & 3) - 1
        table = torch.stack([t0, t1, t2, t3], dim=-1).clamp(-1, 1).to(device=device, dtype=dtype).contiguous()
        _LUT2B_CACHE[key] = table
        lut = table
    return lut


def pack_trits_2bit(t: torch.Tensor) -> torch.Tensor:
    """Pack int8 trits in {-1, 0, +1} -> uint8 (4 trits/byte, code = trit + 1, LSB-first)."""
    assert t.shape[-1] % 4 == 0
    u = (t.to(torch.int16) + 1).clamp_(0, 2).to(torch.uint8)
    u = u.reshape(*t.shape[:-1], t.shape[-1] // 4, 4)
    return (u[..., 0] | (u[..., 1] << 2) | (u[..., 2] << 4) | (u[..., 3] << 6)).contiguous()


def unpack_trits_2bit(packed: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    lut = get_lut2b(packed.device, dtype)
    out = lut[packed.to(torch.int32)]
    return out.reshape(*packed.shape[:-1], packed.shape[-1] * 4)


def dequant_plane(packed: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    t = unpack_trits_2bit(packed, dtype=dtype)
    sh = t.shape
    t = t.view(*sh[:-1], sh[-1] // 128, 128)
    return (t * scales.to(dtype=dtype).unsqueeze(-1)).reshape(sh)


def dequant_2p_sum(
    p1: torch.Tensor, s1: torch.Tensor, p2: torch.Tensor, s2: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    return dequant_plane(p1, s1, dtype) + dequant_plane(p2, s2, dtype)


# ---------------------------------------------------------------------------
# Batched Block-128 Joint Two-Plane GPTQ + Scale Polish
# ---------------------------------------------------------------------------
_PAIRS = torch.tensor([(t1, t2) for t1 in (-1, 0, 1) for t2 in (-1, 0, 1)], dtype=torch.float32)


@torch.no_grad()
def fit_2p_init_scales_batch(
    W: torch.Tensor, g: int = 128, lam: float = 0.0, iters: int = 6
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = W.device
    pairs = _PAIRS.to(dev)
    p1 = pairs[:, 0].view(1, 1, 1, 1, 9)
    p2 = pairs[:, 1].view(1, 1, 1, 1, 9)

    B, Out, In = W.shape
    ng = In // g
    X = W.reshape(B, Out, ng, g).float()

    s1 = X.abs().mean(dim=-1, keepdim=True) * 1.35
    T1 = torch.clamp(torch.round(X / s1.clamp_min(1e-8)), -1.0, 1.0)
    s1 = (X * T1).sum(dim=-1, keepdim=True) / (T1 * T1).sum(dim=-1, keepdim=True).clamp_min(1.0)
    R = X - s1 * T1
    s2 = R.abs().mean(dim=-1, keepdim=True) * 1.35
    T2 = torch.clamp(torch.round(R / s2.clamp_min(1e-8)), -1.0, 1.0)
    s2 = (R * T2).sum(dim=-1, keepdim=True) / (T2 * T2).sum(dim=-1, keepdim=True).clamp_min(1.0)

    X_exp = X.unsqueeze(-1)
    for _ in range(iters):
        s1_e = s1.unsqueeze(-1)
        s2_e = s2.unsqueeze(-1)
        lv = s1_e * p1 + s2_e * p2
        cost = (X_exp - lv).pow(2)
        if lam > 0.0:
            cost = cost + lam * (X_exp - s1_e * p1).pow(2)
        idx = cost.argmin(dim=-1)
        T1 = pairs[idx, 0]
        T2 = pairs[idx, 1]

        a11 = (1.0 + lam) * (T1 * T1).sum(dim=-1) + 1e-8
        a12 = (T1 * T2).sum(dim=-1)
        a22 = (T2 * T2).sum(dim=-1) + 1e-8
        b1 = (1.0 + lam) * (X * T1).sum(dim=-1)
        b2 = (X * T2).sum(dim=-1)
        det = (a11 * a22 - a12 * a12).clamp_min(1e-8)
        s1_new = ((a22 * b1 - a12 * b2) / det).abs()
        s2_new = ((-a12 * b1 + a11 * b2) / det).abs()
        hi = torch.maximum(s1_new, s2_new)
        lo = torch.minimum(s1_new, s2_new)
        s1 = hi.unsqueeze(-1)
        s2 = lo.unsqueeze(-1)

    return s1.squeeze(-1), s2.squeeze(-1)


@torch.no_grad()
def cholesky_hinv_batch(H: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    B, D, _ = H.shape
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    mean_d = diag.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    eye = torch.eye(D, device=H.device, dtype=torch.float32).unsqueeze(0)
    for mult in (1.0, 5.0, 25.0, 100.0):
        try:
            H_try = H.float() + (damp * mult * mean_d).unsqueeze(-1) * eye
            Lh = torch.linalg.cholesky(H_try)
            Hinv = torch.cholesky_inverse(Lh)
            Hinv = 0.5 * (Hinv + Hinv.transpose(-1, -2))
            return torch.linalg.cholesky(Hinv)
        except RuntimeError:
            continue
    return eye.expand(B, D, D).clone()


@torch.no_grad()
def _polish_group_scales_h(
    W_rot: torch.Tensor, T1: torch.Tensor, T2: torch.Tensor, H1: torch.Tensor, g: int = 128, lam: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagonal-Hessian group scale polish (`diag_h_legacy`, measured champion default per spec §4.1)."""
    B, Out, In = W_rot.shape
    ng = In // g
    t1 = T1.float().view(B, Out, ng, g)
    t2 = T2.float().view(B, Out, ng, g)
    d_w = torch.diagonal(H1, dim1=-2, dim2=-1).view(B, 1, ng, g).clamp_min(1e-8)
    X = W_rot.float().view(B, Out, ng, g)

    a11 = (1.0 + lam) * (d_w * t1 * t1).sum(dim=-1) + 1e-8
    a12 = (d_w * t1 * t2).sum(dim=-1)
    a22 = (d_w * t2 * t2).sum(dim=-1) + 1e-8
    b1 = (1.0 + lam) * (d_w * X * t1).sum(dim=-1)
    b2 = (d_w * X * t2).sum(dim=-1)
    det = (a11 * a22 - a12 * a12).clamp_min(1e-8)
    s1 = ((a22 * b1 - a12 * b2) / det).abs()
    s2 = ((-a12 * b1 + a11 * b2) / det).abs()
    return torch.maximum(s1, s2), torch.minimum(s1, s2)


@torch.no_grad()
def _polish_group_scales_full_h(
    W_rot: torch.Tensor,
    T1: torch.Tensor,
    T2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    H: torch.Tensor,
    *,
    g: int = 128,
    sweeps: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-Hessian Gauss-Seidel block-coordinate Newton group scale polish (`full_h`)."""
    B, Out, In = W_rot.shape
    ng = In // g
    Wf = W_rot.float()
    Hf = H.float()
    t1 = T1.float()
    t2 = T2.float()
    s1 = s1.float().clone()
    s2 = s2.float().clone()
    for _ in range(sweeps):
        Q = (t1.view(B, Out, ng, g) * s1.unsqueeze(-1) + t2.view(B, Out, ng, g) * s2.unsqueeze(-1)).reshape(B, Out, In)
        RH = torch.bmm(Wf - Q, Hf)
        for b in range(ng):
            c0, c1 = b * g, (b + 1) * g
            H_bb = Hf[:, c0:c1, c0:c1]
            rh_b = RH[:, :, c0:c1]
            t1_b = t1[:, :, c0:c1]
            t2_b = t2[:, :, c0:c1]
            t1H = torch.bmm(t1_b, H_bb)
            t2H = torch.bmm(t2_b, H_bb)
            a11 = (t1H * t1_b).sum(dim=-1)
            a12 = (t1H * t2_b).sum(dim=-1)
            a22 = (t2H * t2_b).sum(dim=-1)
            reg = 1e-3 * (a11 + a22).clamp_min(1e-6)
            a11 = a11 + reg
            a22 = a22 + reg
            b1 = (rh_b * t1_b).sum(dim=-1)
            b2 = (rh_b * t2_b).sum(dim=-1)
            det = (a11 * a22 - a12 * a12).clamp_min(1e-8)
            ds1 = (a22 * b1 - a12 * b2) / det
            ds2 = (-a12 * b1 + a11 * b2) / det
            lim1 = 0.25 * s1[:, :, b].abs().clamp_min(1e-6)
            lim2 = 0.25 * s2[:, :, b].abs().clamp_min(1e-6)
            new_s1 = (s1[:, :, b] + ds1.clamp(-lim1, lim1)).clamp_min(0.0)
            new_s2 = (s2[:, :, b] + ds2.clamp(-lim2, lim2)).clamp_min(0.0)
            d_q = (new_s1 - s1[:, :, b]).unsqueeze(-1) * t1_b + (new_s2 - s2[:, :, b]).unsqueeze(-1) * t2_b
            s1[:, :, b] = new_s1
            s2[:, :, b] = new_s2
            RH = RH - torch.bmm(d_q, Hf[:, c0:c1, :])
    return s1, s2


@torch.no_grad()
def block_gptq_2p_batch(
    W_rot: torch.Tensor,
    H_rot: torch.Tensor,
    *,
    lam: float = 0.0,
    g: int = 128,
    damp: float = 0.01,
    polish_scales: bool = True,
    polish: str = DEFAULT_POLISH,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joint two-plane block-128 GPTQ solver.

    `polish` selects `"diag_h_legacy"` (default, measured champion per spec §4.1),
    `"full_h"`, or `"none"`.
    """
    if polish not in POLISH_MODES:
        raise ValueError(f"polish must be one of {POLISH_MODES}, got {polish!r}")
    dev = W_rot.device
    B, Out, In = W_rot.shape
    if In % g != 0:
        raise ValueError(f"weight input width {In} must be divisible by group size {g}")
    ng = In // g
    pairs = _PAIRS.to(dev)
    p1_v = pairs[:, 0].view(1, 1, 9)
    p2_v = pairs[:, 1].view(1, 1, 9)

    L = cholesky_hinv_batch(H_rot, damp=damp)
    s1 = torch.empty((B, Out, ng), device=dev, dtype=torch.float32)
    s2 = torch.empty((B, Out, ng), device=dev, dtype=torch.float32)

    W_tot = W_rot.float().clone()
    T1_out = torch.empty((B, Out, In), device=dev, dtype=torch.int8)
    T2_out = torch.empty((B, Out, In), device=dev, dtype=torch.int8)

    for b_idx in range(ng):
        c0 = b_idx * g
        c1 = c0 + g
        s1_blk, s2_blk = fit_2p_init_scales_batch(W_tot[:, :, c0:c1], g=g, lam=lam, iters=4)
        s1[:, :, b_idx] = s1_blk.squeeze(-1)
        s2[:, :, b_idx] = s2_blk.squeeze(-1)

        s1_c = s1[:, :, b_idx].unsqueeze(-1)
        s2_c = s2[:, :, b_idx].unsqueeze(-1)
        lv_tot = s1_c * p1_v + s2_c * p2_v

        L_blk = L[:, c0:c1, c0:c1]
        Err_tot = torch.zeros((B, Out, g), device=dev, dtype=torch.float32)
        w_tot_blk = W_tot[:, :, c0:c1].clone()

        for j in range(g):
            wt = w_tot_blk[:, :, j]
            cost = (wt.unsqueeze(-1) - lv_tot).pow(2)
            idx = cost.argmin(dim=-1)
            t1_j = pairs[idx, 0]
            t2_j = pairs[idx, 1]
            T1_out[:, :, c0 + j] = t1_j.to(torch.int8)
            T2_out[:, :, c0 + j] = t2_j.to(torch.int8)

            q_j = s1[:, :, b_idx] * t1_j + s2[:, :, b_idx] * t2_j
            l_jj = L_blk[:, j, j].unsqueeze(-1).clamp_min(1e-8)
            e_tot = (wt - q_j) / l_jj
            Err_tot[:, :, j] = e_tot
            if j + 1 < g:
                l_col = L_blk[:, j + 1 :, j]
                w_tot_blk[:, :, j + 1 :] -= e_tot.unsqueeze(-1) * l_col.unsqueeze(1)

        if c1 < In:
            L_rem = L[:, c1:, c0:c1]
            W_tot[:, :, c1:] -= torch.bmm(Err_tot, L_rem.transpose(1, 2))

    if polish_scales and polish == "full_h":
        s1, s2 = _polish_group_scales_full_h(W_rot, T1_out, T2_out, s1, s2, H_rot, g=g)
    elif polish_scales and polish == "diag_h_legacy":
        s1, s2 = _polish_group_scales_h(W_rot, T1_out, T2_out, H_rot, g=g, lam=lam)

    return pack_trits_2bit(T1_out), s1.to(torch.float16), pack_trits_2bit(T2_out), s2.to(torch.float16)


# ---------------------------------------------------------------------------
# Helper: Sort Calibration Tokens by Expert
# ---------------------------------------------------------------------------
def _sort_tokens_by_expert(
    topk_idx: torch.Tensor, topk_w: torch.Tensor, E: int
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    N, K = topk_idx.shape
    dev = topk_idx.device
    flat_e = topk_idx.long().reshape(-1)
    flat_w = topk_w.float().reshape(-1)
    tok_ids = torch.arange(N, device=dev).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=False)
    sorted_e = flat_e.index_select(0, order)
    sorted_tok = tok_ids.index_select(0, order)
    sorted_w = flat_w.index_select(0, order)
    counts = torch.bincount(sorted_e, minlength=E).tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    return sorted_tok, sorted_w, counts, offsets


# ---------------------------------------------------------------------------
# Stage 1: Arch-Free Two-Plane Layer GPTQ + Per-Expert Bussgang Fold
# ---------------------------------------------------------------------------
@torch.no_grad()
def convert_and_bussgang_layer(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    X: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    layer_idx: int = 0,
    shrink_n0: float = 64.0,
    bussgang_prior: float = 32.0,
    bussgang_clamp: tuple[float, float] = (0.90, 1.18),
    chunk_experts: int = 64,
    polish: str = DEFAULT_POLISH,
    rot: str = DEFAULT_ROT,
    damp: float = 0.01,
    g: int = 128,
) -> dict[str, Any]:
    """Convert one MoE layer's routed experts (gate, up, down) to two ternary planes + Bussgang fold.

    Inputs (on target compute device):
      W_gate:   [E, I, D] (bf16/f16/f32)
      W_up:     [E, I, D]
      W_down:   [E, D, I]
      X:        [N, D] (bf16)
      topk_idx: [N, K] (int64/int32)
      topk_w:   [N, K] (float32)
    """
    t0 = time.time()
    set_rot_mode(rot)
    if polish not in POLISH_MODES:
        raise ValueError(f"polish must be one of {POLISH_MODES}, got {polish!r}")

    dev = W_gate.device
    Wg_all = W_gate.to(device=dev, dtype=torch.bfloat16)
    Wu_all = W_up.to(device=dev, dtype=torch.bfloat16)
    Wd_all = W_down.to(device=dev, dtype=torch.bfloat16)
    X_bf = X.to(device=dev, dtype=torch.bfloat16)
    topk_idx = topk_idx.to(device=dev, dtype=torch.long)
    topk_w = topk_w.to(device=dev, dtype=torch.float32)

    E, I, D = Wg_all.shape
    N = X_bf.shape[0]
    if Wu_all.shape != (E, I, D) or Wd_all.shape != (E, D, I):
        raise ValueError(f"inconsistent expert shapes: gate={Wg_all.shape}, up={Wu_all.shape}, down={Wd_all.shape}")
    if D % g != 0 or I % g != 0:
        raise ValueError(f"expert dimensions D={D}, I={I} must be divisible by group size {g}")

    X_rot = rot_in(X_bf.float(), rot)  # [N, D] fp32
    H_in_layer = (X_rot.T @ X_rot) / max(1, N)
    sorted_tok, _sorted_w, counts, offsets = _sort_tokens_by_expert(topk_idx, topk_w, E)

    # Layer-wide mid-Hessian (sample every 4th expert for E >= 16, matching qwen4_convert.py; all for small E)
    H_mid_sum = torch.zeros((I, I), device=dev, dtype=torch.float32)
    mid_n = 0
    step = 4 if E >= 16 else 1
    for pass_step in (step, 1):
        for e in range(0, E, pass_step):
            s0, s1 = offsets[e], offsets[e + 1]
            if s1 > s0:
                xe = X_bf.index_select(0, sorted_tok[s0:s1])
                h = rot_mid((F.silu(F.linear(xe, Wg_all[e])) * F.linear(xe, Wu_all[e])).float(), rot)
                H_mid_sum += h.T @ h
                mid_n += h.shape[0]
        if mid_n > 0 or pass_step == 1:
            break
    H_mid_layer = H_mid_sum / max(1, mid_n)

    p1_packed: dict[str, list[torch.Tensor]] = {"gate": [], "up": [], "down": []}
    p1_scales: dict[str, list[torch.Tensor]] = {"gate": [], "up": [], "down": []}
    p2_packed: dict[str, list[torch.Tensor]] = {"gate": [], "up": [], "down": []}
    p2_scales: dict[str, list[torch.Tensor]] = {"gate": [], "up": [], "down": []}

    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        C = e1 - e0
        H_in_c = torch.empty((C, D, D), device=dev, dtype=torch.float32)
        H_mid_c = torch.empty((C, I, I), device=dev, dtype=torch.float32)
        Wg_c = torch.empty((C, I, D), device=dev, dtype=torch.float32)
        Wu_c = torch.empty((C, I, D), device=dev, dtype=torch.float32)
        Wd_c = torch.empty((C, D, I), device=dev, dtype=torch.float32)

        for ic, e in enumerate(range(e0, e1)):
            wg_e = Wg_all[e].float()
            wu_e = Wu_all[e].float()
            wd_e = Wd_all[e].float()
            Wg_c[ic] = rot_in(wg_e, rot)
            Wu_c[ic] = rot_in(wu_e, rot)
            Wd_c[ic] = rot_mid(wd_e, rot)

            s0, s1 = offsets[e], offsets[e + 1]
            ne = s1 - s0
            if ne > 0:
                t_e = sorted_tok[s0:s1]
                xr = X_rot.index_select(0, t_e)
                alpha = ne / (ne + shrink_n0)
                H_in_c[ic] = alpha * ((xr.T @ xr) / ne) + (1.0 - alpha) * H_in_layer

                xe = X_bf.index_select(0, t_e)
                h_mid = rot_mid(
                    (F.silu(F.linear(xe, wg_e.to(xe.dtype))) * F.linear(xe, wu_e.to(xe.dtype))).float(),
                    rot,
                )
                H_mid_c[ic] = alpha * ((h_mid.T @ h_mid) / ne) + (1.0 - alpha) * H_mid_layer
            else:
                H_in_c[ic] = H_in_layer
                H_mid_c[ic] = H_mid_layer

        for name, W_mat, H_mat in (("gate", Wg_c, H_in_c), ("up", Wu_c, H_in_c), ("down", Wd_c, H_mid_c)):
            t1p, s1p, t2p, s2p = block_gptq_2p_batch(
                W_mat, H_mat, lam=0.0, g=g, damp=damp, polish_scales=True, polish=polish
            )
            p1_packed[name].append(t1p.cpu())
            p1_scales[name].append(s1p.cpu())
            p2_packed[name].append(t2p.cpu())
            p2_scales[name].append(s2p.cpu())

        del H_in_c, H_mid_c, Wg_c, Wu_c, Wd_c

    ld: dict[str, Any] = {
        "packed_p1": {k: torch.cat(v, dim=0) for k, v in p1_packed.items()},
        "scales_p1": {k: torch.cat(v, dim=0) for k, v in p1_scales.items()},
        "packed_p2": {k: torch.cat(v, dim=0) for k, v in p2_packed.items()},
        "scales_p2": {k: torch.cat(v, dim=0) for k, v in p2_scales.items()},
    }

    # Zero-bit per-expert Bussgang fold (EB prior = 32 tokens, clamp [0.90, 1.18])
    X_rot_bf = X_rot.to(torch.bfloat16)
    num_e = torch.zeros(E, device=dev, dtype=torch.float64)
    den_e = torch.zeros(E, device=dev, dtype=torch.float64)
    err_pre_sq = 0.0
    ref_sq = 0.0
    ref_e = torch.zeros(E, device=dev, dtype=torch.float64)

    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        wg_q = dequant_2p_sum(
            ld["packed_p1"]["gate"][e0:e1].to(dev), ld["scales_p1"]["gate"][e0:e1].to(dev),
            ld["packed_p2"]["gate"][e0:e1].to(dev), ld["scales_p2"]["gate"][e0:e1].to(dev),
            torch.bfloat16,
        )
        wu_q = dequant_2p_sum(
            ld["packed_p1"]["up"][e0:e1].to(dev), ld["scales_p1"]["up"][e0:e1].to(dev),
            ld["packed_p2"]["up"][e0:e1].to(dev), ld["scales_p2"]["up"][e0:e1].to(dev),
            torch.bfloat16,
        )
        wd_q = dequant_2p_sum(
            ld["packed_p1"]["down"][e0:e1].to(dev), ld["scales_p1"]["down"][e0:e1].to(dev),
            ld["packed_p2"]["down"][e0:e1].to(dev), ld["scales_p2"]["down"][e0:e1].to(dev),
            torch.bfloat16,
        )
        for ic, e in enumerate(range(e0, e1)):
            s0, s1 = offsets[e], offsets[e + 1]
            if s1 == s0:
                continue
            t_e = sorted_tok[s0:s1]
            xe = X_bf.index_select(0, t_e)
            xr = X_rot_bf.index_select(0, t_e)
            y_fp = F.linear(F.silu(F.linear(xe, Wg_all[e])) * F.linear(xe, Wu_all[e]), Wd_all[e]).float()
            hq = rot_mid(F.silu(F.linear(xr, wg_q[ic])) * F.linear(xr, wu_q[ic]), rot)
            y_q = F.linear(hq, wd_q[ic]).float()
            num_e[e] = (y_fp * y_q).sum(dtype=torch.float64)
            den_e[e] = (y_q * y_q).sum(dtype=torch.float64)
            err_pre_sq += (y_fp - y_q).pow(2).sum(dtype=torch.float64).item()
            ref_sq += y_fp.pow(2).sum(dtype=torch.float64).item()
            ref_e[e] = y_fp.pow(2).sum(dtype=torch.float64)
        del wg_q, wu_q, wd_q

    g_layer = float((num_e.sum() / den_e.sum().clamp_min(1e-8)).item()) if float(den_e.sum().item()) > 1e-8 else 1.0
    cnt_t = torch.tensor(counts, device=dev, dtype=torch.float64)
    g_raw = torch.where(den_e > 1e-6, num_e / den_e.clamp_min(1e-8), torch.full_like(num_e, g_layer))
    w_eb = cnt_t / (cnt_t + bussgang_prior)
    g_e = (w_eb * g_raw + (1.0 - w_eb) * g_layer).clamp(bussgang_clamp[0], bussgang_clamp[1]).float().cpu()

    # Fold g_e into BOTH plane-1 and plane-2 down scales
    ld["scales_p1"]["down"] = (ld["scales_p1"]["down"].float() * g_e.view(E, 1, 1)).to(torch.float16)
    ld["scales_p2"]["down"] = (ld["scales_p2"]["down"].float() * g_e.view(E, 1, 1)).to(torch.float16)

    g_dev = g_e.to(dev, torch.float64)
    err_post_sq = float((ref_e - 2.0 * g_dev * num_e + g_dev * g_dev * den_e).clamp_min(0).sum())

    ld["bussgang_g_e"] = g_e
    ld["bussgang_clamp"] = list(bussgang_clamp)
    ld["damp"] = damp
    ld["shrink_n0"] = shrink_n0
    ld["polish"] = polish
    ld["rot_mode"] = rot
    ld["stats"] = {
        "layer_idx": layer_idx,
        "seconds": round(time.time() - t0, 2),
        "g_layer": round(g_layer, 5),
        "g_min": round(float(g_e.min()), 5),
        "g_max": round(float(g_e.max()), 5),
        "g_mean": round(float(g_e.mean()), 5),
        "pre_buss_rel_rmse": round(math.sqrt(err_pre_sq / max(1e-8, ref_sq)), 5),
        "post_buss_rel_rmse": round(math.sqrt(err_post_sq / max(1e-8, ref_sq)), 5),
        "min_toks": min(counts),
        "median_toks": sorted(counts)[E // 2],
        "zero_tok_experts": sum(1 for c in counts if c == 0),
    }

    del X_rot, X_rot_bf
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return ld


# ---------------------------------------------------------------------------
# Stage 2: Plane-1 Diagonal-Second-Moment LS Refit + Exact Algebraic `drop_sum`
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_rung1b_sensitivity_and_refit(
    ld_rung1: dict[str, Any],
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    X: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    layer_idx: int = 0,
    shrink_n0: float = 64.0,
    bussgang_prior: float = 32.0,
    bussgang_clamp_1p: tuple[float, float] = (0.90, 1.30),
    chunk_experts: int = 64,
    g: int = 128,
) -> dict[str, Any]:
    """Refit plane-1 scales via diagonal-second-moment weighted LS, fold 1p Bussgang gain,
    and rank experts by exact algebraic `drop_sum = sum_{t in T_e} w_{t,e}^2 ||y_2p - g1p_e * y_1p||^2`.
    """
    t0 = time.time()
    rot = str(ld_rung1.get("rot_mode", DEFAULT_ROT))
    set_rot_mode(rot)

    dev = W_gate.device
    Wg_all = W_gate.to(device=dev, dtype=torch.bfloat16)
    Wu_all = W_up.to(device=dev, dtype=torch.bfloat16)
    Wd_all = W_down.to(device=dev, dtype=torch.bfloat16)
    X_bf = X.to(device=dev, dtype=torch.bfloat16)
    topk_idx = topk_idx.to(device=dev, dtype=torch.long)
    topk_w = topk_w.to(device=dev, dtype=torch.float32)

    E, I, D = Wg_all.shape

    X_rot = rot_in(X_bf.float(), rot)  # [N, D]
    X_rot_sq = X_rot.pow(2)
    X_rot_bf = X_rot.to(torch.bfloat16)
    d_in_layer = X_rot_sq.mean(dim=0).clamp_min(1e-8)
    sorted_tok, sorted_w, counts, offsets = _sort_tokens_by_expert(topk_idx, topk_w, E)

    # Precompute d_in_all [E, D] with Empirical-Bayes shrinkage
    d_in_all = torch.empty((E, D), device=dev, dtype=torch.float32)
    for e in range(E):
        s0, s1 = offsets[e], offsets[e + 1]
        ne = s1 - s0
        if ne > 0:
            alpha = ne / (ne + shrink_n0)
            d_in_all[e] = (
                alpha * X_rot_sq.index_select(0, sorted_tok[s0:s1]).mean(dim=0) + (1.0 - alpha) * d_in_layer
            ).clamp_min(1e-8)
        else:
            d_in_all[e] = d_in_layer
    del X_rot_sq

    s1_refit_gate = torch.empty_like(ld_rung1["scales_p1"]["gate"], dtype=torch.float16)
    s1_refit_up = torch.empty_like(ld_rung1["scales_p1"]["up"], dtype=torch.float16)
    s1_refit_down = torch.empty_like(ld_rung1["scales_p1"]["down"], dtype=torch.float16)

    # Pass 1: refit gate & up plane-1 scales + accumulate d_mid_experts [E, I]
    d_mid_experts = torch.zeros((E, I), device=dev, dtype=torch.float32)
    d_mid_sum = torch.zeros(I, device=dev, dtype=torch.float64)
    d_mid_cnt = 0

    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        C = e1 - e0
        d_g = d_in_all[e0:e1].view(C, 1, D // g, g)
        for proj_name, W_src, out_s in (("gate", Wg_all[e0:e1], s1_refit_gate), ("up", Wu_all[e0:e1], s1_refit_up)):
            W_r = rot_in(W_src.float(), rot).view(C, I, D // g, g)
            T1 = unpack_trits_2bit(ld_rung1["packed_p1"][proj_name][e0:e1].to(dev), dtype=torch.float32).view(
                C, I, D // g, g
            )
            s_new = ((d_g * W_r * T1).sum(dim=-1) / (d_g * T1 * T1).sum(dim=-1).clamp_min(1e-8)).clamp_min(0.0)
            out_s[e0:e1] = s_new.to(torch.float16).cpu()
            del W_r, T1, s_new

        wg1_c = dequant_plane(ld_rung1["packed_p1"]["gate"][e0:e1].to(dev), s1_refit_gate[e0:e1].to(dev), torch.bfloat16)
        wu1_c = dequant_plane(ld_rung1["packed_p1"]["up"][e0:e1].to(dev), s1_refit_up[e0:e1].to(dev), torch.bfloat16)
        for ic, e in enumerate(range(e0, e1)):
            s0, s1 = offsets[e], offsets[e + 1]
            ne = s1 - s0
            if ne > 0:
                xr_bf = X_rot_bf.index_select(0, sorted_tok[s0:s1])
                h1 = rot_mid((F.silu(F.linear(xr_bf, wg1_c[ic])) * F.linear(xr_bf, wu1_c[ic])).float(), rot)
                h1_sq = h1.pow(2)
                d_mid_experts[e] = h1_sq.mean(dim=0)
                d_mid_sum += h1_sq.sum(dim=0, dtype=torch.float64)
                d_mid_cnt += ne
        del wg1_c, wu1_c

    d_mid_layer = (d_mid_sum / max(1, d_mid_cnt)).float().clamp_min(1e-8)
    d_mid_all = torch.empty((E, I), device=dev, dtype=torch.float32)
    for e in range(E):
        ne = counts[e]
        if ne > 0:
            alpha = ne / (ne + shrink_n0)
            d_mid_all[e] = (alpha * d_mid_experts[e] + (1.0 - alpha) * d_mid_layer).clamp_min(1e-8)
        else:
            d_mid_all[e] = d_mid_layer

    # Pass 2: refit down scales + single-pass 1p Bussgang + exact algebraic drop_sum
    num_1p = torch.zeros(E, device=dev, dtype=torch.float64)
    den_1p = torch.zeros(E, device=dev, dtype=torch.float64)
    A_e = torch.zeros(E, device=dev, dtype=torch.float64)
    B_e = torch.zeros(E, device=dev, dtype=torch.float64)
    C_e = torch.zeros(E, device=dev, dtype=torch.float64)

    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        C = e1 - e0
        d_m_g = d_mid_all[e0:e1].view(C, 1, I // g, g)
        Wd_r = rot_mid(Wd_all[e0:e1].float(), rot).view(C, D, I // g, g)
        T1_d = unpack_trits_2bit(ld_rung1["packed_p1"]["down"][e0:e1].to(dev), dtype=torch.float32).view(
            C, D, I // g, g
        )
        s_d = ((d_m_g * Wd_r * T1_d).sum(dim=-1) / (d_m_g * T1_d * T1_d).sum(dim=-1).clamp_min(1e-8)).clamp_min(0.0)
        s1_refit_down[e0:e1] = s_d.to(torch.float16).cpu()
        del Wd_r, T1_d, s_d

        wg2 = dequant_2p_sum(
            ld_rung1["packed_p1"]["gate"][e0:e1].to(dev), ld_rung1["scales_p1"]["gate"][e0:e1].to(dev),
            ld_rung1["packed_p2"]["gate"][e0:e1].to(dev), ld_rung1["scales_p2"]["gate"][e0:e1].to(dev),
            torch.bfloat16,
        )
        wu2 = dequant_2p_sum(
            ld_rung1["packed_p1"]["up"][e0:e1].to(dev), ld_rung1["scales_p1"]["up"][e0:e1].to(dev),
            ld_rung1["packed_p2"]["up"][e0:e1].to(dev), ld_rung1["scales_p2"]["up"][e0:e1].to(dev),
            torch.bfloat16,
        )
        wd2 = dequant_2p_sum(
            ld_rung1["packed_p1"]["down"][e0:e1].to(dev), ld_rung1["scales_p1"]["down"][e0:e1].to(dev),
            ld_rung1["packed_p2"]["down"][e0:e1].to(dev), ld_rung1["scales_p2"]["down"][e0:e1].to(dev),
            torch.bfloat16,
        )

        wg1 = dequant_plane(ld_rung1["packed_p1"]["gate"][e0:e1].to(dev), s1_refit_gate[e0:e1].to(dev), torch.bfloat16)
        wu1 = dequant_plane(ld_rung1["packed_p1"]["up"][e0:e1].to(dev), s1_refit_up[e0:e1].to(dev), torch.bfloat16)
        wd1 = dequant_plane(ld_rung1["packed_p1"]["down"][e0:e1].to(dev), s1_refit_down[e0:e1].to(dev), torch.bfloat16)

        for ic, e in enumerate(range(e0, e1)):
            s0, s1 = offsets[e], offsets[e + 1]
            if s1 == s0:
                continue
            t_e = sorted_tok[s0:s1]
            w_e = sorted_w[s0:s1]
            w2 = (w_e * w_e).double()
            xr_bf = X_rot_bf.index_select(0, t_e)
            xe = X_bf.index_select(0, t_e)

            y_2p = F.linear(rot_mid(F.silu(F.linear(xr_bf, wg2[ic])) * F.linear(xr_bf, wu2[ic]), rot), wd2[ic]).float()
            y_1p = F.linear(rot_mid(F.silu(F.linear(xr_bf, wg1[ic])) * F.linear(xr_bf, wu1[ic]), rot), wd1[ic]).float()
            y_fp = F.linear(F.silu(F.linear(xe, Wg_all[e])) * F.linear(xe, Wu_all[e]), Wd_all[e]).float()

            num_1p[e] = (y_fp * y_1p).sum(dtype=torch.float64)
            den_1p[e] = (y_1p * y_1p).sum(dtype=torch.float64)

            A_e[e] = (w2 * y_2p.pow(2).sum(dim=-1).double()).sum()
            B_e[e] = (w2 * (y_2p * y_1p).sum(dim=-1).double()).sum()
            C_e[e] = (w2 * y_1p.pow(2).sum(dim=-1).double()).sum()

        del wg2, wu2, wd2, wg1, wu1, wd1

    g1p_layer = float((num_1p.sum() / den_1p.sum().clamp_min(1e-8)).item()) if float(den_1p.sum().item()) > 1e-8 else 1.0
    cnt_t = torch.tensor(counts, device=dev, dtype=torch.float64)
    g1p_raw = torch.where(den_1p > 1e-6, num_1p / den_1p.clamp_min(1e-8), torch.full_like(num_1p, g1p_layer))
    w_eb = cnt_t / (cnt_t + bussgang_prior)
    g1p_e_dev = (w_eb * g1p_raw + (1.0 - w_eb) * g1p_layer).clamp(bussgang_clamp_1p[0], bussgang_clamp_1p[1])
    g1p_e = g1p_e_dev.float().cpu()
    s1_refit_down = (s1_refit_down.float() * g1p_e.view(E, 1, 1)).to(torch.float16)

    drop_sum = (A_e - 2.0 * g1p_e_dev * B_e + (g1p_e_dev * g1p_e_dev) * C_e).clamp_min(0.0)
    order = torch.argsort(drop_sum, descending=False).cpu().tolist()

    del X_rot, X_rot_bf, d_in_all, d_mid_all, d_mid_experts
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "layer_idx": layer_idx,
        "scales_p1_refit": {"gate": s1_refit_gate, "up": s1_refit_up, "down": s1_refit_down},
        "g1p_e": g1p_e,
        "g1p_layer": round(g1p_layer, 5),
        "drop_sum": drop_sum.float().cpu(),
        "order_asc": order,
        "counts": counts,
        "stats": {
            "seconds": round(time.time() - t0, 2),
            "g1p_layer": round(g1p_layer, 5),
            "drop_sum_total": round(float(drop_sum.sum().item()), 4),
        },
    }


def apply_one_plane_share(
    ld_rung1: dict[str, Any],
    r1b: dict[str, Any] | None,
    one_plane_share: float,
) -> dict[str, Any]:
    """Combine Stage 1 (2-plane) and Stage 2 (1-plane refit + drop_sum) into final layer plane arrays.

    Returns dict with numpy arrays ready for `write_plane_file`:
      - packed_p1, scales_p1, packed_p2, scales_p2 (dicts over "gate", "up", "down")
      - planes: uint8 [E] with values in {1, 2}
      - selected_1p: sorted list of 1-plane expert indices
    """
    if not (0.0 <= one_plane_share <= 1.0):
        raise ValueError(f"one_plane_share must be in [0, 1], got {one_plane_share}")

    E = int(ld_rung1["packed_p1"]["gate"].shape[0])
    n_1p = int(round(one_plane_share * E))
    if n_1p > 0 and r1b is None:
        raise ValueError("one_plane_share > 0 requires rung-1b sensitivity/refit results")

    selected_1p = sorted(r1b["order_asc"][:n_1p]) if (n_1p > 0 and r1b is not None) else []
    planes = np.full((E,), 2, dtype=np.uint8)
    if selected_1p:
        planes[selected_1p] = 1

    out_p1: dict[str, np.ndarray] = {}
    out_s1: dict[str, np.ndarray] = {}
    out_p2: dict[str, np.ndarray] = {}
    out_s2: dict[str, np.ndarray] = {}

    for proj in ("gate", "up", "down"):
        p1 = ld_rung1["packed_p1"][proj].cpu().numpy().astype(np.uint8, copy=True)
        s1 = ld_rung1["scales_p1"][proj].cpu().numpy().astype("<f2", copy=True)
        p2 = ld_rung1["packed_p2"][proj].cpu().numpy().astype(np.uint8, copy=True)
        s2 = ld_rung1["scales_p2"][proj].cpu().numpy().astype("<f2", copy=True)
        if selected_1p and r1b is not None:
            s1_refit = r1b["scales_p1_refit"][proj].cpu().numpy().astype("<f2", copy=False)
            s1[selected_1p] = s1_refit[selected_1p]
            # Zero out plane 2 for 1-plane experts (code 1 = trit 0 -> byte 0x55; scale 0.0)
            p2[selected_1p] = 0x55
            s2[selected_1p] = np.float16(0.0)
        out_p1[proj] = p1
        out_s1[proj] = s1
        out_p2[proj] = p2
        out_s2[proj] = s2

    return {
        "packed_p1": out_p1,
        "scales_p1": out_s1,
        "packed_p2": out_p2,
        "scales_p2": out_s2,
        "planes": planes,
        "selected_1p": selected_1p,
    }
