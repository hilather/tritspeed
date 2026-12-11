"""Section B: Two-plane / N-plane ternary matmul (CPU AVX2/NEON/SVE + CUDA Triton + PyTorch).

Conforms to TRITSPEED-KERNEL-SPECS.md and kernels/tritspeed_kernels/common.py:
- Runtime n_planes in {1, 2, 3} (or general >= 1)
- Runtime group_size (e.g. 128, 64, any multiple of 4 dividing K)
- Packing: TWO_BIT (4 trits/byte, code = trit + 1) and PTQ1_0 (28 bytes / 128 trits)
- Rotation: NONE, SIGNED_R128 (diag(signs) @ H128 / sqrt(128)), PLAIN_H128 (H128 / sqrt(128))
- x_already_rotated=True allows rotating activations ONCE per layer
- Default approx_mode=0: exact fp32 accumulation (max |delta| <= 1e-4 * max(1, max |y|))
- Opt-in approx_mode=1: dynamic per-group symmetric int8 activation quantization
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .common import (
    BLOCK_PTQ1_0_BYTES,
    QK_PTQ1_0,
    Packing,
    Rotation,
    kernels_root,
    parse_rotation,
    rotate_h128,
)

# ---------------------------------------------------------------------------
# Optional Triton CUDA kernels (loaded when triton is installed)
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Native C++ CPU shared library loader (kernels/build/libts_matmul_cpu.so)
# ---------------------------------------------------------------------------
_CPU_LIB: ctypes.CDLL | None = None
_CPU_LIB_TRIED: bool = False


def _load_cpu_lib() -> ctypes.CDLL | None:
    global _CPU_LIB, _CPU_LIB_TRIED
    if _CPU_LIB_TRIED:
        return _CPU_LIB
    _CPU_LIB_TRIED = True
    lib_path = kernels_root() / "build" / "libts_matmul_cpu.so"
    if not lib_path.exists():
        return None
    lib = ctypes.CDLL(str(lib_path))

    lib.ts_matmul_cpu_isa_flags.argtypes = []
    lib.ts_matmul_cpu_isa_flags.restype = ctypes.c_uint32

    lib.ts_rotate_h128_f32.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # x_rot
        ctypes.c_int,     # batch
        ctypes.c_int,     # K
        ctypes.c_int,     # rotation_mode
    ]
    lib.ts_rotate_h128_f32.restype = None

    lib.ts_matmul_2bit_nplane_f32.argtypes = [
        ctypes.c_void_p,                    # x
        ctypes.c_int,                       # n_planes
        ctypes.POINTER(ctypes.c_void_p),    # packed
        ctypes.POINTER(ctypes.c_void_p),    # scales_f16
        ctypes.c_void_p,                    # y
        ctypes.c_int,                       # B
        ctypes.c_int,                       # M
        ctypes.c_int,                       # K
        ctypes.c_int,                       # group_size
        ctypes.c_int,                       # rotation_mode
        ctypes.c_int,                       # x_already_rotated
        ctypes.c_int,                       # approx_mode
    ]
    lib.ts_matmul_2bit_nplane_f32.restype = None

    lib.ts_matmul_ptq1_0_nplane_f32.argtypes = [
        ctypes.c_void_p,                    # x
        ctypes.c_int,                       # n_planes
        ctypes.POINTER(ctypes.c_void_p),    # blocks
        ctypes.c_void_p,                    # y
        ctypes.c_int,                       # B
        ctypes.c_int,                       # M
        ctypes.c_int,                       # K
        ctypes.c_int,                       # rotation_mode
        ctypes.c_int,                       # x_already_rotated
        ctypes.c_int,                       # approx_mode
    ]
    lib.ts_matmul_ptq1_0_nplane_f32.restype = None

    _CPU_LIB = lib
    return _CPU_LIB


def cpu_isa_info() -> dict[str, bool]:
    """Return compiled SIMD ISA flags of libts_matmul_cpu.so."""
    lib = _load_cpu_lib()
    if lib is None:
        return {"loaded": False}
    f = int(lib.ts_matmul_cpu_isa_flags())
    return {
        "loaded": True,
        "avx2": bool(f & (1 << 0)),
        "fma": bool(f & (1 << 1)),
        "f16c": bool(f & (1 << 2)),
        "neon": bool(f & (1 << 3)),
        "dotprod": bool(f & (1 << 4)),
        "i8mm": bool(f & (1 << 5)),
        "sve": bool(f & (1 << 6)),
        "openmp": bool(f & (1 << 7)),
    }


# ---------------------------------------------------------------------------
# Activation rotation (rotate once per layer)
# ---------------------------------------------------------------------------
def rotate_activation(
    x: torch.Tensor,
    rotation: Rotation | str | int = Rotation.SIGNED_R128,
    use_fwht: bool = False,
    signs: np.ndarray | torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate activations once per layer: x_rot = x @ R blockwise in 128-element chunks.

    Args:
        x: [..., K] tensor (K divisible by 128 when rotation != NONE).
        rotation: Rotation.NONE, Rotation.SIGNED_R128, or Rotation.PLAIN_H128.
        use_fwht: If True, use Walsh-Hadamard butterfly (native C++ AVX2/NEON on CPU when available).
        signs: Optional custom 128-element sign vector for SIGNED_R128.
    """
    rot = parse_rotation(rotation)
    if rot == Rotation.NONE:
        return x

    if use_fwht and signs is None and x.device.type == "cpu":
        lib = _load_cpu_lib()
        if lib is not None:
            orig_shape = x.shape
            orig_dtype = x.dtype
            K = orig_shape[-1]
            assert K % 128 == 0, f"Last dim {K} must be divisible by 128 for H128 rotation"
            x_f32 = x.detach().to(torch.float32).contiguous()
            B = x_f32.numel() // K
            out = torch.empty_like(x_f32)
            lib.ts_rotate_h128_f32(
                x_f32.data_ptr(),
                out.data_ptr(),
                int(B),
                int(K),
                int(rot),
            )
            return out.reshape(orig_shape).to(orig_dtype)

    return rotate_h128(x, rotation=rot, inverse=False, signs=signs, use_fwht=use_fwht)


# ---------------------------------------------------------------------------
# Fused Triton CUDA kernels (directly on packed 2-bit and PTQ1_0 planes)
# Never materializes dense weight matrices in HBM!
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _triton_2bit_gemv_kernel(
        X_ptr,           # [B, K] fp32 (already rotated)
        P0_ptr, S0_ptr,  # [M, K//4] u8, [M, K//G] fp16
        P1_ptr, S1_ptr,
        P2_ptr, S2_ptr,
        Y_ptr,           # [B, M] fp32
        B, M, K,
        stride_xb, stride_xk,
        stride_pm, stride_pk,
        stride_sm, stride_sg,
        stride_yb, stride_ym,
        N_PLANES: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        APPROX_MODE: tl.constexpr,
    ):
        """Fused decode / small-batch (B=1..8) kernel: loops over K groups directly on packed planes."""
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        n_groups = K // GROUP_SIZE
        offs_k = tl.arange(0, GROUP_SIZE)
        offs_byte = offs_k >> 2
        offs_shift = (offs_k & 3) * 2

        x_base = X_ptr + pid_b * stride_xb
        for g in range(0, n_groups):
            k_base = g * GROUP_SIZE
            xv = tl.load(x_base + (k_base + offs_k) * stride_xk).to(tl.float32)

            if APPROX_MODE == 1:
                amax = tl.max(tl.abs(xv), axis=0)
                dx = amax / 127.0
                inv_d = tl.where(amax > 0.0, 127.0 / amax, 0.0)
                qx = tl.extra.cuda.libdevice.rint(xv * inv_d)
                qx = tl.maximum(tl.minimum(qx, 127.0), -127.0)
                xv_use = qx
                x_scale = dx
            else:
                xv_use = xv
                x_scale = 1.0

            byte_idx = offs_m[:, None] * stride_pm + ((k_base >> 2) + offs_byte[None, :]) * stride_pk
            sc_idx = offs_m * stride_sm + g * stride_sg

            # Plane 0
            b0 = tl.load(P0_ptr + byte_idx, mask=mask_m[:, None], other=1).to(tl.int32)
            t0 = ((b0 >> offs_shift[None, :]) & 3) - 1
            s0 = tl.load(S0_ptr + sc_idx, mask=mask_m, other=0.0).to(tl.float32)
            dot0 = tl.sum(t0.to(tl.float32) * xv_use[None, :], axis=1)
            acc += (s0 * x_scale) * dot0

            # Plane 1
            if N_PLANES >= 2:
                b1 = tl.load(P1_ptr + byte_idx, mask=mask_m[:, None], other=1).to(tl.int32)
                t1 = ((b1 >> offs_shift[None, :]) & 3) - 1
                s1 = tl.load(S1_ptr + sc_idx, mask=mask_m, other=0.0).to(tl.float32)
                dot1 = tl.sum(t1.to(tl.float32) * xv_use[None, :], axis=1)
                acc += (s1 * x_scale) * dot1

            # Plane 2
            if N_PLANES >= 3:
                b2 = tl.load(P2_ptr + byte_idx, mask=mask_m[:, None], other=1).to(tl.int32)
                t2 = ((b2 >> offs_shift[None, :]) & 3) - 1
                s2 = tl.load(S2_ptr + sc_idx, mask=mask_m, other=0.0).to(tl.float32)
                dot2 = tl.sum(t2.to(tl.float32) * xv_use[None, :], axis=1)
                acc += (s2 * x_scale) * dot2

        tl.store(Y_ptr + pid_b * stride_yb + offs_m * stride_ym, acc, mask=mask_m)

    @triton.jit
    def _triton_2bit_gemm_kernel(
        X_ptr,
        P0_ptr, S0_ptr,
        P1_ptr, S1_ptr,
        P2_ptr, S2_ptr,
        Y_ptr,
        B, M, K,
        stride_xb, stride_xk,
        stride_pm, stride_pk,
        stride_sm, stride_sg,
        stride_yb, stride_ym,
        N_PLANES: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """High-throughput tiled prefill GEMM: unpacks [BLOCK_K, BLOCK_M] in registers, fp32 IEEE tl.dot."""
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)

        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_b = offs_b < B
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K)
        offs_byte = offs_k >> 2
        offs_shift = (offs_k & 3) * 2

        for k0 in range(0, K, BLOCK_K):
            k_cur = k0 + offs_k
            mask_k = k_cur < K
            x_tile = tl.load(
                X_ptr + offs_b[:, None] * stride_xb + k_cur[None, :] * stride_xk,
                mask=mask_b[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)

            byte_idx = offs_m[None, :] * stride_pm + ((k0 >> 2) + offs_byte[:, None]) * stride_pk
            g_idx = k_cur // GROUP_SIZE
            sc_idx = offs_m[None, :] * stride_sm + g_idx[:, None] * stride_sg
            w_mask = mask_k[:, None] & mask_m[None, :]

            b0 = tl.load(P0_ptr + byte_idx, mask=w_mask, other=1).to(tl.int32)
            t0 = (((b0 >> offs_shift[:, None]) & 3) - 1).to(tl.float32)
            s0 = tl.load(S0_ptr + sc_idx, mask=w_mask, other=0.0).to(tl.float32)
            w_tile = t0 * s0

            if N_PLANES >= 2:
                b1 = tl.load(P1_ptr + byte_idx, mask=w_mask, other=1).to(tl.int32)
                t1 = (((b1 >> offs_shift[:, None]) & 3) - 1).to(tl.float32)
                s1 = tl.load(S1_ptr + sc_idx, mask=w_mask, other=0.0).to(tl.float32)
                w_tile += t1 * s1

            if N_PLANES >= 3:
                b2 = tl.load(P2_ptr + byte_idx, mask=w_mask, other=1).to(tl.int32)
                t2 = (((b2 >> offs_shift[:, None]) & 3) - 1).to(tl.float32)
                s2 = tl.load(S2_ptr + sc_idx, mask=w_mask, other=0.0).to(tl.float32)
                w_tile += t2 * s2

            acc += tl.dot(x_tile, w_tile, input_precision="ieee")

        tl.store(
            Y_ptr + offs_b[:, None] * stride_yb + offs_m[None, :] * stride_ym,
            acc,
            mask=mask_b[:, None] & mask_m[None, :],
        )

    @triton.jit
    def _triton_ptq1_0_decode_and_dot_plane(
        B_ptr, row_off, x_vec, mask_m, offs_m, stride_bm
    ):
        """Decode one 28-byte PTQ1_0 block per row in BLOCK_M and dot with x_vec[128]."""
        # Bytes 0..15: 16 lanes x 5 digits -> trits[i*16 + l]
        offs_l16 = tl.arange(0, 16)
        base_m = offs_m[:, None] * stride_bm + row_off
        v16 = tl.load(B_ptr + base_m + offs_l16[None, :], mask=mask_m[:, None], other=0).to(tl.int32)

        # Read scale (bytes 26..27 as little-endian fp16 via uint8 -> uint16 -> bitcast)
        lo_s = tl.load(B_ptr + offs_m * stride_bm + row_off + 26, mask=mask_m, other=0).to(tl.uint16)
        hi_s = tl.load(B_ptr + offs_m * stride_bm + row_off + 27, mask=mask_m, other=0).to(tl.uint16)
        s_u16 = lo_s | (hi_s << 8)
        scale = s_u16.to(tl.float16, bitcast=True).to(tl.float32)

        dot = tl.zeros(offs_m.shape, dtype=tl.float32)
        for i in tl.static_range(0, 5):
            v3 = v16 * 3
            t = ((v3 >> 8) - 1).to(tl.float32)
            v16 = v3 & 255
            xi = tl.load(x_vec + i * 16 + offs_l16).to(tl.float32)
            dot += tl.sum(t * xi[None, :], axis=1)

        # Bytes 16..23: 8 lanes x 5 digits -> trits[80 + i*8 + l]
        offs_l8 = tl.arange(0, 8)
        v8 = tl.load(B_ptr + base_m + 16 + offs_l8[None, :], mask=mask_m[:, None], other=0).to(tl.int32)
        for i in tl.static_range(0, 5):
            v3 = v8 * 3
            t = ((v3 >> 8) - 1).to(tl.float32)
            v8 = v3 & 255
            xi = tl.load(x_vec + 80 + i * 8 + offs_l8).to(tl.float32)
            dot += tl.sum(t * xi[None, :], axis=1)

        # Bytes 24..25: 2 lanes x 4 digits -> trits[120 + i*2 + l]
        offs_l2 = tl.arange(0, 2)
        v2 = tl.load(B_ptr + base_m + 24 + offs_l2[None, :], mask=mask_m[:, None], other=0).to(tl.int32)
        for i in tl.static_range(0, 4):
            v3 = v2 * 3
            t = ((v3 >> 8) - 1).to(tl.float32)
            v2 = v3 & 255
            xi = tl.load(x_vec + 120 + i * 2 + offs_l2).to(tl.float32)
            dot += tl.sum(t * xi[None, :], axis=1)

        return scale * dot

    @triton.jit
    def _triton_ptq1_0_gemv_kernel(
        X_ptr,
        B0_ptr, B1_ptr, B2_ptr,
        Y_ptr,
        B, M, K,
        stride_xb, stride_xk,
        stride_bm,
        stride_yb, stride_ym,
        N_PLANES: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        n_blocks = K // 128
        x_base = X_ptr + pid_b * stride_xb

        for g in range(0, n_blocks):
            row_off = g * 28
            x_g = x_base + (g * 128) * stride_xk
            acc += _triton_ptq1_0_decode_and_dot_plane(B0_ptr, row_off, x_g, mask_m, offs_m, stride_bm)
            if N_PLANES >= 2:
                acc += _triton_ptq1_0_decode_and_dot_plane(B1_ptr, row_off, x_g, mask_m, offs_m, stride_bm)
            if N_PLANES >= 3:
                acc += _triton_ptq1_0_decode_and_dot_plane(B2_ptr, row_off, x_g, mask_m, offs_m, stride_bm)

        tl.store(Y_ptr + pid_b * stride_yb + offs_m * stride_ym, acc, mask=mask_m)


# ---------------------------------------------------------------------------
# Pure PyTorch reference / fallback helpers (works on CPU, CUDA, MPS)
# ---------------------------------------------------------------------------
def _normalize_planes(
    packed_planes: torch.Tensor | Sequence[torch.Tensor],
    scales_planes: torch.Tensor | Sequence[torch.Tensor] | None,
    packing: Packing,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    if isinstance(packed_planes, torch.Tensor):
        p_list = [packed_planes]
    else:
        p_list = list(packed_planes)
    if len(p_list) == 0:
        raise ValueError("packed_planes must contain at least 1 plane")

    if packing == Packing.TWO_BIT:
        if scales_planes is None:
            raise ValueError("scales_planes is required for Packing.TWO_BIT")
        if isinstance(scales_planes, torch.Tensor):
            s_list = [scales_planes]
        else:
            s_list = list(scales_planes)
        if len(s_list) != len(p_list):
            raise ValueError(
                f"Mismatched plane counts: {len(p_list)} packed vs {len(s_list)} scales"
            )
        return p_list, s_list
    else:
        return p_list, None


def _unpack_2bit_torch(packed: torch.Tensor) -> torch.Tensor:
    """Unpack [M, K//4] uint8 -> [M, K] float32 trits in {-1, 0, +1}."""
    b = packed.to(torch.int32)
    t0 = (b & 3) - 1
    t1 = ((b >> 2) & 3) - 1
    t2 = ((b >> 4) & 3) - 1
    t3 = ((b >> 6) & 3) - 1
    return torch.stack((t0, t1, t2, t3), dim=-1).reshape(packed.shape[0], -1).to(torch.float32)


def _decode_ptq1_0_torch(blocks: torch.Tensor, M: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode [M, (K//128)*28] uint8 PTQ1_0 blocks -> (trits [M, K] f32, scales [M, K//128] f32)."""
    n_blk = K // QK_PTQ1_0
    blk = blocks.reshape(M, n_blk, BLOCK_PTQ1_0_BYTES)
    device = blocks.device

    # Extract little-endian fp16 scales from bytes 26..27
    s_bytes = blk[:, :, 26:28].contiguous()
    scales = s_bytes.view(torch.float16).reshape(M, n_blk).to(torch.float32)

    trits = torch.empty((M, n_blk, 128), dtype=torch.float32, device=device)

    # Bytes 0..15: 16 lanes x 5 digits -> trits[i*16 + l]
    v16 = blk[:, :, 0:16].to(torch.int32)
    for i in range(5):
        v3 = v16 * 3
        trits[:, :, i * 16 : (i + 1) * 16] = ((v3 >> 8) - 1).to(torch.float32)
        v16 = v3 & 255

    # Bytes 16..23: 8 lanes x 5 digits -> trits[80 + i*8 + l]
    v8 = blk[:, :, 16:24].to(torch.int32)
    for i in range(5):
        v3 = v8 * 3
        trits[:, :, 80 + i * 8 : 80 + (i + 1) * 8] = ((v3 >> 8) - 1).to(torch.float32)
        v8 = v3 & 255

    # Bytes 24..25: 2 lanes x 4 digits -> trits[120 + i*2 + l]
    v2 = blk[:, :, 24:26].to(torch.int32)
    for i in range(4):
        v3 = v2 * 3
        trits[:, :, 120 + i * 2 : 120 + (i + 1) * 2] = ((v3 >> 8) - 1).to(torch.float32)
        v2 = v3 & 255

    return trits.reshape(M, K), scales


def _quantize_x_per_group_i8_torch(x_rot: torch.Tensor, group_size: int) -> torch.Tensor:
    """Opt-in approx_mode=1: dynamic per-group symmetric int8 activation quantization (dequantized f32)."""
    B, K = x_rot.shape
    xg = x_rot.reshape(B, K // group_size, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    d = amax / 127.0
    inv_d = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    q = torch.clamp(torch.round(xg * inv_d), -127.0, 127.0)
    return (q * d).reshape(B, K)


def _ternary_matmul_torch(
    x_rot: torch.Tensor,
    p_list: list[torch.Tensor],
    s_list: list[torch.Tensor] | None,
    group_size: int,
    packing: Packing,
    approx_mode: int,
) -> torch.Tensor:
    B, K = x_rot.shape
    M = p_list[0].shape[0]
    x_use = _quantize_x_per_group_i8_torch(x_rot, group_size) if approx_mode == 1 else x_rot

    w_rot = torch.zeros((M, K), dtype=torch.float32, device=x_rot.device)
    if packing == Packing.TWO_BIT:
        assert s_list is not None
        for p, s in zip(p_list, s_list):
            t = _unpack_2bit_torch(p)
            sf = s.to(torch.float32).repeat_interleave(group_size, dim=-1)
            w_rot.add_(t * sf)
    else:
        for blk in p_list:
            t, sf = _decode_ptq1_0_torch(blk, M, K)
            w_rot.add_(t * sf.repeat_interleave(QK_PTQ1_0, dim=-1))

    return torch.matmul(x_use, w_rot.t())


def _ternary_matmul_cpu_native(
    x_f32: torch.Tensor,
    p_list: list[torch.Tensor],
    s_list: list[torch.Tensor] | None,
    group_size: int,
    packing: Packing,
    rotation: Rotation,
    x_already_rotated: bool,
    approx_mode: int,
) -> torch.Tensor:
    lib = _load_cpu_lib()
    if lib is None:
        raise RuntimeError("libts_matmul_cpu.so not found; compile kernels/csrc/matmul_cpu.cpp first")

    B, K = x_f32.shape
    M = p_list[0].shape[0]
    n_planes = len(p_list)

    x_c = x_f32.detach().to(torch.float32).contiguous()
    p_c = [p.detach().to(torch.uint8).contiguous() for p in p_list]
    y = torch.empty((B, M), dtype=torch.float32, device="cpu")

    p_arr = (ctypes.c_void_p * n_planes)(*[p.data_ptr() for p in p_c])

    if packing == Packing.TWO_BIT:
        assert s_list is not None
        s_c = [s.detach().to(torch.float16).contiguous() for s in s_list]
        s_arr = (ctypes.c_void_p * n_planes)(*[s.data_ptr() for s in s_c])
        lib.ts_matmul_2bit_nplane_f32(
            x_c.data_ptr(),
            int(n_planes),
            p_arr,
            s_arr,
            y.data_ptr(),
            int(B),
            int(M),
            int(K),
            int(group_size),
            int(rotation),
            1 if x_already_rotated else 0,
            int(approx_mode),
        )
    else:
        lib.ts_matmul_ptq1_0_nplane_f32(
            x_c.data_ptr(),
            int(n_planes),
            p_arr,
            y.data_ptr(),
            int(B),
            int(M),
            int(K),
            int(rotation),
            1 if x_already_rotated else 0,
            int(approx_mode),
        )
    return y


def _ternary_matmul_triton(
    x_rot: torch.Tensor,
    p_list: list[torch.Tensor],
    s_list: list[torch.Tensor] | None,
    group_size: int,
    packing: Packing,
    approx_mode: int,
) -> torch.Tensor:
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    B, K = x_rot.shape
    M = p_list[0].shape[0]
    n_planes = len(p_list)
    if n_planes > 3:
        return _ternary_matmul_torch(x_rot, p_list, s_list, group_size, packing, approx_mode)

    x_c = x_rot.contiguous()
    p_c = [p.contiguous() for p in p_list]
    y = torch.empty((B, M), dtype=torch.float32, device=x_rot.device)

    p0 = p_c[0]
    p1 = p_c[1] if n_planes >= 2 else p_c[0]
    p2 = p_c[2] if n_planes >= 3 else p_c[0]

    if packing == Packing.TWO_BIT:
        assert s_list is not None
        s_c = [s.contiguous() for s in s_list]
        s0 = s_c[0]
        s1 = s_c[1] if n_planes >= 2 else s_c[0]
        s2 = s_c[2] if n_planes >= 3 else s_c[0]

        is_pow2_g = (group_size & (group_size - 1)) == 0
        if B <= 8 and is_pow2_g and group_size <= 256:
            BLOCK_M = 32
            grid = (triton.cdiv(M, BLOCK_M), B)
            _triton_2bit_gemv_kernel[grid](
                x_c,
                p0, s0, p1, s1, p2, s2,
                y,
                B, M, K,
                x_c.stride(0), x_c.stride(1),
                p0.stride(0), p0.stride(1),
                s0.stride(0), s0.stride(1),
                y.stride(0), y.stride(1),
                N_PLANES=n_planes,
                GROUP_SIZE=group_size,
                BLOCK_M=BLOCK_M,
                APPROX_MODE=approx_mode,
            )
            return y
        elif approx_mode == 0 and is_pow2_g:
            BLOCK_B = 32
            BLOCK_M = 64
            BLOCK_K = min(64, group_size)
            grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(M, BLOCK_M))
            _triton_2bit_gemm_kernel[grid](
                x_c,
                p0, s0, p1, s1, p2, s2,
                y,
                B, M, K,
                x_c.stride(0), x_c.stride(1),
                p0.stride(0), p0.stride(1),
                s0.stride(0), s0.stride(1),
                y.stride(0), y.stride(1),
                N_PLANES=n_planes,
                GROUP_SIZE=group_size,
                BLOCK_B=BLOCK_B,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
            )
            return y
        else:
            return _ternary_matmul_torch(x_c, p_c, s_c, group_size, packing, approx_mode)
    else:
        if approx_mode == 1:
            x_c = _quantize_x_per_group_i8_torch(x_c, QK_PTQ1_0)
        p0_2d = p0.reshape(M, -1)
        p1_2d = p1.reshape(M, -1)
        p2_2d = p2.reshape(M, -1)
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M), B)
        _triton_ptq1_0_gemv_kernel[grid](
            x_c,
            p0_2d, p1_2d, p2_2d,
            y,
            B, M, K,
            x_c.stride(0), x_c.stride(1),
            p0_2d.stride(0),
            y.stride(0), y.stride(1),
            N_PLANES=n_planes,
            BLOCK_M=BLOCK_M,
        )
        return y


# ---------------------------------------------------------------------------
# Public API: ternary_matmul
# ---------------------------------------------------------------------------
def ternary_matmul(
    x: torch.Tensor,
    packed_planes: torch.Tensor | Sequence[torch.Tensor],
    scales_planes: torch.Tensor | Sequence[torch.Tensor] | None = None,
    *,
    group_size: int = 128,
    packing: Packing | int = Packing.TWO_BIT,
    rotation: Rotation | str | int = Rotation.SIGNED_R128,
    x_already_rotated: bool = False,
    approx_mode: int = 0,
    backend: str = "auto",
) -> torch.Tensor:
    """N-plane (1/2/3) ternary GEMV / GEMM directly on packed planes in rotated basis.

    Args:
        x: Input activations [..., K] (fp32, fp16, or bf16).
        packed_planes: Single tensor or list/tuple of 1, 2, or 3 packed weight tensors:
            - TWO_BIT: [M, K // 4] uint8
            - PTQ1_0:  [M, (K // 128) * 28] uint8 (or flat [M * (K // 128) * 28] if 1 plane? pass 2D [M, ...])
        scales_planes: Single tensor or list/tuple of [M, K // group_size] fp16 scales (for TWO_BIT);
            ignored/None for PTQ1_0 (scales embedded in blocks).
        group_size: Scale group size along K (runtime parameter: 128, 64, any multiple of 4 dividing K).
        packing: Packing.TWO_BIT or Packing.PTQ1_0.
        rotation: Rotation.NONE, Rotation.SIGNED_R128, or Rotation.PLAIN_H128.
        x_already_rotated: If True, x is already rotated by R128/H128 (rotate once per layer!).
        approx_mode: 0 (default, exact fp32 accumulation) or 1 (opt-in dynamic per-group int8 activations).
        backend: "auto", "cpu_native", "triton", or "torch".

    Returns:
        y: [..., M] float32 (or input dtype if non-fp32? Always fp32 by default matching spec).
    """
    pack = Packing(packing)
    rot = parse_rotation(rotation)
    if approx_mode not in (0, 1):
        raise ValueError(f"approx_mode must be 0 (exact) or 1 (opt-in int8), got {approx_mode}")

    p_list, s_list = _normalize_planes(packed_planes, scales_planes, pack)
    orig_shape = x.shape
    K = orig_shape[-1]
    M = p_list[0].shape[0]
    B = x.numel() // K

    if pack == Packing.TWO_BIT:
        if group_size <= 0 or group_size % 4 != 0 or K % group_size != 0:
            raise ValueError(f"Invalid group_size={group_size} for K={K} (must be multiple of 4 dividing K)")
        for idx, (p, s) in enumerate(zip(p_list, s_list)):  # type: ignore[arg-type]
            if p.shape != (M, K // 4):
                raise ValueError(f"Plane {idx} packed shape {tuple(p.shape)} != ({M}, {K // 4})")
            if s.shape != (M, K // group_size):
                raise ValueError(f"Plane {idx} scales shape {tuple(s.shape)} != ({M}, {K // group_size})")
    else:
        if K % QK_PTQ1_0 != 0:
            raise ValueError(f"PTQ1_0 requires K divisible by 128, got K={K}")
        expected_row_bytes = (K // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES
        p_list = [p.reshape(M, expected_row_bytes) for p in p_list]

    if rot != Rotation.NONE and K % 128 != 0:
        raise ValueError(f"Rotation {rot.name} requires K divisible by 128, got K={K}")

    x_2d = x.reshape(B, K).to(torch.float32)

    chosen = backend
    if chosen == "auto":
        if x.device.type == "cuda" and _HAS_TRITON:
            chosen = "triton"
        elif x.device.type == "cpu" and _load_cpu_lib() is not None:
            chosen = "cpu_native"
        else:
            chosen = "torch"

    if chosen == "cpu_native":
        y_2d = _ternary_matmul_cpu_native(
            x_2d, p_list, s_list, group_size, pack, rot, x_already_rotated, approx_mode
        )
    elif chosen == "triton":
        x_rot = x_2d if (x_already_rotated or rot == Rotation.NONE) else rotate_activation(x_2d, rot)
        y_2d = _ternary_matmul_triton(x_rot, p_list, s_list, group_size, pack, approx_mode)
    elif chosen == "torch":
        x_rot = x_2d if (x_already_rotated or rot == Rotation.NONE) else rotate_activation(x_2d, rot)
        y_2d = _ternary_matmul_torch(x_rot, p_list, s_list, group_size, pack, approx_mode)
    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    return y_2d.reshape(*orig_shape[:-1], M)


# ---------------------------------------------------------------------------
# PyTorch nn.Module wrapper: TernaryLinear
# ---------------------------------------------------------------------------
class TernaryLinear(nn.Module):
    """Linear layer backed by 1, 2, or 3 packed ternary planes (2-bit or PTQ1_0)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        n_planes: int = 2,
        group_size: int = 128,
        packing: Packing | int = Packing.TWO_BIT,
        rotation: Rotation | str | int = Rotation.SIGNED_R128,
        bias: bool = False,
        approx_mode: int = 0,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if n_planes not in (1, 2, 3):
            raise ValueError(f"n_planes must be 1, 2, or 3, got {n_planes}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_planes = int(n_planes)
        self.group_size = int(group_size)
        self.packing = Packing(packing)
        self.rotation = parse_rotation(rotation)
        self.approx_mode = int(approx_mode)
        self.backend = backend

        for p in range(self.n_planes):
            if self.packing == Packing.TWO_BIT:
                self.register_buffer(
                    f"packed_{p}",
                    torch.full((out_features, in_features // 4), 0x55, dtype=torch.uint8),
                )
                self.register_buffer(
                    f"scales_{p}",
                    torch.zeros((out_features, in_features // group_size), dtype=torch.float16),
                )
            else:
                row_bytes = (in_features // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES
                self.register_buffer(
                    f"packed_{p}",
                    torch.zeros((out_features, row_bytes), dtype=torch.uint8),
                )

        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_packed(
        cls,
        packed_planes: torch.Tensor | Sequence[torch.Tensor],
        scales_planes: torch.Tensor | Sequence[torch.Tensor] | None = None,
        *,
        group_size: int = 128,
        packing: Packing | int = Packing.TWO_BIT,
        rotation: Rotation | str | int = Rotation.SIGNED_R128,
        bias: torch.Tensor | None = None,
        approx_mode: int = 0,
        backend: str = "auto",
    ) -> "TernaryLinear":
        pack = Packing(packing)
        p_list, s_list = _normalize_planes(packed_planes, scales_planes, pack)
        M = p_list[0].shape[0]
        if pack == Packing.TWO_BIT:
            K = p_list[0].shape[1] * 4
        else:
            K = (p_list[0].shape[1] // BLOCK_PTQ1_0_BYTES) * QK_PTQ1_0

        mod = cls(
            in_features=K,
            out_features=M,
            n_planes=len(p_list),
            group_size=group_size,
            packing=pack,
            rotation=rotation,
            bias=(bias is not None),
            approx_mode=approx_mode,
            backend=backend,
        )
        for idx, p in enumerate(p_list):
            mod.register_buffer(f"packed_{idx}", p.contiguous())
        if pack == Packing.TWO_BIT and s_list is not None:
            for idx, s in enumerate(s_list):
                mod.register_buffer(f"scales_{idx}", s.contiguous())
        if bias is not None:
            mod.register_buffer("bias", bias.to(torch.float32).contiguous())
        return mod

    def forward(
        self,
        x: torch.Tensor,
        *,
        x_already_rotated: bool = False,
        approx_mode: int | None = None,
    ) -> torch.Tensor:
        p_list = [getattr(self, f"packed_{i}") for i in range(self.n_planes)]
        s_list = (
            [getattr(self, f"scales_{i}") for i in range(self.n_planes)]
            if self.packing == Packing.TWO_BIT
            else None
        )
        y = ternary_matmul(
            x,
            p_list,
            s_list,
            group_size=self.group_size,
            packing=self.packing,
            rotation=self.rotation,
            x_already_rotated=x_already_rotated,
            approx_mode=self.approx_mode if approx_mode is None else approx_mode,
            backend=self.backend,
        )
        if self.bias is not None:
            y = y + self.bias
        return y
