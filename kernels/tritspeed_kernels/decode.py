"""Section A: Packed-plane decode kernels (CPU AVX2/NEON/SVE via C++ + CUDA via Triton).

Public API matching TRITSPEED-KERNEL-SPECS.md Section A:
    - pack_2bit(trits) / unpack_2bit(packed)
    - pack_ptq1_0(trits, scales) / decode_ptq1_0(blocks, rows, cols)
    - decode_planes(packed, scales, packed2=None, scales2=None, packed3=None, scales3=None,
                    *, group_size=128, packing=Packing.TWO_BIT, rotation=Rotation.NONE,
                    unrotate=False, out_dtype=torch.float32)
    - decode_expert_block(block, *, out_dtype=torch.float32, unrotate=False, device=None)
    - pack_tp2_0_blocks / unpack_tp2_0_blocks / dequant_tp2_0_blocks (GGUF TS_GGML_TYPE_TS_TP2_0 = 202)
    - parse_expert_block_header / build_expert_block
"""
from __future__ import annotations

import ctypes
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .common import (
    BLOCK_PTQ1_0_BYTES,
    BLOCK_TP2_0_BYTES,
    MAX_PLANES,
    QK_PTQ1_0,
    QK_TP2_0,
    SSD_ALIGN,
    SSD_BLOCK_MAGIC,
    SSD_FORMAT_VER,
    Packing,
    Rotation,
    crc32c,
    kernels_root,
    parse_rotation,
    rotate_h128,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

# ---------------------------------------------------------------------------
# C shared library loader (libts_decode_cpu.so)
# ---------------------------------------------------------------------------
_DTYPE_TO_C: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}

# Exact layout of ts_expert_block_header_t in kernels/include/tritspeed_common.h (228 bytes)
_EXPERT_HDR_STRUCT = struct.Struct("<10I5BBH3fI9I9I9I9IQI9I")
assert _EXPERT_HDR_STRUCT.size == 256, f"Unexpected header struct size: {_EXPERT_HDR_STRUCT.size}"
_EXPERT_HDR_CRC_OFFSET = 36  # offsetof(ts_expert_block_header_t, checksum_crc32c)

_LIB_CPU: ctypes.CDLL | None = None
_LIB_CPU_TRIED = False


def _load_cpu_lib() -> ctypes.CDLL | None:
    global _LIB_CPU, _LIB_CPU_TRIED
    if _LIB_CPU_TRIED:
        return _LIB_CPU
    _LIB_CPU_TRIED = True
    so_path = kernels_root() / "build" / "libts_decode_cpu.so"
    if not so_path.is_file():
        return None
    lib = ctypes.CDLL(str(so_path))

    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_void_p = ctypes.c_void_p
    c_size_t = ctypes.c_size_t
    c_int = ctypes.c_int

    lib.ts_decode_cpu_isa.argtypes = []
    lib.ts_decode_cpu_isa.restype = ctypes.c_char_p

    lib.ts_pack_2bit_i8.argtypes = [c_i8_p, c_u8_p, c_size_t]
    lib.ts_pack_2bit_i8.restype = None

    lib.ts_unpack_2bit_i8.argtypes = [c_u8_p, c_i8_p, c_size_t]
    lib.ts_unpack_2bit_i8.restype = None

    lib.ts_encode_ptq1_0_i8.argtypes = [c_i8_p, c_u16_p, c_u8_p, c_size_t]
    lib.ts_encode_ptq1_0_i8.restype = None

    lib.ts_decode_ptq1_0_i8.argtypes = [c_u8_p, c_i8_p, c_u16_p, c_size_t]
    lib.ts_decode_ptq1_0_i8.restype = None

    lib.ts_dequant_2bit_nplane.argtypes = [
        c_int,
        ctypes.POINTER(c_u8_p),
        ctypes.POINTER(c_u16_p),
        c_void_p,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ]
    lib.ts_dequant_2bit_nplane.restype = c_int

    lib.ts_dequant_ptq1_0_nplane.argtypes = [
        c_int,
        ctypes.POINTER(c_u8_p),
        c_void_p,
        c_int,
        c_int,
        c_int,
        c_int,
    ]
    lib.ts_dequant_ptq1_0_nplane.restype = c_int

    lib.ts_decode_expert_block.argtypes = [
        c_void_p,
        c_size_t,
        c_void_p,
        c_void_p,
        c_void_p,
        c_int,
        c_int,
    ]
    lib.ts_decode_expert_block.restype = c_int

    lib.ts_pack_tp2_0_blocks.argtypes = [c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_void_p, c_size_t]
    lib.ts_pack_tp2_0_blocks.restype = c_int

    lib.ts_unpack_tp2_0_blocks.argtypes = [c_void_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_size_t]
    lib.ts_unpack_tp2_0_blocks.restype = c_int

    lib.ts_dequant_tp2_0_blocks.argtypes = [c_void_p, c_void_p, c_int, c_int, c_int, c_int]
    lib.ts_dequant_tp2_0_blocks.restype = c_int

    _LIB_CPU = lib
    return lib


def cpu_isa() -> str:
    """Return compiled CPU SIMD ISA ('avx2', 'sve', 'neon', 'scalar', or 'python')."""
    lib = _load_cpu_lib()
    if lib is None:
        return "python"
    return lib.ts_decode_cpu_isa().decode("ascii")


def _ptr_u8(t: torch.Tensor) -> ctypes.POINTER(ctypes.c_uint8):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint8))


def _ptr_i8(t: torch.Tensor) -> ctypes.POINTER(ctypes.c_int8):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int8))


def _ptr_u16(t: torch.Tensor) -> ctypes.POINTER(ctypes.c_uint16):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_uint16))


# ---------------------------------------------------------------------------
# Triton GPU kernels (CUDA — GB10 / SM 8.0+)
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _triton_unpack_2bit_kernel(
        packed_ptr,
        out_ptr,
        n_trits,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_trits
        byte_idx = offs >> 2
        shift = (offs & 3) << 1
        b = tl.load(packed_ptr + byte_idx, mask=mask, other=0).to(tl.int32)
        trit = ((b >> shift) & 3) - 1
        tl.store(out_ptr + offs, trit.to(tl.int8), mask=mask)

    @triton.jit
    def _triton_decode_ptq1_0_kernel(
        blocks_ptr,
        out_trits_ptr,
        out_scales_u16_ptr,
        n_blocks,
    ):
        blk_id = tl.program_id(0)
        if blk_id >= n_blocks:
            return
        idx = tl.arange(0, 128)
        is_s0 = idx < 80
        is_s1 = (idx >= 80) & (idx < 120)
        byte_in_blk = tl.where(
            is_s0,
            idx & 15,
            tl.where(is_s1, 16 + ((idx - 80) & 7), 24 + ((idx - 120) & 1)),
        )
        digit = tl.where(
            is_s0,
            idx >> 4,
            tl.where(is_s1, (idx - 80) >> 3, (idx - 120) >> 1),
        )
        p3 = tl.where(
            digit == 0,
            1,
            tl.where(digit == 1, 3, tl.where(digit == 2, 9, tl.where(digit == 3, 27, 81))),
        )
        base_ptr = blocks_ptr + blk_id * 28
        code = tl.load(base_ptr + byte_in_blk).to(tl.int32)
        trit = ((((code * p3) & 255) * 3) >> 8) - 1
        tl.store(out_trits_ptr + blk_id * 128 + idx, trit.to(tl.int8))

        b0 = tl.load(base_ptr + 26).to(tl.uint16)
        b1 = tl.load(base_ptr + 27).to(tl.uint16)
        scale_u16 = b0 | (b1 << 8)
        tl.store(out_scales_u16_ptr + blk_id, scale_u16)

    @triton.jit
    def _triton_dequant_2bit_nplane_kernel(
        p1_ptr,
        s1_ptr,
        p2_ptr,
        s2_ptr,
        p3_ptr,
        s3_ptr,
        out_ptr,
        M,
        K,
        group_size,
        N_PLANES: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        if pid_m >= M:
            return
        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = k_offs < K
        k_packed = K >> 2
        n_groups = K // group_size

        byte_offs = pid_m * k_packed + (k_offs >> 2)
        shift = (k_offs & 3) << 1
        g_offs = pid_m * n_groups + (k_offs // group_size)

        b1 = tl.load(p1_ptr + byte_offs, mask=mask, other=0).to(tl.int32)
        t1 = (((b1 >> shift) & 3) - 1).to(tl.float32)
        s1 = tl.load(s1_ptr + g_offs, mask=mask, other=0.0).to(tl.float32)
        acc = t1 * s1

        if N_PLANES >= 2:
            b2 = tl.load(p2_ptr + byte_offs, mask=mask, other=0).to(tl.int32)
            t2 = (((b2 >> shift) & 3) - 1).to(tl.float32)
            s2 = tl.load(s2_ptr + g_offs, mask=mask, other=0.0).to(tl.float32)
            acc = acc + t2 * s2

        if N_PLANES >= 3:
            b3 = tl.load(p3_ptr + byte_offs, mask=mask, other=0).to(tl.int32)
            t3 = (((b3 >> shift) & 3) - 1).to(tl.float32)
            s3 = tl.load(s3_ptr + g_offs, mask=mask, other=0.0).to(tl.float32)
            acc = acc + t3 * s3

        tl.store(out_ptr + pid_m * K + k_offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _triton_dequant_ptq1_0_nplane_kernel(
        b1_ptr,
        b2_ptr,
        b3_ptr,
        out_ptr,
        n_blocks,
        N_PLANES: tl.constexpr,
    ):
        blk_id = tl.program_id(0)
        if blk_id >= n_blocks:
            return
        idx = tl.arange(0, 128)
        is_s0 = idx < 80
        is_s1 = (idx >= 80) & (idx < 120)
        byte_in_blk = tl.where(
            is_s0,
            idx & 15,
            tl.where(is_s1, 16 + ((idx - 80) & 7), 24 + ((idx - 120) & 1)),
        )
        digit = tl.where(
            is_s0,
            idx >> 4,
            tl.where(is_s1, (idx - 80) >> 3, (idx - 120) >> 1),
        )
        p3 = tl.where(
            digit == 0,
            1,
            tl.where(digit == 1, 3, tl.where(digit == 2, 9, tl.where(digit == 3, 27, 81))),
        )

        # Plane 1
        base1 = b1_ptr + blk_id * 28
        c1 = tl.load(base1 + byte_in_blk).to(tl.int32)
        t1 = (((((c1 * p3) & 255) * 3) >> 8) - 1).to(tl.float32)
        s1_u16 = tl.load(base1 + 26).to(tl.uint16) | (tl.load(base1 + 27).to(tl.uint16) << 8)
        s1 = s1_u16.to(tl.float16, bitcast=True).to(tl.float32)
        acc = t1 * s1

        if N_PLANES >= 2:
            base2 = b2_ptr + blk_id * 28
            c2 = tl.load(base2 + byte_in_blk).to(tl.int32)
            t2 = (((((c2 * p3) & 255) * 3) >> 8) - 1).to(tl.float32)
            s2_u16 = tl.load(base2 + 26).to(tl.uint16) | (tl.load(base2 + 27).to(tl.uint16) << 8)
            s2 = s2_u16.to(tl.float16, bitcast=True).to(tl.float32)
            acc = acc + t2 * s2

        if N_PLANES >= 3:
            base3 = b3_ptr + blk_id * 28
            c3 = tl.load(base3 + byte_in_blk).to(tl.int32)
            t3 = (((((c3 * p3) & 255) * 3) >> 8) - 1).to(tl.float32)
            s3_u16 = tl.load(base3 + 26).to(tl.uint16) | (tl.load(base3 + 27).to(tl.uint16) << 8)
            s3 = s3_u16.to(tl.float16, bitcast=True).to(tl.float32)
            acc = acc + t3 * s3

        tl.store(out_ptr + blk_id * 128 + idx, acc.to(out_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# 2-bit pack / unpack
# ---------------------------------------------------------------------------
def pack_2bit(trits: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Pack int8/float trits in {-1, 0, +1} of shape [..., K] (K % 4 == 0) into [..., K // 4] uint8."""
    if isinstance(trits, np.ndarray):
        t = torch.from_numpy(trits)
    else:
        t = trits
    if t.shape[-1] % 4 != 0:
        raise ValueError(f"Last dim {t.shape[-1]} must be divisible by 4")

    t_i8 = t.to(torch.int8).contiguous()
    out_shape = (*t_i8.shape[:-1], t_i8.shape[-1] // 4)

    if t_i8.device.type == "cpu":
        lib = _load_cpu_lib()
        if lib is not None:
            out = torch.empty(out_shape, dtype=torch.uint8, device="cpu")
            lib.ts_pack_2bit_i8(_ptr_i8(t_i8), _ptr_u8(out), t_i8.numel())
            return out

    codes = (t_i8 + 1).to(torch.uint8).reshape(*t_i8.shape[:-1], -1, 4)
    packed = codes[..., 0] | (codes[..., 1] << 2) | (codes[..., 2] << 4) | (codes[..., 3] << 6)
    return packed.contiguous()


def unpack_2bit(packed: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Unpack uint8 2-bit packed trits [..., K // 4] into int8 [..., K] in {-1, 0, +1}."""
    if isinstance(packed, np.ndarray):
        p = torch.from_numpy(packed)
    else:
        p = packed
    if p.dtype != torch.uint8:
        raise TypeError(f"packed must be uint8, got {p.dtype}")
    p = p.contiguous()
    out_shape = (*p.shape[:-1], p.shape[-1] * 4)
    n_trits = p.numel() * 4

    if p.device.type == "cpu":
        lib = _load_cpu_lib()
        if lib is not None:
            out = torch.empty(out_shape, dtype=torch.int8, device="cpu")
            lib.ts_unpack_2bit_i8(_ptr_u8(p), _ptr_i8(out), n_trits)
            return out

    if p.device.type == "cuda" and _HAS_TRITON:
        out = torch.empty(out_shape, dtype=torch.int8, device=p.device)
        block_size = 1024
        grid = (triton.cdiv(n_trits, block_size),)
        _triton_unpack_2bit_kernel[grid](p, out, n_trits, BLOCK_SIZE=block_size)
        return out

    b = p.to(torch.int16)
    t0 = (b & 3) - 1
    t1 = ((b >> 2) & 3) - 1
    t2 = ((b >> 4) & 3) - 1
    t3 = ((b >> 6) & 3) - 1
    return torch.stack((t0, t1, t2, t3), dim=-1).reshape(out_shape).to(torch.int8).contiguous()


# ---------------------------------------------------------------------------
# 5-trit PTQ1_0 pack / decode (bit-exact to pilot-0.5b/pack_5trit.py)
# ---------------------------------------------------------------------------
def pack_ptq1_0(
    trits: torch.Tensor | np.ndarray,
    scales: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    """Encode trits [..., K] (K % 128 == 0) + fp16 scales [..., K // 128] into 28-byte PTQ1_0 blocks."""
    t = torch.from_numpy(trits) if isinstance(trits, np.ndarray) else trits
    s = torch.from_numpy(scales) if isinstance(scales, np.ndarray) else scales
    if t.shape[-1] % QK_PTQ1_0 != 0:
        raise ValueError(f"Last dim {t.shape[-1]} must be divisible by {QK_PTQ1_0}")
    n_blocks = t.numel() // QK_PTQ1_0
    if s.numel() != n_blocks:
        raise ValueError(f"Expected {n_blocks} scales, got {s.numel()}")

    dev = t.device
    t_cpu = t.detach().to(device="cpu", dtype=torch.int8).contiguous()
    s_cpu = s.detach().to(device="cpu", dtype=torch.float16).contiguous()

    lib = _load_cpu_lib()
    if lib is not None:
        out = torch.empty(n_blocks * BLOCK_PTQ1_0_BYTES, dtype=torch.uint8, device="cpu")
        lib.ts_encode_ptq1_0_i8(_ptr_i8(t_cpu), _ptr_u16(s_cpu), _ptr_u8(out), n_blocks)
        return out.to(device=dev)

    # Pure numpy fallback (bit-exact)
    t_np = (t_cpu.numpy().reshape(n_blocks, 128).astype(np.int32) + 1)
    s_u8 = np.frombuffer(s_cpu.numpy().tobytes(), dtype=np.uint8).reshape(n_blocks, 2)
    out_np = np.empty((n_blocks, BLOCK_PTQ1_0_BYTES), dtype=np.uint8)

    def _enc(d2d: np.ndarray, d: int) -> np.ndarray:
        v = np.zeros((n_blocks, d2d.shape[2]), dtype=np.int32)
        for i in range(d):
            v = v * 3 + d2d[:, i, :]
        mul = 256 * (3 ** (5 - d))
        return ((v * mul + 242) // 243).astype(np.uint8)

    out_np[:, 0:16] = _enc(t_np[:, 0:80].reshape(n_blocks, 5, 16), 5)
    out_np[:, 16:24] = _enc(t_np[:, 80:120].reshape(n_blocks, 5, 8), 5)
    out_np[:, 24:26] = _enc(t_np[:, 120:128].reshape(n_blocks, 4, 2), 4)
    out_np[:, 26:28] = s_u8
    return torch.from_numpy(out_np.reshape(-1)).to(device=dev)


def decode_ptq1_0(
    blocks: torch.Tensor | bytes | bytearray | memoryview | np.ndarray,
    rows: int,
    cols: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode 28-byte PTQ1_0 blocks into bit-exact (trits_i8 [rows, cols], scales_f16 [rows, cols // 128])."""
    if cols % QK_PTQ1_0 != 0:
        raise ValueError(f"cols={cols} must be divisible by {QK_PTQ1_0}")
    n_blocks = rows * (cols // QK_PTQ1_0)
    expected_bytes = n_blocks * BLOCK_PTQ1_0_BYTES

    if isinstance(blocks, (bytes, bytearray, memoryview)):
        blk = torch.frombuffer(bytearray(blocks), dtype=torch.uint8)
    elif isinstance(blocks, np.ndarray):
        blk = torch.from_numpy(np.ascontiguousarray(blocks, dtype=np.uint8)).reshape(-1)
    else:
        blk = blocks.contiguous().view(torch.uint8).reshape(-1)

    if blk.numel() != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes for ({rows}, {cols}), got {blk.numel()}")

    if blk.device.type == "cpu":
        lib = _load_cpu_lib()
        if lib is not None:
            out_trits = torch.empty((rows, cols), dtype=torch.int8, device="cpu")
            out_scales = torch.empty((rows, cols // QK_PTQ1_0), dtype=torch.float16, device="cpu")
            lib.ts_decode_ptq1_0_i8(_ptr_u8(blk), _ptr_i8(out_trits), _ptr_u16(out_scales), n_blocks)
            return out_trits, out_scales

    if blk.device.type == "cuda" and _HAS_TRITON:
        out_trits = torch.empty((rows, cols), dtype=torch.int8, device=blk.device)
        out_scales_u16 = torch.empty((rows, cols // QK_PTQ1_0), dtype=torch.uint16, device=blk.device)
        _triton_decode_ptq1_0_kernel[(n_blocks,)](blk, out_trits, out_scales_u16, n_blocks)
        return out_trits, out_scales_u16.view(torch.float16)

    # Exact fallback
    blk_np = blk.detach().cpu().numpy().reshape(n_blocks, BLOCK_PTQ1_0_BYTES)
    p3 = (1, 3, 9, 27, 81)
    out_t = np.empty((n_blocks, QK_PTQ1_0), dtype=np.int8)
    for i in range(5):
        c16 = blk_np[:, 0:16].astype(np.uint16)
        out_t[:, 16 * i : 16 * (i + 1)] = ((((c16 * p3[i]) & 255) * 3) >> 8).astype(np.int8) - 1
    for i in range(5):
        c8 = blk_np[:, 16:24].astype(np.uint16)
        out_t[:, 80 + 8 * i : 80 + 8 * (i + 1)] = ((((c8 * p3[i]) & 255) * 3) >> 8).astype(np.int8) - 1
    for i in range(4):
        c2 = blk_np[:, 24:26].astype(np.uint16)
        out_t[:, 120 + 2 * i : 120 + 2 * (i + 1)] = ((((c2 * p3[i]) & 255) * 3) >> 8).astype(np.int8) - 1
    scales_f16 = np.frombuffer(np.ascontiguousarray(blk_np[:, 26:28]).tobytes(), dtype=np.float16).copy()
    return (
        torch.from_numpy(out_t.reshape(rows, cols)).to(blk.device),
        torch.from_numpy(scales_f16.reshape(rows, cols // QK_PTQ1_0)).to(blk.device),
    )


# ---------------------------------------------------------------------------
# Fused 1/2/3-plane dequantization (2-bit or PTQ1_0) + optional unrotation
# ---------------------------------------------------------------------------
def decode_planes(
    packed: torch.Tensor,
    scales: torch.Tensor | None = None,
    packed2: torch.Tensor | None = None,
    scales2: torch.Tensor | None = None,
    packed3: torch.Tensor | None = None,
    scales3: torch.Tensor | None = None,
    *,
    group_size: int = 128,
    packing: Packing | int = Packing.TWO_BIT,
    rotation: Rotation | str | int = Rotation.NONE,
    unrotate: bool = False,
    out_dtype: torch.dtype = torch.float32,
    rows: int | None = None,
    cols: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 1/2/3-plane decode: (packed, scales[, packed2, scales2[, packed3, scales3]]) -> dense tile [..., M, K].

    Args:
        packed, packed2, packed3: Packed uint8 plane tensors.
            - For TWO_BIT: shape [..., M, K // 4] uint8.
            - For PTQ1_0:  shape [..., M, K // 128, 28] uint8, or 1D [M * (K // 128) * 28] with rows/cols.
        scales, scales2, scales3: fp16 scales of shape [..., M, K // group_size] (unused for PTQ1_0).
        group_size: Runtime scale group size (e.g. 128, 64; any multiple of 4 dividing K).
        packing: Packing.TWO_BIT or Packing.PTQ1_0.
        rotation: Rotation.NONE, Rotation.SIGNED_R128, or Rotation.PLAIN_H128.
        unrotate: If True and rotation != NONE, apply exact fp32 W_rot @ R^T unrotation on the fly.
        out_dtype: Output dtype in {torch.float32, torch.float16, torch.bfloat16}.
    """
    if out_dtype not in _DTYPE_TO_C:
        raise ValueError(f"Unsupported out_dtype: {out_dtype}; expected float32/float16/bfloat16")
    pack_mode = Packing(int(packing))
    rot_mode = parse_rotation(rotation)
    eff_rot = rot_mode if unrotate else Rotation.NONE

    planes_p = [packed]
    planes_s = [scales]
    if packed2 is not None:
        planes_p.append(packed2)
        planes_s.append(scales2)
    if packed3 is not None:
        if packed2 is None:
            raise ValueError("packed3 provided without packed2")
        planes_p.append(packed3)
        planes_s.append(scales3)
    n_planes = len(planes_p)
    dev = packed.device

    if pack_mode == Packing.TWO_BIT:
        if any(s is None for s in planes_s):
            raise ValueError("TWO_BIT decoding requires scales for every provided plane")
        p_list = [p.contiguous() for p in planes_p]
        s_list = [s.to(torch.float16).contiguous() for s in planes_s]  # type: ignore[union-attr]
        lead_shape = p_list[0].shape[:-1]
        k_packed = p_list[0].shape[-1]
        K = k_packed * 4
        M_flat = int(np.prod(lead_shape)) if len(lead_shape) > 0 else 1
        if group_size <= 0 or (group_size % 4) != 0 or (K % group_size) != 0:
            raise ValueError(f"group_size={group_size} must be a positive multiple of 4 dividing K={K}")
        n_groups = K // group_size
        for idx, (p, s) in enumerate(zip(p_list, s_list)):
            if p.shape != p_list[0].shape:
                raise ValueError(f"Plane {idx+1} packed shape {p.shape} != plane 1 shape {p_list[0].shape}")
            if s.shape != (*lead_shape, n_groups):
                raise ValueError(
                    f"Plane {idx+1} scale shape {s.shape} != expected {(*lead_shape, n_groups)} for group_size={group_size}"
                )
        out_shape = (*lead_shape, K)

        if dev.type == "cpu":
            lib = _load_cpu_lib()
            if lib is not None:
                if out is not None:
                    if tuple(out.shape) != out_shape or out.dtype != out_dtype or out.device != dev or not out.is_contiguous():
                        raise ValueError(f"out tensor must be contiguous {out_shape} {out_dtype} on {dev}")
                    out_buf = out
                else:
                    out_buf = torch.empty(out_shape, dtype=out_dtype, device="cpu")
                c_u8_p = ctypes.POINTER(ctypes.c_uint8)
                c_u16_p = ctypes.POINTER(ctypes.c_uint16)
                p_arr = (c_u8_p * n_planes)(*(_ptr_u8(p) for p in p_list))
                s_arr = (c_u16_p * n_planes)(*(_ptr_u16(s) for s in s_list))
                rc = lib.ts_dequant_2bit_nplane(
                    n_planes,
                    p_arr,
                    s_arr,
                    ctypes.c_void_p(out_buf.data_ptr()),
                    M_flat,
                    K,
                    group_size,
                    _DTYPE_TO_C[out_dtype],
                    int(eff_rot),
                )
                if rc != 0:
                    raise RuntimeError(f"ts_dequant_2bit_nplane failed with error code {rc}")
                return out_buf

        if dev.type == "cuda" and _HAS_TRITON:
            inter_dtype = torch.float32 if eff_rot != Rotation.NONE else out_dtype
            out = torch.empty((M_flat, K), dtype=inter_dtype, device=dev)
            p2 = p_list[1] if n_planes >= 2 else p_list[0]
            s2 = s_list[1] if n_planes >= 2 else s_list[0]
            p3 = p_list[2] if n_planes >= 3 else p_list[0]
            s3 = s_list[2] if n_planes >= 3 else s_list[0]
            block_k = min(256, max(64, triton.next_power_of_2(group_size)))
            grid = (M_flat, triton.cdiv(K, block_k))
            _triton_dequant_2bit_nplane_kernel[grid](
                p_list[0], s_list[0], p2, s2, p3, s3, out,
                M_flat, K, group_size,
                N_PLANES=n_planes,
                BLOCK_K=block_k,
            )
            if eff_rot != Rotation.NONE:
                out = rotate_h128(out, eff_rot, inverse=True, use_fwht=True).to(out_dtype)
            return out.reshape(out_shape)

        # Pure PyTorch fallback
        acc = torch.zeros((M_flat, K), dtype=torch.float32, device=dev)
        for p, s in zip(p_list, s_list):
            t = unpack_2bit(p).reshape(M_flat, K).to(torch.float32)
            sf = s.reshape(M_flat, n_groups).to(torch.float32).repeat_interleave(group_size, dim=-1)
            acc = acc + t * sf
        if eff_rot != Rotation.NONE:
            acc = rotate_h128(acc, eff_rot, inverse=True, use_fwht=True)
        return acc.to(out_dtype).reshape(out_shape)

    # Packing.PTQ1_0
    b_list = [p.contiguous().view(torch.uint8) for p in planes_p]
    if b_list[0].ndim >= 2 and b_list[0].shape[-1] == BLOCK_PTQ1_0_BYTES and rows is None and cols is None:
        lead_shape = b_list[0].shape[:-2]
        n_blk_k = b_list[0].shape[-2]
        K = n_blk_k * QK_PTQ1_0
        M_flat = int(np.prod(lead_shape)) if len(lead_shape) > 0 else 1
        out_shape = (*lead_shape, K)
    else:
        if rows is None or cols is None:
            raise ValueError(
                "For 1D PTQ1_0 block buffers, specify rows and cols (or reshape to [..., M, K//128, 28])"
            )
        M_flat = int(rows)
        K = int(cols)
        out_shape = (M_flat, K)

    if K % QK_PTQ1_0 != 0:
        raise ValueError(f"PTQ1_0 requires K ({K}) divisible by {QK_PTQ1_0}")
    n_blocks = M_flat * (K // QK_PTQ1_0)
    expected_bytes = n_blocks * BLOCK_PTQ1_0_BYTES
    for idx, b in enumerate(b_list):
        if b.numel() != expected_bytes:
            raise ValueError(f"PTQ1_0 plane {idx+1} has {b.numel()} bytes, expected {expected_bytes}")

    if dev.type == "cpu":
        lib = _load_cpu_lib()
        if lib is not None:
            if out is not None:
                if tuple(out.shape) != out_shape or out.dtype != out_dtype or out.device != dev or not out.is_contiguous():
                    raise ValueError(f"out tensor must be contiguous {out_shape} {out_dtype} on {dev}")
                out_buf = out
            else:
                out_buf = torch.empty(out_shape, dtype=out_dtype, device="cpu")
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            b_arr = (c_u8_p * n_planes)(*(_ptr_u8(b) for b in b_list))
            rc = lib.ts_dequant_ptq1_0_nplane(
                n_planes,
                b_arr,
                ctypes.c_void_p(out_buf.data_ptr()),
                M_flat,
                K,
                _DTYPE_TO_C[out_dtype],
                int(eff_rot),
            )
            if rc != 0:
                raise RuntimeError(f"ts_dequant_ptq1_0_nplane failed with error code {rc}")
            return out_buf

    if dev.type == "cuda" and _HAS_TRITON:
        inter_dtype = torch.float32 if eff_rot != Rotation.NONE else out_dtype
        out = torch.empty((M_flat, K), dtype=inter_dtype, device=dev)
        b1 = b_list[0].reshape(-1)
        b2 = b_list[1].reshape(-1) if n_planes >= 2 else b1
        b3 = b_list[2].reshape(-1) if n_planes >= 3 else b1
        _triton_dequant_ptq1_0_nplane_kernel[(n_blocks,)](b1, b2, b3, out, n_blocks, N_PLANES=n_planes)
        if eff_rot != Rotation.NONE:
            out = rotate_h128(out, eff_rot, inverse=True, use_fwht=True).to(out_dtype)
        return out.reshape(out_shape)

    # Pure fallback
    acc = torch.zeros((M_flat, K), dtype=torch.float32, device=dev)
    for b in b_list:
        t, s = decode_ptq1_0(b, M_flat, K)
        acc = acc + t.to(torch.float32) * s.to(torch.float32).repeat_interleave(QK_PTQ1_0, dim=-1)
    if eff_rot != Rotation.NONE:
        acc = rotate_h128(acc, eff_rot, inverse=True, use_fwht=True)
    return acc.to(out_dtype).reshape(out_shape)


# ---------------------------------------------------------------------------
# GGUF TS_GGML_TYPE_TS_TP2_0 = 202 block pack / unpack / dequant
# ---------------------------------------------------------------------------
def pack_tp2_0_blocks(
    p1_packed: torch.Tensor,
    s1_f16: torch.Tensor,
    p2_packed: torch.Tensor,
    s2_f16: torch.Tensor,
) -> torch.Tensor:
    """Pack 2-plane group-128 tensors into contiguous TS_GGML_TYPE_TP2_0 (68 B/block) uint8 buffer."""
    p1 = p1_packed.detach().cpu().contiguous().view(torch.uint8)
    p2 = p2_packed.detach().cpu().contiguous().view(torch.uint8)
    s1 = s1_f16.detach().cpu().to(torch.float16).contiguous()
    s2 = s2_f16.detach().cpu().to(torch.float16).contiguous()
    n_blocks = s1.numel()
    if s2.numel() != n_blocks or p1.numel() != n_blocks * 32 or p2.numel() != n_blocks * 32:
        raise ValueError("Mismatched shapes for TP2_0 packing (requires group_size=128)")

    out = torch.empty((n_blocks, BLOCK_TP2_0_BYTES), dtype=torch.uint8, device="cpu")
    lib = _load_cpu_lib()
    if lib is not None:
        rc = lib.ts_pack_tp2_0_blocks(
            _ptr_u8(p1), _ptr_u16(s1), _ptr_u8(p2), _ptr_u16(s2),
            ctypes.c_void_p(out.data_ptr()), n_blocks,
        )
        if rc != 0:
            raise RuntimeError(f"ts_pack_tp2_0_blocks failed: {rc}")
        return out

    out[:, 0:2] = s1.view(torch.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = s2.view(torch.uint8).reshape(n_blocks, 2)
    out[:, 4:36] = p1.reshape(n_blocks, 32)
    out[:, 36:68] = p2.reshape(n_blocks, 32)
    return out


def unpack_tp2_0_blocks(
    blocks: torch.Tensor,
    rows: int,
    cols: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack TS_GGML_TYPE_TP2_0 blocks into (p1_packed, s1_f16, p2_packed, s2_f16)."""
    if cols % QK_TP2_0 != 0:
        raise ValueError(f"cols={cols} must be divisible by {QK_TP2_0}")
    n_blocks = rows * (cols // QK_TP2_0)
    blk = blocks.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    if blk.numel() != n_blocks * BLOCK_TP2_0_BYTES:
        raise ValueError(f"Expected {n_blocks * BLOCK_TP2_0_BYTES} bytes, got {blk.numel()}")

    p1 = torch.empty((rows, cols // 4), dtype=torch.uint8, device="cpu")
    p2 = torch.empty((rows, cols // 4), dtype=torch.uint8, device="cpu")
    s1 = torch.empty((rows, cols // QK_TP2_0), dtype=torch.float16, device="cpu")
    s2 = torch.empty((rows, cols // QK_TP2_0), dtype=torch.float16, device="cpu")

    lib = _load_cpu_lib()
    if lib is not None:
        rc = lib.ts_unpack_tp2_0_blocks(
            ctypes.c_void_p(blk.data_ptr()),
            _ptr_u8(p1), _ptr_u16(s1), _ptr_u8(p2), _ptr_u16(s2), n_blocks,
        )
        if rc != 0:
            raise RuntimeError(f"ts_unpack_tp2_0_blocks failed: {rc}")
        return p1, s1, p2, s2

    blk2 = blk.reshape(n_blocks, BLOCK_TP2_0_BYTES)
    s1 = blk2[:, 0:2].contiguous().view(torch.float16).reshape(rows, cols // QK_TP2_0)
    s2 = blk2[:, 2:4].contiguous().view(torch.float16).reshape(rows, cols // QK_TP2_0)
    p1 = blk2[:, 4:36].contiguous().reshape(rows, cols // 4)
    p2 = blk2[:, 36:68].contiguous().reshape(rows, cols // 4)
    return p1, s1, p2, s2


def dequant_tp2_0_blocks(
    blocks: torch.Tensor,
    rows: int,
    cols: int,
    *,
    out_dtype: torch.dtype = torch.float32,
    rotation: Rotation | str | int = Rotation.NONE,
    unrotate: bool = False,
) -> torch.Tensor:
    """Dequantize TS_GGML_TYPE_TS_TP2_0 (GGUF type 202) blocks directly into [rows, cols]."""
    if out_dtype not in _DTYPE_TO_C:
        raise ValueError(f"Unsupported out_dtype: {out_dtype}")
    eff_rot = parse_rotation(rotation) if unrotate else Rotation.NONE
    blk = blocks.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    lib = _load_cpu_lib()
    if lib is not None:
        out = torch.empty((rows, cols), dtype=out_dtype, device="cpu")
        rc = lib.ts_dequant_tp2_0_blocks(
            ctypes.c_void_p(blk.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            rows,
            cols,
            _DTYPE_TO_C[out_dtype],
            int(eff_rot),
        )
        if rc != 0:
            raise RuntimeError(f"ts_dequant_tp2_0_blocks failed: {rc}")
        return out
    p1, s1, p2, s2 = unpack_tp2_0_blocks(blk, rows, cols)
    return decode_planes(p1, s1, p2, s2, group_size=QK_TP2_0, rotation=eff_rot, unrotate=unrotate, out_dtype=out_dtype)


# ---------------------------------------------------------------------------
# SSD Per-Expert Block header parser, builder & decoder (Sections A & E ABI)
# ---------------------------------------------------------------------------
def _extract_raw_bytes(block: Any) -> memoryview:
    if isinstance(block, (bytes, bytearray, memoryview)):
        return memoryview(block).cast("B")
    if isinstance(block, np.ndarray):
        return memoryview(np.ascontiguousarray(block, dtype=np.uint8)).cast("B")
    if isinstance(block, torch.Tensor):
        arr = block.detach().cpu().contiguous().view(torch.uint8).numpy()
        return memoryview(arr).cast("B")
    # Duck-typed ExpertBlock object from Section E
    for attr in ("buffer", "raw_bytes", "data", "raw"):
        val = getattr(block, attr, None)
        if val is not None:
            return _extract_raw_bytes(val)
    raise TypeError(f"Unsupported expert block type: {type(block)!r}")


def parse_expert_block_header(block: Any) -> dict[str, Any]:
    """Parse ts_expert_block_header_t from an SSD expert block buffer."""
    mv = _extract_raw_bytes(block)
    if len(mv) < _EXPERT_HDR_STRUCT.size:
        raise ValueError(f"Block too small ({len(mv)} B < {_EXPERT_HDR_STRUCT.size} B header)")
    vals = _EXPERT_HDR_STRUCT.unpack_from(mv, 0)
    (
        magic,
        version,
        layer_id,
        expert_id,
        hidden_dim,
        expert_width,
        group_size,
        payload_bytes,
        block_bytes,
        checksum_crc32c,
        packing,
        rotation,
        p0,
        p1,
        p2,
        flags,
        reserved0,
        g0,
        g1,
        g2,
        align_bytes,
    ) = vals[:21]

    def _mat3x3(offset: int) -> list[list[int]]:
        flat = vals[offset : offset + 9]
        return [list(flat[0:3]), list(flat[3:6]), list(flat[6:9])]

    return {
        "magic": magic,
        "version": version,
        "layer_id": layer_id,
        "expert_id": expert_id,
        "hidden_dim": hidden_dim,
        "expert_width": expert_width,
        "group_size": group_size,
        "payload_bytes": payload_bytes,
        "block_bytes": block_bytes,
        "checksum_crc32c": checksum_crc32c,
        "packing": Packing(packing),
        "rotation": Rotation(rotation),
        "proj_planes": [p0, p1, p2],
        "flags": flags,
        "folded_gain_applied": bool(flags & 1),
        "reserved0": reserved0,
        "folded_gain": [g0, g1, g2],
        "align_bytes": align_bytes,
        "packed_offset": _mat3x3(21),
        "packed_bytes": _mat3x3(30),
        "scale_offset": _mat3x3(39),
        "scale_bytes": _mat3x3(48),
        "shadow_file_offset": vals[57],
        "shadow_block_bytes": vals[58],
    }


def _align_up(x: int, align: int) -> int:
    return (x + align - 1) & ~(align - 1)


def build_expert_block(
    gate_planes: list[tuple[torch.Tensor, torch.Tensor | None]],
    up_planes: list[tuple[torch.Tensor, torch.Tensor | None]],
    down_planes: list[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    layer_id: int = 0,
    expert_id: int = 0,
    hidden_dim: int,
    expert_width: int,
    group_size: int = 128,
    packing: Packing | int = Packing.TWO_BIT,
    rotation: Rotation | str | int = Rotation.SIGNED_R128,
    folded_gain: tuple[float, float, float] = (1.0, 1.0, 1.0),
    folded_gain_applied: bool = False,
) -> bytearray:
    """Construct a spec-compliant, page-aligned (TS_SSD_ALIGN), CRC32C-verified SSD expert block."""
    pack_mode = Packing(int(packing))
    rot_mode = parse_rotation(rotation)
    projs = [gate_planes, up_planes, down_planes]

    # Sub-tensors start at offset 256 (64-byte aligned, directly past 256-byte v2 header)
    cursor = _align_up(_EXPERT_HDR_STRUCT.size, 64)
    chunks: list[tuple[int, bytes]] = []
    packed_offset = [[0] * MAX_PLANES for _ in range(3)]
    packed_bytes = [[0] * MAX_PLANES for _ in range(3)]
    scale_offset = [[0] * MAX_PLANES for _ in range(3)]
    scale_bytes = [[0] * MAX_PLANES for _ in range(3)]
    proj_planes = [len(gate_planes), len(up_planes), len(down_planes)]

    for proj_idx, plist in enumerate(projs):
        if not (1 <= len(plist) <= MAX_PLANES):
            raise ValueError(f"Projection {proj_idx} must have 1..{MAX_PLANES} planes, got {len(plist)}")
        for pl_idx, (p_tensor, s_tensor) in enumerate(plist):
            p_bytes = p_tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            cursor = _align_up(cursor, 64)
            packed_offset[proj_idx][pl_idx] = cursor
            packed_bytes[proj_idx][pl_idx] = len(p_bytes)
            chunks.append((cursor, p_bytes))
            cursor += len(p_bytes)

            if pack_mode == Packing.TWO_BIT:
                if s_tensor is None:
                    raise ValueError("TWO_BIT expert block requires scales for every plane")
                s_bytes = s_tensor.detach().cpu().to(torch.float16).contiguous().view(torch.uint8).numpy().tobytes()
                cursor = _align_up(cursor, 64)
                scale_offset[proj_idx][pl_idx] = cursor
                scale_bytes[proj_idx][pl_idx] = len(s_bytes)
                chunks.append((cursor, s_bytes))
                cursor += len(s_bytes)

    payload_bytes = cursor
    block_bytes = _align_up(payload_bytes, SSD_ALIGN)
    buf = bytearray(block_bytes)

    flags = 1 if folded_gain_applied else 0
    hdr_fields = [
        SSD_BLOCK_MAGIC,
        SSD_FORMAT_VER,
        int(layer_id),
        int(expert_id),
        int(hidden_dim),
        int(expert_width),
        int(group_size),
        int(payload_bytes),
        int(block_bytes),
        0,  # checksum_crc32c placeholder = 0
        int(pack_mode),
        int(rot_mode),
        proj_planes[0],
        proj_planes[1],
        proj_planes[2],
        flags,
        0,  # reserved0
        float(folded_gain[0]),
        float(folded_gain[1]),
        float(folded_gain[2]),
        int(SSD_ALIGN),  # align_bytes
    ]
    for mat in (packed_offset, packed_bytes, scale_offset, scale_bytes):
        for row in mat:
            hdr_fields.extend(row)
    hdr_fields.append(0)       # shadow_file_offset
    hdr_fields.append(0)       # shadow_block_bytes
    hdr_fields.extend([0] * 9) # reserved1[9]

    _EXPERT_HDR_STRUCT.pack_into(buf, 0, *hdr_fields)
    for off, raw in chunks:
        buf[off : off + len(raw)] = raw

    checksum = crc32c(memoryview(buf)[:payload_bytes])
    struct.pack_into("<I", buf, _EXPERT_HDR_CRC_OFFSET, checksum)
    return buf


def decode_expert_block(
    block: Any,
    *,
    out_dtype: torch.dtype = torch.float32,
    unrotate: bool = False,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Decode a contiguous page-aligned SSD expert block into dense gate/up/down tiles.

    Accepts raw bytes/bytearray/memoryview/ndarray/uint8 Tensor or an ExpertBlock object
    exposing `.buffer` / `.raw_bytes`.

    Returns:
        {"gate": Tensor[I, D], "up": Tensor[I, D], "down": Tensor[D, I], "header": dict}
    """
    if out_dtype not in _DTYPE_TO_C:
        raise ValueError(f"Unsupported out_dtype: {out_dtype}")

    mv = _extract_raw_bytes(block)
    hdr = parse_expert_block_header(mv)

    if hdr["magic"] != SSD_BLOCK_MAGIC:
        raise ValueError(f"Invalid expert block magic: 0x{hdr['magic']:08x}")
    if hdr["version"] != SSD_FORMAT_VER:
        raise ValueError(f"Unsupported expert block version: {hdr['version']}")

    D = hdr["hidden_dim"]
    I = hdr["expert_width"]
    target_dev = torch.device(device) if device is not None else torch.device("cpu")

    # Fast native C++ decode on CPU (also validates CRC32C in zero-copy C)
    lib = _load_cpu_lib()
    if lib is not None and target_dev.type == "cpu":
        # Zero-copy pointer extraction for writable buffers / tensors, fallback copy for immutable bytes
        if isinstance(block, torch.Tensor) and block.device.type == "cpu" and block.is_contiguous():
            raw_tensor = block.view(torch.uint8).reshape(-1)
        elif not mv.readonly:
            raw_tensor = torch.frombuffer(mv, dtype=torch.uint8)
        else:
            raw_tensor = torch.frombuffer(bytearray(mv), dtype=torch.uint8)
        gate = torch.empty((I, D), dtype=out_dtype, device="cpu")
        up = torch.empty((I, D), dtype=out_dtype, device="cpu")
        down = torch.empty((D, I), dtype=out_dtype, device="cpu")
        rc = lib.ts_decode_expert_block(
            ctypes.c_void_p(raw_tensor.data_ptr()),
            raw_tensor.numel(),
            ctypes.c_void_p(gate.data_ptr()),
            ctypes.c_void_p(up.data_ptr()),
            ctypes.c_void_p(down.data_ptr()),
            _DTYPE_TO_C[out_dtype],
            1 if unrotate else 0,
        )
        if rc != 0:
            raise ValueError(f"ts_decode_expert_block failed with error code {rc} (CRC or format mismatch)")
        return {"gate": gate, "up": up, "down": down, "header": hdr}

    # Verify CRC32C in Python (zero-copy 3-part CRC) for GPU or pure-Python path
    payload_bytes = hdr["payload_bytes"]
    if payload_bytes < _EXPERT_HDR_STRUCT.size or payload_bytes > len(mv):
        raise ValueError(f"Invalid payload_bytes={payload_bytes} for buffer len={len(mv)}")
    c = crc32c(mv[:_EXPERT_HDR_CRC_OFFSET], 0)
    c = crc32c(b"\x00\x00\x00\x00", c)
    c = crc32c(mv[_EXPERT_HDR_CRC_OFFSET + 4 : payload_bytes], c)
    if c != hdr["checksum_crc32c"]:
        raise ValueError(f"Expert block CRC32C mismatch: got 0x{c:08x}, expected 0x{hdr['checksum_crc32c']:08x}")

    packing = hdr["packing"]
    rotation = hdr["rotation"]
    group_size = hdr["group_size"]
    gain_applied = hdr["folded_gain_applied"]

    names = ("gate", "up", "down")
    shapes = ((I, D), (I, D), (D, I))
    results: dict[str, Any] = {"header": hdr}

    for proj_idx, (name, (M, K)) in enumerate(zip(names, shapes)):
        n_planes = hdr["proj_planes"][proj_idx]
        p_tensors: list[torch.Tensor | None] = [None, None, None]
        s_tensors: list[torch.Tensor | None] = [None, None, None]

        for pl in range(n_planes):
            po = hdr["packed_offset"][proj_idx][pl]
            pb = hdr["packed_bytes"][proj_idx][pl]
            p_raw = torch.frombuffer(bytearray(mv[po : po + pb]), dtype=torch.uint8)
            if packing == Packing.TWO_BIT:
                p_tensors[pl] = p_raw.reshape(M, K // 4).to(target_dev)
                so = hdr["scale_offset"][proj_idx][pl]
                sb = hdr["scale_bytes"][proj_idx][pl]
                s_raw = torch.frombuffer(bytearray(mv[so : so + sb]), dtype=torch.uint8)
                s_tensors[pl] = s_raw.view(torch.float16).reshape(M, K // group_size).to(target_dev)
            else:
                p_tensors[pl] = p_raw.to(target_dev)

        gain = 1.0 if gain_applied else float(hdr["folded_gain"][proj_idx])
        inter_dtype = torch.float32 if gain != 1.0 else out_dtype
        w = decode_planes(
            p_tensors[0],  # type: ignore[arg-type]
            s_tensors[0],
            p_tensors[1],
            s_tensors[1],
            p_tensors[2],
            s_tensors[2],
            group_size=group_size,
            packing=packing,
            rotation=rotation,
            unrotate=unrotate,
            out_dtype=inter_dtype,
            rows=M if packing == Packing.PTQ1_0 else None,
            cols=K if packing == Packing.PTQ1_0 else None,
        )
        if gain != 1.0:
            w = (w * gain).to(out_dtype)
        results[name] = w

    return results


__all__ = [
    "cpu_isa",
    "pack_2bit",
    "unpack_2bit",
    "pack_ptq1_0",
    "decode_ptq1_0",
    "decode_planes",
    "pack_tp2_0_blocks",
    "unpack_tp2_0_blocks",
    "dequant_tp2_0_blocks",
    "parse_expert_block_header",
    "build_expert_block",
    "decode_expert_block",
]
