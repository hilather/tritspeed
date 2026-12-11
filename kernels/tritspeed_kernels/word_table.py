"""Section D: Word-table lookup & tied-head logits.

Implements BOTH paths cleanly with exact fp32 accumulation by default:
  1. DenseWordTable:
       Wraps a dense fp32/fp16/bf16 [V, D] embedding table + optional exact fp32
       eos.row [D] and fp32 scalar eos.bias for eos_token_id (default 151643),
       matching pilot-0.5b/t05/eos_row.py and t05/common.py tied-table semantics.
       Supports rotation = NONE | SIGNED_R128 | PLAIN_H128 by runtime flag.
  2. PackedV5WordTable:
       Implements the TSV5 (version 1) binary format specified in
       docs/spec/table-v5-binary-format.md:
         - 128-byte header with dual CRC32C verification
         - Multi-band BW_16-aligned pure-ternary Layer 1 (2-bit or 5-trit PTQ1_0)
           with variable runtime planes per (tier, band) including 0-plane
           skipped tail bands and tier=255 zeroed padding tokens
         - Per-tier log-grid scale LUT (fp16/fp32) or analytic log grid
         - Acyclic hot-parent BPE-merge DAG (tier[left] < tier[child] and
           tier[right] < tier[child])
         - Sparse CSR decoupled 2nd residual ternary layer E_q^(2)
         - Optional exact fp32 eos.row + eos.bias
       Provides:
         - pack_tsv5 / save_tsv5 / load_tsv5 (byte-exact with CRC32C)
         - decode_rows(row_ids): decode-on-gather resolving ONLY requested rows
           and their bounded-depth hot BPE-DAG ancestors (bit-exact with
           reconstruct_dense()[row_ids])
         - embed(token_ids): zero full-table materialization
         - logits(hidden, vocab_chunk_size=8192, ...): streaming chunked tied-head
           fp32 logits without materializing [V, D] (with optional Triton kernel
           on CUDA and fast vectorized CPU fallback)
         - reconstruct_dense(): full [V, D] reference reconstruction
         - memory_bytes() / size_breakdown() / effective_bpw()
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .common import (
    Packing,
    R128_SIGNS_I8,
    Rotation,
    crc32c,
    parse_rotation,
    rotate_h128,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

# ---------------------------------------------------------------------------
# TSV5 Format Constants (strictly matching docs/spec/table-v5-binary-format.md)
# ---------------------------------------------------------------------------
TSV5_MAGIC = b"TSV50001"
TSV5_VERSION = 1
TSV5_HEADER_BYTES = 128
TSV5_UNUSED_TIER = 255
TSV5_NO_EOS = 0xFFFFFFFF
DEFAULT_EOS_TOKEN_ID = 151643
DEFAULT_BANDS_896 = (16, 16, 32, 64, 128, 128, 128, 128, 128, 128)

TSV5_FLAG_TIER_SCALE_LUT = 1 << 0
TSV5_FLAG_TIER_BAND_GAINS = 1 << 1
TSV5_FLAG_GLOBAL_MEAN = 1 << 2
TSV5_FLAG_CUSTOM_ROT_SIGNS = 1 << 3

TSV5_LUT_DTYPE_FP32 = 0
TSV5_LUT_DTYPE_FP16 = 1

# Header layout: 128 bytes total; crc32c at offset 116 covers bytes [0..116)
_HEADER_FMT = "<8sIIIIHHIBBBBBBBBHHfffQQQQQQIIIIQ"
_HEADER_STRUCT = struct.Struct(_HEADER_FMT)
assert _HEADER_STRUCT.size == TSV5_HEADER_BYTES
_HEADER_CRC_OFFSET = 116

# DAG record: (child_id, left_parent_id, right_parent_id, alpha_left_f16_u16, alpha_right_f16_u16)
_DAG_REC_STRUCT = struct.Struct("<IIIHH")
assert _DAG_REC_STRUCT.size == 16

# Residual sub-header: (n_rows, residual_planes, residual_packing, residual_group_size, payload_bytes)
_RES_HDR_STRUCT = struct.Struct("<IBBHQ")
assert _RES_HDR_STRUCT.size == 16

# PTQ1_0 128-trit stage geometry (exact match to pilot-0.5b/pack_5trit.py)
_PTQ128_STAGES = ((0, 0, 16, 5), (80, 16, 8, 5), (120, 24, 2, 4))


def _align8(n: int) -> int:
    return (n + 7) & ~7


# ---------------------------------------------------------------------------
# Precomputed Bit-Exact Unpack Lookup Tables (2-bit & PTQ1_0 1..5 digits)
# ---------------------------------------------------------------------------
def _build_2bit_lut() -> np.ndarray:
    lut = np.empty((256, 4), dtype=np.int8)
    for b in range(256):
        lut[b, 0] = (b & 0x03) - 1
        lut[b, 1] = ((b >> 2) & 0x03) - 1
        lut[b, 2] = ((b >> 4) & 0x03) - 1
        lut[b, 3] = ((b >> 6) & 0x03) - 1
    return lut


def _build_ptq_luts() -> dict[int, np.ndarray]:
    luts: dict[int, np.ndarray] = {}
    for d in range(1, 6):
        lut = np.empty((256, d), dtype=np.int8)
        for code in range(256):
            for i in range(d):
                dig = (((code * (3 ** i)) & 255) * 3) >> 8
                lut[code, i] = dig - 1
        luts[d] = lut
    return luts


_LUT_2BIT: np.ndarray = _build_2bit_lut()
_LUT_PTQ: dict[int, np.ndarray] = _build_ptq_luts()


# ---------------------------------------------------------------------------
# Ternary Packing / Unpacking Primitives (Bit-Exact)
# ---------------------------------------------------------------------------
def packed_band_bytes(width: int, packing: Packing | int) -> int:
    """Return exact packed bytes per ternary plane for a BW_16-aligned band width."""
    if width <= 0 or width % 16 != 0:
        raise ValueError(f"Band width must be a positive multiple of 16, got {width}")
    p = Packing(int(packing))
    if p == Packing.TWO_BIT:
        return width // 4
    if p == Packing.PTQ1_0:
        if width % 128 == 0:
            return (width // 128) * 26
        return (width // 5) + (1 if (width % 5) != 0 else 0)
    raise ValueError(f"Unsupported packing: {packing!r}")


def pack_trits_2bit_np(trits: np.ndarray) -> np.ndarray:
    """Pack int8 trits in {-1, 0, +1} of shape [..., W] (W % 4 == 0) into uint8 [..., W // 4]."""
    arr = np.asarray(trits, dtype=np.int8)
    w = arr.shape[-1]
    if w % 4 != 0:
        raise ValueError(f"2-bit packing requires last dim divisible by 4, got {w}")
    if arr.size and (int(arr.min()) < -1 or int(arr.max()) > 1):
        raise ValueError("Trits must be in {-1, 0, +1}")
    codes = (arr + 1).astype(np.uint8).reshape(*arr.shape[:-1], w // 4, 4)
    out = (
        codes[..., 0]
        | (codes[..., 1] << 2)
        | (codes[..., 2] << 4)
        | (codes[..., 3] << 6)
    )
    return np.ascontiguousarray(out, dtype=np.uint8)


def unpack_trits_2bit_np(packed: np.ndarray, width: int) -> np.ndarray:
    """Unpack uint8 [..., W // 4] back to int8 [..., W] trits in {-1, 0, +1}."""
    arr = np.asarray(packed, dtype=np.uint8)
    expected = width // 4
    if arr.shape[-1] != expected:
        raise ValueError(f"Expected {expected} bytes/plane for width={width}, got {arr.shape[-1]}")
    return _LUT_2BIT[arr].reshape(*arr.shape[:-1], width)


def pack_trits_ptq1_0_np(trits: np.ndarray) -> np.ndarray:
    """Pack int8 trits in {-1, 0, +1} of shape [..., W] (W % 16 == 0) using PTQ1_0 encoding.

    For W % 128 == 0, uses the exact 26-byte/128-trit PTQ1_0 stage layout
    ((0, 0, 16, 5), (80, 16, 8, 5), (120, 24, 2, 4)) matching pilot-0.5b/pack_5trit.py.
    For W % 128 != 0 (e.g. 16, 32, 64), uses contiguous 5-trit lanes + 1 remainder lane
    with the identical PTQ1_0 multiplier formula ceil(v * 256 * 3^(5-d) / 243).
    """
    arr = np.asarray(trits, dtype=np.int8)
    w = arr.shape[-1]
    if w <= 0 or w % 16 != 0:
        raise ValueError(f"PTQ1_0 band packing requires W % 16 == 0, got {w}")
    if arr.size and (int(arr.min()) < -1 or int(arr.max()) > 1):
        raise ValueError("Trits must be in {-1, 0, +1}")
    lead = arr.shape[:-1]

    if w % 128 == 0:
        n_blk = w // 128
        t = arr.reshape(*lead, n_blk, 128)
        blocks = np.empty((*lead, n_blk, 26), dtype=np.uint8)
        for start, offset, lane_w, digits in _PTQ128_STAGES:
            lanes = t[..., start : start + lane_w * digits].reshape(*lead, n_blk, digits, lane_w)
            val = np.zeros((*lead, n_blk, lane_w), dtype=np.uint16)
            for d_i in range(digits):
                val = val * 3 + (lanes[..., d_i, :] + 1).astype(np.uint16)
            mult = 256 * (3 ** (5 - digits))
            code = (val.astype(np.uint32) * mult + 242) // 243
            blocks[..., offset : offset + lane_w] = code.astype(np.uint8)
        return np.ascontiguousarray(blocks.reshape(*lead, n_blk * 26))

    n_full = w // 5
    rem = w % 5
    n_bytes = n_full + (1 if rem > 0 else 0)
    out = np.empty((*lead, n_bytes), dtype=np.uint8)
    if n_full > 0:
        chunks = arr[..., : n_full * 5].reshape(*lead, n_full, 5)
        val = np.zeros((*lead, n_full), dtype=np.uint32)
        for d_i in range(5):
            val = val * 3 + (chunks[..., d_i] + 1).astype(np.uint32)
        out[..., :n_full] = ((val * 256 + 242) // 243).astype(np.uint8)
    if rem > 0:
        tail = arr[..., n_full * 5 :]
        val = np.zeros(lead, dtype=np.uint32)
        for d_i in range(rem):
            val = val * 3 + (tail[..., d_i] + 1).astype(np.uint32)
        mult = 256 * (3 ** (5 - rem))
        out[..., n_full] = ((val * mult + 242) // 243).astype(np.uint8)
    return np.ascontiguousarray(out)


def unpack_trits_ptq1_0_np(packed: np.ndarray, width: int) -> np.ndarray:
    """Bit-exact LUT decode of PTQ1_0 packed bytes back to int8 [..., width] in {-1, 0, +1}."""
    arr = np.asarray(packed, dtype=np.uint8)
    expected = packed_band_bytes(width, Packing.PTQ1_0)
    if arr.shape[-1] != expected:
        raise ValueError(f"Expected {expected} bytes/plane for PTQ1_0 width={width}, got {arr.shape[-1]}")
    lead = arr.shape[:-1]

    if width % 128 == 0:
        n_blk = width // 128
        blocks = arr.reshape(*lead, n_blk, 26)
        out = np.empty((*lead, n_blk, 128), dtype=np.int8)
        lut5 = _LUT_PTQ[5]
        lut4 = _LUT_PTQ[4]
        # Stage 0: 16 lanes x 5 digits -> [..., n_blk, 16, 5] -> swap last 2 -> [..., n_blk, 80]
        out[..., 0:80] = np.swapaxes(lut5[blocks[..., 0:16]], -1, -2).reshape(*lead, n_blk, 80)
        # Stage 1: 8 lanes x 5 digits
        out[..., 80:120] = np.swapaxes(lut5[blocks[..., 16:24]], -1, -2).reshape(*lead, n_blk, 40)
        # Stage 2: 2 lanes x 4 digits
        out[..., 120:128] = np.swapaxes(lut4[blocks[..., 24:26]], -1, -2).reshape(*lead, n_blk, 8)
        return out.reshape(*lead, width)

    n_full = width // 5
    rem = width % 5
    out = np.empty((*lead, width), dtype=np.int8)
    if n_full > 0:
        out[..., : n_full * 5] = _LUT_PTQ[5][arr[..., :n_full]].reshape(*lead, n_full * 5)
    if rem > 0:
        out[..., n_full * 5 :] = _LUT_PTQ[rem][arr[..., n_full]]
    return out


def pack_trits_np(trits: np.ndarray, packing: Packing | int) -> np.ndarray:
    p = Packing(int(packing))
    if p == Packing.TWO_BIT:
        return pack_trits_2bit_np(trits)
    if p == Packing.PTQ1_0:
        return pack_trits_ptq1_0_np(trits)
    raise ValueError(f"Unsupported packing: {packing!r}")


def unpack_trits_np(packed: np.ndarray, width: int, packing: Packing | int) -> np.ndarray:
    p = Packing(int(packing))
    if p == Packing.TWO_BIT:
        return unpack_trits_2bit_np(packed, width)
    if p == Packing.PTQ1_0:
        return unpack_trits_ptq1_0_np(packed, width)
    raise ValueError(f"Unsupported packing: {packing!r}")


def encode_balanced_ternary_planes(q_int: np.ndarray, n_planes: int) -> np.ndarray:
    """Decompose integer lattice values q into n_planes balanced-ternary planes in {-1, 0, +1}.

    Satisfies sum_{k=0}^{n_planes-1} (3**k) * planes[k] == q_int exactly.
    Returns int8 array of shape (n_planes, *q_int.shape).
    """
    if n_planes <= 0:
        raise ValueError(f"n_planes must be >= 1, got {n_planes}")
    qmax = (3 ** n_planes - 1) // 2
    q = np.asarray(q_int, dtype=np.int64)
    if q.size and (int(q.min()) < -qmax or int(q.max()) > qmax):
        raise ValueError(
            f"Balanced-ternary value out of range [-{qmax}, {qmax}] for n_planes={n_planes}: "
            f"[{int(q.min())}, {int(q.max())}]"
        )
    out = np.empty((n_planes, *q.shape), dtype=np.int8)
    cur = q.copy()
    for k in range(n_planes):
        rem = np.mod(cur, 3)
        t = np.where(rem == 2, -1, rem).astype(np.int8)
        out[k] = t
        cur = (cur - t.astype(np.int64)) // 3
    return out


def decode_balanced_ternary_planes(planes_i8: np.ndarray) -> np.ndarray:
    """Recombine balanced-ternary planes [n_planes, ...] -> float32 sum_k 3^k * planes[k]."""
    arr = np.asarray(planes_i8, dtype=np.int8)
    n_planes = arr.shape[0]
    acc = arr[0].astype(np.float32)
    mult = 3.0
    for k in range(1, n_planes):
        acc += arr[k].astype(np.float32) * mult
        mult *= 3.0
    return acc


def _quantize_activations_int8_optin(h_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Opt-in approximate mode (approx_mode=1): per-token symmetric int8 quantization."""
    amax = h_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.clamp(torch.round(h_fp32 / scale), -127.0, 127.0)
    return q, scale


# ---------------------------------------------------------------------------
# Optional Triton Fused 2-Bit Chunk Logits Kernel (CUDA only)
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _tsv5_2bit_chunk_logits_kernel(
        h_ptr,          # [N, D] fp32
        packed_ptr,     # [M, D // 4] uint8 (single-plane 2-bit band/chunk)
        scales_ptr,     # [M, n_groups] fp32
        out_ptr,        # [N, M] fp32
        N,
        M,
        D,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_n = offs_n < N
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        n_groups = D // GROUP_SIZE
        k_bytes_stride = D // 4

        for k0 in range(0, D, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < D
            h_tile = tl.load(
                h_ptr + offs_n[:, None] * D + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            byte_idx = offs_k >> 2
            shift = (offs_k & 3) * 2
            p_bytes = tl.load(
                packed_ptr + offs_m[:, None] * k_bytes_stride + byte_idx[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=1,  # code 1 => trit 0
            )
            trits = ((p_bytes >> shift[None, :]) & 3).to(tl.float32) - 1.0
            g_idx = offs_k // GROUP_SIZE
            sc = tl.load(
                scales_ptr + offs_m[:, None] * n_groups + g_idx[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_tile = trits * sc  # [BLOCK_M, BLOCK_K]
            acc += tl.dot(h_tile, tl.trans(w_tile), allow_tf32=False)

        tl.store(
            out_ptr + offs_n[:, None] * M + offs_m[None, :],
            acc,
            mask=mask_n[:, None] & mask_m[None, :],
        )


def _validate_eos_params(
    vocab_size: int,
    hidden_dim: int,
    eos_row: torch.Tensor | None,
    eos_bias: float | torch.Tensor | None,
    eos_token_id: int,
) -> tuple[torch.Tensor | None, float | None]:
    """Validate eos.row and eos.bias strictly matching pilot-0.5b/t05/eos_row.py."""
    row_out: torch.Tensor | None = None
    bias_out: float | None = None
    if eos_row is not None:
        if not (0 <= eos_token_id < vocab_size):
            raise ValueError(f"eos_token_id={eos_token_id} out of range for vocab_size={vocab_size}")
        if eos_row.ndim != 1 or eos_row.shape[0] != hidden_dim:
            raise ValueError(f"eos_row must have shape ({hidden_dim},), got {tuple(eos_row.shape)}")
        row_f32 = eos_row.detach().to(torch.float32).contiguous()
        if not bool(torch.isfinite(row_f32).all()):
            raise ValueError("eos_row contains non-finite values")
        row_out = row_f32
    if eos_bias is not None:
        if not (0 <= eos_token_id < vocab_size):
            raise ValueError(f"eos_token_id={eos_token_id} out of range for vocab_size={vocab_size}")
        if isinstance(eos_bias, torch.Tensor):
            if eos_bias.ndim != 0:
                raise ValueError(f"eos_bias must be a scalar tensor, got shape {tuple(eos_bias.shape)}")
            b_val = float(eos_bias.detach().to(torch.float32).item())
        else:
            b_val = float(eos_bias)
        if not math.isfinite(b_val):
            raise ValueError(f"eos_bias must be finite, got {b_val}")
        bias_out = float(np.float32(b_val))
    return row_out, bias_out


# ---------------------------------------------------------------------------
# Path (a): DenseWordTable (0.5B dense fp32/fp16/bf16 + eos.row / eos.bias)
# ---------------------------------------------------------------------------
class DenseWordTable:
    """Dense word embedding & tied-head logits table with exact fp32 eos.row/eos.bias overlay.

    Matches pilot-0.5b/t05/eos_row.py and t05/common.py semantics:
      - eos_row [D] fp32 replaces row `eos_token_id` in the tied weight (applied in embed
        when `override_embed_eos=True` and always applied in exact fp32 for logits).
      - eos_bias fp32 scalar is added ONLY to `logits[..., eos_token_id]` (never to embed).
    """

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        eos_row: torch.Tensor | None = None,
        eos_bias: float | torch.Tensor | None = None,
        eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
        override_embed_eos: bool = True,
        rotation: Rotation | str | int = Rotation.NONE,
        rot_signs: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D [V, D], got shape {tuple(weight.shape)}")
        if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"Unsupported weight dtype {weight.dtype}; expected fp32/fp16/bf16")
        self.weight = weight.contiguous()
        self.vocab_size = int(weight.shape[0])
        self.hidden_dim = int(weight.shape[1])
        self.eos_token_id = int(eos_token_id)
        self.override_embed_eos = bool(override_embed_eos)
        self.rotation = parse_rotation(rotation)
        if self.rotation != Rotation.NONE and self.hidden_dim % 128 != 0:
            raise ValueError(f"Rotation {self.rotation.name} requires hidden_dim % 128 == 0, got {self.hidden_dim}")

        if rot_signs is not None:
            s_arr = (
                rot_signs.detach().cpu().numpy().astype(np.int8)
                if isinstance(rot_signs, torch.Tensor)
                else np.asarray(rot_signs, dtype=np.int8)
            )
            if s_arr.shape != (128,):
                raise ValueError(f"rot_signs must have shape (128,), got {s_arr.shape}")
            self.rot_signs: np.ndarray | None = np.ascontiguousarray(s_arr)
        else:
            self.rot_signs = None

        row_f32, bias_f32 = _validate_eos_params(
            self.vocab_size, self.hidden_dim, eos_row, eos_bias, self.eos_token_id
        )
        self.eos_row: torch.Tensor | None = (
            row_f32.to(device=self.weight.device) if row_f32 is not None else None
        )
        self.eos_bias: float | None = bias_f32

    @property
    def device(self) -> torch.device:
        return self.weight.device

    def memory_bytes(self) -> int:
        total = int(self.weight.numel() * self.weight.element_size())
        if self.eos_row is not None:
            total += int(self.eos_row.numel() * 4)
        if self.eos_bias is not None:
            total += 4
        return total

    @torch.no_grad()
    def embed(
        self,
        token_ids: torch.Tensor,
        *,
        override_embed_eos: bool | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Fast embedding gather returning [..., D].

        When `override_embed_eos` is True (default, matching t05/common.py tied weight),
        positions equal to `eos_token_id` return exact fp32 `eos_row`.
        """
        ids = token_ids.to(device=self.weight.device, dtype=torch.long)
        use_override = self.override_embed_eos if override_embed_eos is None else bool(override_embed_eos)
        target_dtype = self.weight.dtype if out_dtype is None else out_dtype

        if ids.numel() == 0:
            return torch.empty((*ids.shape, self.hidden_dim), dtype=target_dtype, device=self.weight.device)

        out = F.embedding(ids, self.weight)
        if self.rotation != Rotation.NONE:
            out = rotate_h128(out.to(torch.float32), self.rotation, inverse=True, signs=self.rot_signs)
        else:
            out = out.to(torch.float32) if (use_override and self.eos_row is not None) else out

        if use_override and self.eos_row is not None:
            eos_mask = ids == self.eos_token_id
            if bool(eos_mask.any()):
                out = out.to(torch.float32).clone()
                out[eos_mask] = self.eos_row.to(device=out.device, dtype=torch.float32)

        return out.to(target_dtype)

    @torch.no_grad()
    def logits(
        self,
        hidden: torch.Tensor,
        *,
        vocab_chunk_size: int = 16384,
        out_dtype: torch.dtype = torch.float32,
        approx_mode: int = 0,
    ) -> torch.Tensor:
        """Chunked/tiled fp32-accumulated tied-head matmul + exact fp32 eos.row/eos.bias overlay."""
        if hidden.shape[-1] != self.hidden_dim:
            raise ValueError(f"Expected hidden last dim {self.hidden_dim}, got {hidden.shape[-1]}")
        if vocab_chunk_size <= 0:
            raise ValueError(f"vocab_chunk_size must be positive, got {vocab_chunk_size}")
        if approx_mode not in (0, 1):
            raise ValueError(f"approx_mode must be 0 (exact fp32) or 1 (opt-in int8 act), got {approx_mode}")

        lead_shape = hidden.shape[:-1]
        h_orig = hidden.to(device=self.weight.device, dtype=torch.float32).reshape(-1, self.hidden_dim)
        n_tok = int(h_orig.shape[0])
        if n_tok == 0:
            return torch.empty((*lead_shape, self.vocab_size), dtype=out_dtype, device=self.weight.device)

        # Rotate activations ONCE per call if dense table is stored in rotated basis
        if self.rotation != Rotation.NONE:
            h_mm = rotate_h128(h_orig, self.rotation, inverse=False, signs=self.rot_signs)
        else:
            h_mm = h_orig

        out = torch.empty((n_tok, self.vocab_size), dtype=torch.float32, device=self.weight.device)

        if approx_mode == 1:
            h_q, h_scale = _quantize_activations_int8_optin(h_mm)
            for v0 in range(0, self.vocab_size, vocab_chunk_size):
                v1 = min(v0 + vocab_chunk_size, self.vocab_size)
                w_chunk = self.weight[v0:v1].to(torch.float32)
                out[:, v0:v1] = torch.matmul(h_q, w_chunk.T) * h_scale
        else:
            for v0 in range(0, self.vocab_size, vocab_chunk_size):
                v1 = min(v0 + vocab_chunk_size, self.vocab_size)
                w_chunk = self.weight[v0:v1].to(torch.float32)
                out[:, v0:v1] = torch.matmul(h_mm, w_chunk.T)

        # Exact fp32 eos.row dot product & eos.bias overlay on eos_token_id (always unrotated fp32)
        if self.eos_row is not None:
            out[:, self.eos_token_id] = torch.matmul(h_orig, self.eos_row.to(device=h_orig.device, dtype=torch.float32))
        if self.eos_bias is not None:
            out[:, self.eos_token_id] = out[:, self.eos_token_id] + self.eos_bias

        return out.reshape(*lead_shape, self.vocab_size).to(out_dtype)


# ---------------------------------------------------------------------------
# Path (b): PackedV5WordTable (TSV5 v1 binary format, decode-on-gather & logits)
# ---------------------------------------------------------------------------
class PackedV5WordTable:
    """Packed v5 pure-ternary word table (`TSV5` v1) with decode-on-gather and streaming logits."""

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_dim: int,
        band_widths: Sequence[int],
        n_tiers: int,
        tier_band_planes: np.ndarray,
        tier_band_group_size: np.ndarray,
        tier_band_scale_bits: np.ndarray,
        row_tier: np.ndarray,
        layer1_payload: np.ndarray,
        packing: Packing | int = Packing.PTQ1_0,
        rotation: Rotation | str | int = Rotation.NONE,
        eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
        scale_log_base: float = math.e,
        scale_min: float = -8.0,
        scale_step: float = 0.0625,
        tier_scale_lut: np.ndarray | None = None,
        scale_lut_dtype: int = TSV5_LUT_DTYPE_FP16,
        tier_band_gains: np.ndarray | None = None,
        global_mean: np.ndarray | None = None,
        rot_signs: np.ndarray | None = None,
        dag_child_ids: np.ndarray | None = None,
        dag_left_ids: np.ndarray | None = None,
        dag_right_ids: np.ndarray | None = None,
        dag_alpha_left: np.ndarray | None = None,
        dag_alpha_right: np.ndarray | None = None,
        res_planes: int = 0,
        res_packing: Packing | int = Packing.PTQ1_0,
        res_group_size: int = 0,
        res_row_ids: np.ndarray | None = None,
        res_band_masks: np.ndarray | None = None,
        res_row_offsets: np.ndarray | None = None,
        res_payload: np.ndarray | None = None,
        eos_row: torch.Tensor | np.ndarray | None = None,
        eos_bias: float | torch.Tensor | None = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.band_widths = tuple(int(w) for w in band_widths)
        self.n_bands = len(self.band_widths)
        self.n_tiers = int(n_tiers)
        self.packing = Packing(int(packing))
        self.rotation = parse_rotation(rotation)
        self.eos_token_id = int(eos_token_id)
        self.scale_log_base = float(np.float32(scale_log_base))
        self.scale_min = float(np.float32(scale_min))
        self.scale_step = float(np.float32(scale_step))

        if self.vocab_size <= 0 or self.hidden_dim <= 0:
            raise ValueError(f"Invalid shape ({self.vocab_size}, {self.hidden_dim})")
        if not (1 <= self.n_bands <= 32):
            raise ValueError(f"n_bands must be in 1..32, got {self.n_bands}")
        if not (1 <= self.n_tiers <= 254):
            raise ValueError(f"n_tiers must be in 1..254 (255 reserved for unused), got {self.n_tiers}")
        if sum(self.band_widths) != self.hidden_dim:
            raise ValueError(f"sum(band_widths)={sum(self.band_widths)} != hidden_dim={self.hidden_dim}")
        for b, w in enumerate(self.band_widths):
            if w <= 0 or w % 16 != 0:
                raise ValueError(f"Band {b} width {w} is not a positive multiple of 16 (BW_16)")
        if self.rotation != Rotation.NONE and self.hidden_dim % 128 != 0:
            raise ValueError(f"Rotation {self.rotation.name} requires hidden_dim % 128 == 0")

        # Band offsets
        offs: list[tuple[int, int]] = []
        c = 0
        for w in self.band_widths:
            offs.append((c, c + w))
            c += w
        self.band_ranges = tuple(offs)

        # Tier x Band metadata arrays
        self.tier_band_planes = np.ascontiguousarray(tier_band_planes, dtype=np.uint8)
        self.tier_band_group_size = np.ascontiguousarray(tier_band_group_size, dtype=np.uint16)
        self.tier_band_scale_bits = np.ascontiguousarray(tier_band_scale_bits, dtype=np.uint8)
        for name, arr in (
            ("tier_band_planes", self.tier_band_planes),
            ("tier_band_group_size", self.tier_band_group_size),
            ("tier_band_scale_bits", self.tier_band_scale_bits),
        ):
            if arr.shape != (self.n_tiers, self.n_bands):
                raise ValueError(f"{name} shape {arr.shape} != ({self.n_tiers}, {self.n_bands})")

        self.max_planes = int(self.tier_band_planes.max()) if self.tier_band_planes.size else 0

        # Validate per-(tier, band) group sizes & derive exact deterministic row byte strides
        self._band_plane_bytes = np.array(
            [packed_band_bytes(w, self.packing) for w in self.band_widths], dtype=np.int64
        )
        self._tier_row_bytes = np.zeros(256, dtype=np.int64)
        self._tier_band_layout: list[list[tuple[int, int, int, int, int, int]]] = []
        # Each active entry: (band_idx, byte_off_in_row, n_groups, gs, n_planes, plane_bytes)
        for t in range(self.n_tiers):
            layout_t: list[tuple[int, int, int, int, int, int]] = []
            boff = 0
            for b in range(self.n_bands):
                p = int(self.tier_band_planes[t, b])
                gs = int(self.tier_band_group_size[t, b])
                sb = int(self.tier_band_scale_bits[t, b])
                w = self.band_widths[b]
                if p == 0:
                    if gs != 0:
                        raise ValueError(f"Skipped cell (t={t}, b={b}) must have gs=0, got {gs}")
                    continue
                if gs <= 0 or gs % 16 != 0 or w % gs != 0:
                    raise ValueError(f"Invalid group size gs={gs} for band {b} width={w}")
                if not (1 <= sb <= 8):
                    raise ValueError(f"Invalid scale_bits={sb} for active cell (t={t}, b={b})")
                ng = w // gs
                pb = int(self._band_plane_bytes[b])
                layout_t.append((b, boff, ng, gs, p, pb))
                boff += ng + p * pb
            self._tier_band_layout.append(layout_t)
            self._tier_row_bytes[t] = boff

        # Row tier map + O(1) prefix-sum offsets
        self.row_tier = np.ascontiguousarray(row_tier, dtype=np.uint8)
        if self.row_tier.shape != (self.vocab_size,):
            raise ValueError(f"row_tier shape {self.row_tier.shape} != ({self.vocab_size},)")
        invalid_tiers = (self.row_tier >= self.n_tiers) & (self.row_tier != TSV5_UNUSED_TIER)
        if bool(invalid_tiers.any()):
            raise ValueError(f"row_tier contains invalid tier IDs outside 0..{self.n_tiers - 1} and 255")

        row_sizes = self._tier_row_bytes[self.row_tier]
        self.row_offsets = np.empty(self.vocab_size + 1, dtype=np.int64)
        self.row_offsets[0] = 0
        np.cumsum(row_sizes, out=self.row_offsets[1:])
        expected_l1_bytes = int(self.row_offsets[-1])

        self.layer1_payload = np.ascontiguousarray(layer1_payload, dtype=np.uint8).reshape(-1)
        if self.layer1_payload.size != expected_l1_bytes:
            raise ValueError(
                f"layer1_payload has {self.layer1_payload.size} bytes, expected {expected_l1_bytes}"
            )

        # Scale LUT or analytic log grid
        self.scale_lut_dtype = int(scale_lut_dtype)
        if tier_scale_lut is not None:
            if self.scale_lut_dtype == TSV5_LUT_DTYPE_FP16:
                self.tier_scale_lut: np.ndarray | None = np.ascontiguousarray(tier_scale_lut, dtype=np.float16)
            elif self.scale_lut_dtype == TSV5_LUT_DTYPE_FP32:
                self.tier_scale_lut = np.ascontiguousarray(tier_scale_lut, dtype=np.float32)
            else:
                raise ValueError(f"Invalid scale_lut_dtype={scale_lut_dtype}")
            if self.tier_scale_lut.ndim != 2 or self.tier_scale_lut.shape[0] != self.n_tiers:
                raise ValueError(
                    f"tier_scale_lut shape {self.tier_scale_lut.shape} incompatible with n_tiers={self.n_tiers}"
                )
            self.scale_lut_entries = int(self.tier_scale_lut.shape[1])
            self._scale_lut_f32 = self.tier_scale_lut.astype(np.float32)
        else:
            self.tier_scale_lut = None
            self.scale_lut_entries = 0
            # Precompute 256-entry analytic fp32 scale table for O(1) lookup
            idx = np.arange(256, dtype=np.float64)
            analytic = np.zeros(256, dtype=np.float32)
            exps = self.scale_min + (idx[1:] - 1.0) * self.scale_step
            analytic[1:] = np.power(self.scale_log_base, exps).astype(np.float32)
            self._scale_lut_f32 = np.broadcast_to(analytic[None, :], (self.n_tiers, 256)).copy()

        # Optional per-tier-per-band cold Bussgang gains
        if tier_band_gains is not None:
            self.tier_band_gains: np.ndarray | None = np.ascontiguousarray(tier_band_gains, dtype=np.float16)
            if self.tier_band_gains.shape != (self.n_tiers, self.n_bands):
                raise ValueError(f"tier_band_gains shape {self.tier_band_gains.shape} != ({self.n_tiers}, {self.n_bands})")
            self._gains_f32 = self.tier_band_gains.astype(np.float32)
        else:
            self.tier_band_gains = None
            self._gains_f32 = np.ones((self.n_tiers, self.n_bands), dtype=np.float32)

        # Optional global mean
        if global_mean is not None:
            self.global_mean: np.ndarray | None = np.ascontiguousarray(global_mean, dtype=np.float16)
            if self.global_mean.shape != (self.hidden_dim,):
                raise ValueError(f"global_mean shape {self.global_mean.shape} != ({self.hidden_dim},)")
            self._global_mean_f32: np.ndarray | None = self.global_mean.astype(np.float32)
        else:
            self.global_mean = None
            self._global_mean_f32 = None

        # Optional custom rotation signs
        if rot_signs is not None:
            s = np.ascontiguousarray(rot_signs, dtype=np.int8)
            if s.shape != (128,):
                raise ValueError(f"rot_signs shape {s.shape} != (128,)")
            self.rot_signs: np.ndarray | None = s
        else:
            self.rot_signs = None

        # Section 3: Hot-Parent BPE-Merge DAG
        if dag_child_ids is not None and len(dag_child_ids) > 0:
            self.dag_child_ids = np.ascontiguousarray(dag_child_ids, dtype=np.uint32)
            self.dag_left_ids = np.ascontiguousarray(dag_left_ids, dtype=np.uint32)
            self.dag_right_ids = np.ascontiguousarray(dag_right_ids, dtype=np.uint32)
            self.dag_alpha_left = np.ascontiguousarray(dag_alpha_left, dtype=np.float16)
            self.dag_alpha_right = np.ascontiguousarray(dag_alpha_right, dtype=np.float16)
            n_e = int(self.dag_child_ids.size)
            for arr in (self.dag_left_ids, self.dag_right_ids, self.dag_alpha_left, self.dag_alpha_right):
                if arr.shape != (n_e,):
                    raise ValueError("Mismatched DAG array lengths")
            if n_e > 1 and not bool(np.all(self.dag_child_ids[1:] > self.dag_child_ids[:-1])):
                raise ValueError("DAG child_ids must be strictly sorted ascending with no duplicates")
            if (
                int(self.dag_child_ids.max()) >= self.vocab_size
                or int(self.dag_left_ids.max()) >= self.vocab_size
                or int(self.dag_right_ids.max()) >= self.vocab_size
            ):
                raise ValueError("DAG token ID out of range")
            # Enforce strict acyclicity: tier[left] < tier[child] and tier[right] < tier[child]
            tc = self.row_tier[self.dag_child_ids]
            tl_p = self.row_tier[self.dag_left_ids]
            tr_p = self.row_tier[self.dag_right_ids]
            if bool((tc == TSV5_UNUSED_TIER).any()):
                raise ValueError("DAG child cannot be an unused (tier=255) token")
            if bool((tl_p >= tc).any()) or bool((tr_p >= tc).any()):
                raise ValueError(
                    "BPE-DAG acyclicity violated: must satisfy tier[left] < tier[child] and tier[right] < tier[child]"
                )
            self.has_dag = True
            self._dag_alpha_left_f32 = self.dag_alpha_left.astype(np.float32)
            self._dag_alpha_right_f32 = self.dag_alpha_right.astype(np.float32)
            self._dag_row_to_edge = np.full(self.vocab_size, -1, dtype=np.int32)
            self._dag_row_to_edge[self.dag_child_ids] = np.arange(n_e, dtype=np.int32)
            # Pre-bucket DAG edges by ascending child tier for fast reconstruct_dense()
            self._dag_edges_by_tier: list[np.ndarray] = []
            for t in range(self.n_tiers):
                self._dag_edges_by_tier.append(np.nonzero(tc == t)[0].astype(np.int64))
        else:
            self.has_dag = False
            self.dag_child_ids = np.empty(0, dtype=np.uint32)
            self.dag_left_ids = np.empty(0, dtype=np.uint32)
            self.dag_right_ids = np.empty(0, dtype=np.uint32)
            self.dag_alpha_left = np.empty(0, dtype=np.float16)
            self.dag_alpha_right = np.empty(0, dtype=np.float16)
            self._dag_alpha_left_f32 = np.empty(0, dtype=np.float32)
            self._dag_alpha_right_f32 = np.empty(0, dtype=np.float32)
            self._dag_row_to_edge = np.full(self.vocab_size, -1, dtype=np.int32)
            self._dag_edges_by_tier = [np.empty(0, dtype=np.int64) for _ in range(self.n_tiers)]

        # Section 4: Decoupled 2nd Residual Ternary Layer
        if res_row_ids is not None and len(res_row_ids) > 0:
            self.has_residual_layer = True
            self.res_planes = int(res_planes)
            self.res_packing = Packing(int(res_packing))
            self.res_group_size = int(res_group_size)
            if self.res_planes <= 0:
                raise ValueError(f"res_planes must be >= 1, got {self.res_planes}")
            if self.res_group_size != 0 and self.res_group_size % 16 != 0:
                raise ValueError(f"res_group_size must be 0 or multiple of 16, got {self.res_group_size}")
            self.res_row_ids = np.ascontiguousarray(res_row_ids, dtype=np.uint32)
            self.res_band_masks = np.ascontiguousarray(res_band_masks, dtype=np.uint32)
            self.res_row_offsets = np.ascontiguousarray(res_row_offsets, dtype=np.uint32)
            self.res_payload = np.ascontiguousarray(res_payload, dtype=np.uint8).reshape(-1)
            k_res = int(self.res_row_ids.size)
            if self.res_band_masks.shape != (k_res,) or self.res_row_offsets.shape != (k_res + 1,):
                raise ValueError("Mismatched residual CSR index lengths")
            if k_res > 1 and not bool(np.all(self.res_row_ids[1:] > self.res_row_ids[:-1])):
                raise ValueError("res_row_ids must be strictly sorted ascending with no duplicates")
            if int(self.res_row_ids.max()) >= self.vocab_size:
                raise ValueError("Residual row_id out of range")
            if int(self.res_row_offsets[0]) != 0 or int(self.res_row_offsets[-1]) != int(self.res_payload.size):
                raise ValueError("Residual row_offsets endpoints do not match payload_bytes")
            self._res_band_plane_bytes = np.array(
                [packed_band_bytes(w, self.res_packing) for w in self.band_widths], dtype=np.int64
            )
            self._res_row_to_idx = np.full(self.vocab_size, -1, dtype=np.int32)
            self._res_row_to_idx[self.res_row_ids] = np.arange(k_res, dtype=np.int32)
        else:
            self.has_residual_layer = False
            self.res_planes = 0
            self.res_packing = Packing(int(res_packing))
            self.res_group_size = 0
            self.res_row_ids = np.empty(0, dtype=np.uint32)
            self.res_band_masks = np.empty(0, dtype=np.uint32)
            self.res_row_offsets = np.zeros(1, dtype=np.uint32)
            self.res_payload = np.empty(0, dtype=np.uint8)
            self._res_band_plane_bytes = np.zeros(self.n_bands, dtype=np.int64)
            self._res_row_to_idx = np.full(self.vocab_size, -1, dtype=np.int32)

        # Section 5: Optional exact fp32 eos.row & eos.bias
        eos_row_t = (
            torch.from_numpy(np.ascontiguousarray(eos_row, dtype=np.float32))
            if isinstance(eos_row, np.ndarray)
            else eos_row
        )
        row_f32, bias_f32 = _validate_eos_params(
            self.vocab_size, self.hidden_dim, eos_row_t, eos_bias, self.eos_token_id
        )
        self.eos_row: torch.Tensor | None = row_f32.cpu() if row_f32 is not None else None
        self.eos_bias: float | None = bias_f32

    def _res_band_gs(self, b: int) -> int:
        w = self.band_widths[b]
        if self.res_group_size == 0:
            return w
        gs = min(self.res_group_size, w)
        if w % gs != 0:
            raise ValueError(f"Residual group_size={gs} does not divide band {b} width={w}")
        return gs

    # -----------------------------------------------------------------------
    # Size & Effective bpw Accounting
    # -----------------------------------------------------------------------
    def size_breakdown(self) -> dict[str, int]:
        meta_bytes = (
            self.n_bands * 2
            + self.n_tiers * self.n_bands * 1
            + self.n_tiers * self.n_bands * 2
            + self.n_tiers * self.n_bands * 1
            + (int(self.tier_scale_lut.nbytes) if self.tier_scale_lut is not None else 0)
            + (int(self.tier_band_gains.nbytes) if self.tier_band_gains is not None else 0)
            + (int(self.global_mean.nbytes) if self.global_mean is not None else 0)
            + (128 if self.rot_signs is not None else 0)
            + self.vocab_size
        )
        layer1_bytes = int(self.layer1_payload.nbytes)
        dag_bytes = int(self.dag_child_ids.size) * _DAG_REC_STRUCT.size if self.has_dag else 0
        res_bytes = (
            _RES_HDR_STRUCT.size
            + int(self.res_row_ids.nbytes)
            + int(self.res_band_masks.nbytes)
            + int(self.res_row_offsets.nbytes)
            + int(self.res_payload.nbytes)
            if self.has_residual_layer
            else 0
        )
        eos_bytes = (self.hidden_dim * 4 if self.eos_row is not None else 0) + (
            4 if self.eos_bias is not None else 0
        )
        # Exact serialized byte count including 8-byte section alignments
        off = _align8(TSV5_HEADER_BYTES)
        off = _align8(off + meta_bytes)
        off = _align8(off + layer1_bytes)
        if dag_bytes:
            off = _align8(off + dag_bytes)
        if res_bytes:
            off = _align8(off + res_bytes)
        if eos_bytes:
            off = off + eos_bytes
        return {
            "header_bytes": TSV5_HEADER_BYTES,
            "meta_bytes": meta_bytes,
            "layer1_bytes": layer1_bytes,
            "dag_bytes": dag_bytes,
            "residual_bytes": res_bytes,
            "eos_bytes": eos_bytes,
            "total_bytes": off,
            "dense_fp32_bytes": self.vocab_size * self.hidden_dim * 4,
            "dense_fp16_bytes": self.vocab_size * self.hidden_dim * 2,
        }

    def memory_bytes(self) -> int:
        return self.size_breakdown()["total_bytes"]

    def effective_bpw(self) -> float:
        return (8.0 * float(self.memory_bytes())) / float(self.vocab_size * self.hidden_dim)

    # -----------------------------------------------------------------------
    # Binary Serialization / Deserialization (`TSV5` v1 with Dual CRC32C)
    # -----------------------------------------------------------------------
    def to_bytes(self) -> bytes:
        flags = 0
        if self.tier_scale_lut is not None:
            flags |= TSV5_FLAG_TIER_SCALE_LUT
        if self.tier_band_gains is not None:
            flags |= TSV5_FLAG_TIER_BAND_GAINS
        if self.global_mean is not None:
            flags |= TSV5_FLAG_GLOBAL_MEAN
        if self.rot_signs is not None:
            flags |= TSV5_FLAG_CUSTOM_ROT_SIGNS

        # Build Section 1: Metadata
        meta_parts: list[bytes] = [
            np.asarray(self.band_widths, dtype="<u2").tobytes(),
            self.tier_band_planes.astype(np.uint8).tobytes(),
            self.tier_band_group_size.astype("<u2").tobytes(),
            self.tier_band_scale_bits.astype(np.uint8).tobytes(),
        ]
        if self.tier_scale_lut is not None:
            dt = "<f2" if self.scale_lut_dtype == TSV5_LUT_DTYPE_FP16 else "<f4"
            meta_parts.append(self.tier_scale_lut.astype(dt).tobytes())
        if self.tier_band_gains is not None:
            meta_parts.append(self.tier_band_gains.astype("<f2").tobytes())
        if self.global_mean is not None:
            meta_parts.append(self.global_mean.astype("<f2").tobytes())
        if self.rot_signs is not None:
            meta_parts.append(self.rot_signs.astype(np.int8).tobytes())
        meta_parts.append(self.row_tier.astype(np.uint8).tobytes())
        sec1 = b"".join(meta_parts)

        # Section 2: Layer 1 payload
        sec2 = self.layer1_payload.tobytes()

        # Section 3: DAG table
        if self.has_dag:
            dag_dtype = np.dtype(
                [
                    ("child", "<u4"),
                    ("left", "<u4"),
                    ("right", "<u4"),
                    ("al", "<u2"),
                    ("ar", "<u2"),
                ]
            )
            dag_rec = np.empty(self.dag_child_ids.size, dtype=dag_dtype)
            dag_rec["child"] = self.dag_child_ids
            dag_rec["left"] = self.dag_left_ids
            dag_rec["right"] = self.dag_right_ids
            dag_rec["al"] = self.dag_alpha_left.astype("<f2").view("<u2")
            dag_rec["ar"] = self.dag_alpha_right.astype("<f2").view("<u2")
            sec3 = dag_rec.tobytes()
        else:
            sec3 = b""

        # Section 4: Decoupled 2nd residual layer
        if self.has_residual_layer:
            res_hdr = _RES_HDR_STRUCT.pack(
                int(self.res_row_ids.size),
                int(self.res_planes),
                int(self.res_packing),
                int(self.res_group_size),
                int(self.res_payload.size),
            )
            sec4 = b"".join(
                [
                    res_hdr,
                    self.res_row_ids.astype("<u4").tobytes(),
                    self.res_band_masks.astype("<u4").tobytes(),
                    self.res_row_offsets.astype("<u4").tobytes(),
                    self.res_payload.tobytes(),
                ]
            )
        else:
            sec4 = b""

        # Section 5: Optional FP32 EOS row & bias
        eos_parts: list[bytes] = []
        if self.eos_row is not None:
            eos_parts.append(self.eos_row.detach().cpu().numpy().astype("<f4").tobytes())
        if self.eos_bias is not None:
            eos_parts.append(struct.pack("<f", float(self.eos_bias)))
        sec5 = b"".join(eos_parts)

        # Assemble body with 8-byte alignment between sections
        body = bytearray()
        meta_offset = TSV5_HEADER_BYTES
        body.extend(sec1)
        pad1 = _align8(len(body)) - len(body)
        if pad1:
            body.extend(b"\x00" * pad1)

        layer1_offset = TSV5_HEADER_BYTES + len(body)
        body.extend(sec2)

        dag_offset = 0
        if self.has_dag:
            pad = _align8(len(body)) - len(body)
            if pad:
                body.extend(b"\x00" * pad)
            dag_offset = TSV5_HEADER_BYTES + len(body)
            body.extend(sec3)

        residual_offset = 0
        if self.has_residual_layer:
            pad = _align8(len(body)) - len(body)
            if pad:
                body.extend(b"\x00" * pad)
            residual_offset = TSV5_HEADER_BYTES + len(body)
            body.extend(sec4)

        eos_offset = 0
        if sec5:
            pad = _align8(len(body)) - len(body)
            if pad:
                body.extend(b"\x00" * pad)
            eos_offset = TSV5_HEADER_BYTES + len(body)
            body.extend(sec5)

        total_file_bytes = TSV5_HEADER_BYTES + len(body)
        payload_crc = crc32c(body)

        # Pack header with crc32c=0 first, compute header CRC over bytes [0..116)
        hdr_tmp = _HEADER_STRUCT.pack(
            TSV5_MAGIC,
            TSV5_VERSION,
            TSV5_HEADER_BYTES,
            self.vocab_size,
            self.hidden_dim,
            self.n_bands,
            self.n_tiers,
            self.eos_token_id,
            1 if self.eos_row is not None else 0,
            1 if self.eos_bias is not None else 0,
            1 if self.has_dag else 0,
            1 if self.has_residual_layer else 0,
            int(self.packing),
            int(self.rotation),
            int(self.scale_lut_dtype),
            int(flags),
            int(self.scale_lut_entries),
            int(self.max_planes),
            float(self.scale_log_base),
            float(self.scale_min),
            float(self.scale_step),
            int(meta_offset),
            int(layer1_offset),
            int(dag_offset),
            int(residual_offset),
            int(eos_offset),
            int(total_file_bytes),
            int(self.dag_child_ids.size),
            int(self.res_row_ids.size),
            int(payload_crc),
            0,  # placeholder for crc32c
            0,  # reserved
        )
        hdr_crc = crc32c(hdr_tmp[:_HEADER_CRC_OFFSET])
        hdr = hdr_tmp[:_HEADER_CRC_OFFSET] + struct.pack("<IQ", hdr_crc, 0)
        return hdr + bytes(body)

    def save_tsv5(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())
        return p

    @classmethod
    def from_bytes(cls, data: bytes | bytearray | memoryview, *, verify_crc: bool = True) -> "PackedV5WordTable":
        mv = memoryview(data)
        if len(mv) < TSV5_HEADER_BYTES:
            raise ValueError(f"TSV5 buffer too short: {len(mv)} < {TSV5_HEADER_BYTES}")

        fields = _HEADER_STRUCT.unpack_from(mv, 0)
        (
            magic,
            version,
            header_bytes,
            vocab_size,
            hidden_dim,
            n_bands,
            n_tiers,
            eos_token_id,
            has_eos_row,
            has_eos_bias,
            has_dag,
            has_residual_layer,
            packing,
            rotation,
            scale_lut_dtype,
            flags,
            scale_lut_entries,
            max_planes,
            scale_log_base,
            scale_min,
            scale_step,
            meta_offset,
            layer1_offset,
            dag_offset,
            residual_offset,
            eos_offset,
            total_file_bytes,
            n_dag_edges,
            n_residual_rows,
            payload_crc,
            hdr_crc,
            reserved,
        ) = fields

        if magic != TSV5_MAGIC:
            raise ValueError(f"Bad TSV5 magic: {magic!r} != {TSV5_MAGIC!r}")
        if version != TSV5_VERSION:
            raise ValueError(f"Unsupported TSV5 version: {version}")
        if header_bytes != TSV5_HEADER_BYTES:
            raise ValueError(f"Unexpected TSV5 header_bytes: {header_bytes}")
        if total_file_bytes != len(mv):
            raise ValueError(f"TSV5 file size mismatch: header says {total_file_bytes}, got {len(mv)}")
        if reserved != 0:
            raise ValueError(f"Non-zero reserved field in TSV5 header: {reserved}")

        if verify_crc:
            got_hdr_crc = crc32c(mv[:_HEADER_CRC_OFFSET])
            if got_hdr_crc != hdr_crc:
                raise ValueError(f"TSV5 header CRC32C mismatch: got 0x{got_hdr_crc:08x}, expected 0x{hdr_crc:08x}")
            got_payload_crc = crc32c(mv[header_bytes:total_file_bytes])
            if got_payload_crc != payload_crc:
                raise ValueError(
                    f"TSV5 payload CRC32C mismatch: got 0x{got_payload_crc:08x}, expected 0x{payload_crc:08x}"
                )

        # Parse Section 1: Metadata
        pos = meta_offset
        band_widths = np.frombuffer(mv, dtype="<u2", count=n_bands, offset=pos).copy()
        pos += n_bands * 2
        tier_band_planes = np.frombuffer(mv, dtype=np.uint8, count=n_tiers * n_bands, offset=pos).reshape(
            n_tiers, n_bands
        ).copy()
        pos += n_tiers * n_bands
        tier_band_group_size = np.frombuffer(mv, dtype="<u2", count=n_tiers * n_bands, offset=pos).reshape(
            n_tiers, n_bands
        ).copy()
        pos += n_tiers * n_bands * 2
        tier_band_scale_bits = np.frombuffer(mv, dtype=np.uint8, count=n_tiers * n_bands, offset=pos).reshape(
            n_tiers, n_bands
        ).copy()
        pos += n_tiers * n_bands

        tier_scale_lut = None
        if flags & TSV5_FLAG_TIER_SCALE_LUT:
            if scale_lut_dtype == TSV5_LUT_DTYPE_FP16:
                dt = "<f2"
                esz = 2
            elif scale_lut_dtype == TSV5_LUT_DTYPE_FP32:
                dt = "<f4"
                esz = 4
            else:
                raise ValueError(f"Invalid scale_lut_dtype={scale_lut_dtype}")
            tier_scale_lut = np.frombuffer(
                mv, dtype=dt, count=n_tiers * scale_lut_entries, offset=pos
            ).reshape(n_tiers, scale_lut_entries).copy()
            pos += n_tiers * scale_lut_entries * esz

        tier_band_gains = None
        if flags & TSV5_FLAG_TIER_BAND_GAINS:
            tier_band_gains = np.frombuffer(
                mv, dtype="<f2", count=n_tiers * n_bands, offset=pos
            ).reshape(n_tiers, n_bands).copy()
            pos += n_tiers * n_bands * 2

        global_mean = None
        if flags & TSV5_FLAG_GLOBAL_MEAN:
            global_mean = np.frombuffer(mv, dtype="<f2", count=hidden_dim, offset=pos).copy()
            pos += hidden_dim * 2

        rot_signs = None
        if flags & TSV5_FLAG_CUSTOM_ROT_SIGNS:
            rot_signs = np.frombuffer(mv, dtype=np.int8, count=128, offset=pos).copy()
            pos += 128

        row_tier = np.frombuffer(mv, dtype=np.uint8, count=vocab_size, offset=pos).copy()
        pos += vocab_size

        # Determine Layer 1 length deterministically from tier metadata
        band_pb = [packed_band_bytes(int(w), packing) for w in band_widths]
        tier_rb = np.zeros(256, dtype=np.int64)
        for t in range(n_tiers):
            boff = 0
            for b in range(n_bands):
                p = int(tier_band_planes[t, b])
                if p > 0:
                    gs = int(tier_band_group_size[t, b])
                    boff += (int(band_widths[b]) // gs) + p * band_pb[b]
            tier_rb[t] = boff
        l1_bytes = int(tier_rb[row_tier].sum())
        layer1_payload = np.frombuffer(mv, dtype=np.uint8, count=l1_bytes, offset=layer1_offset).copy()

        # Section 3: DAG
        dag_child_ids = dag_left_ids = dag_right_ids = dag_alpha_left = dag_alpha_right = None
        if has_dag:
            if dag_offset == 0:
                raise ValueError("has_dag=1 but dag_offset=0")
            dag_dtype = np.dtype(
                [("child", "<u4"), ("left", "<u4"), ("right", "<u4"), ("al", "<u2"), ("ar", "<u2")]
            )
            dag_rec = np.frombuffer(mv, dtype=dag_dtype, count=n_dag_edges, offset=dag_offset)
            dag_child_ids = dag_rec["child"].copy()
            dag_left_ids = dag_rec["left"].copy()
            dag_right_ids = dag_rec["right"].copy()
            dag_alpha_left = dag_rec["al"].copy().view("<f2")
            dag_alpha_right = dag_rec["ar"].copy().view("<f2")

        # Section 4: Residual Layer 2
        res_planes = 0
        res_packing = Packing.PTQ1_0
        res_group_size = 0
        res_row_ids = res_band_masks = res_row_offsets = res_payload = None
        if has_residual_layer:
            if residual_offset == 0:
                raise ValueError("has_residual_layer=1 but residual_offset=0")
            r_n, res_planes, r_pack, res_group_size, r_pbytes = _RES_HDR_STRUCT.unpack_from(mv, residual_offset)
            if r_n != n_residual_rows:
                raise ValueError(f"Residual row count mismatch: header={n_residual_rows}, subhdr={r_n}")
            res_packing = Packing(r_pack)
            rpos = residual_offset + _RES_HDR_STRUCT.size
            res_row_ids = np.frombuffer(mv, dtype="<u4", count=r_n, offset=rpos).copy()
            rpos += r_n * 4
            res_band_masks = np.frombuffer(mv, dtype="<u4", count=r_n, offset=rpos).copy()
            rpos += r_n * 4
            res_row_offsets = np.frombuffer(mv, dtype="<u4", count=r_n + 1, offset=rpos).copy()
            rpos += (r_n + 1) * 4
            res_payload = np.frombuffer(mv, dtype=np.uint8, count=r_pbytes, offset=rpos).copy()

        # Section 5: EOS row & bias
        eos_row = None
        eos_bias = None
        if has_eos_row or has_eos_bias:
            if eos_offset == 0:
                raise ValueError("EOS section flagged present but eos_offset=0")
            epos = eos_offset
            if has_eos_row:
                eos_row = torch.from_numpy(
                    np.frombuffer(mv, dtype="<f4", count=hidden_dim, offset=epos).astype(np.float32, copy=True)
                )
                epos += hidden_dim * 4
            if has_eos_bias:
                eos_bias = float(struct.unpack_from("<f", mv, epos)[0])

        obj = cls(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            band_widths=band_widths.tolist(),
            n_tiers=n_tiers,
            tier_band_planes=tier_band_planes,
            tier_band_group_size=tier_band_group_size,
            tier_band_scale_bits=tier_band_scale_bits,
            row_tier=row_tier,
            layer1_payload=layer1_payload,
            packing=packing,
            rotation=rotation,
            eos_token_id=eos_token_id,
            scale_log_base=scale_log_base,
            scale_min=scale_min,
            scale_step=scale_step,
            tier_scale_lut=tier_scale_lut,
            scale_lut_dtype=scale_lut_dtype,
            tier_band_gains=tier_band_gains,
            global_mean=global_mean,
            rot_signs=rot_signs,
            dag_child_ids=dag_child_ids,
            dag_left_ids=dag_left_ids,
            dag_right_ids=dag_right_ids,
            dag_alpha_left=dag_alpha_left,
            dag_alpha_right=dag_alpha_right,
            res_planes=res_planes,
            res_packing=res_packing,
            res_group_size=res_group_size,
            res_row_ids=res_row_ids,
            res_band_masks=res_band_masks,
            res_row_offsets=res_row_offsets,
            res_payload=res_payload,
            eos_row=eos_row,
            eos_bias=eos_bias,
        )
        if obj.max_planes != max_planes:
            raise ValueError(f"max_planes mismatch: header={max_planes}, metadata={obj.max_planes}")
        return obj

    @classmethod
    def load_tsv5(cls, path: str | Path, *, verify_crc: bool = True) -> "PackedV5WordTable":
        return cls.from_bytes(Path(path).read_bytes(), verify_crc=verify_crc)

    # -----------------------------------------------------------------------
    # Vectorized Layer 1 & Layer 2 Row Decoders
    # -----------------------------------------------------------------------
    def _decode_layer1_rows_np(self, row_ids_np: np.ndarray) -> np.ndarray:
        """Vectorized Layer 1 decode for an arbitrary 1D int64 array of row IDs -> [N, D] fp32."""
        n = int(row_ids_np.size)
        out = np.zeros((n, self.hidden_dim), dtype=np.float32)
        if n == 0:
            return out

        tiers = self.row_tier[row_ids_np]
        active_tiers = np.unique(tiers)
        l1 = self.layer1_payload
        offsets = self.row_offsets
        packing = self.packing

        for t_u8 in active_tiers:
            t = int(t_u8)
            if t == TSV5_UNUSED_TIER:
                continue  # identically zero
            pos = np.nonzero(tiers == t)[0]
            r_sub = row_ids_np[pos]
            rb = int(self._tier_row_bytes[t])
            if rb > 0:
                # Vectorized gather of packed bytes for all rows in tier t: [n_t, rb]
                starts = offsets[r_sub]
                idx2d = starts[:, None] + np.arange(rb, dtype=np.int64)[None, :]
                raw = l1[idx2d]

                lut_t = self._scale_lut_f32[t]
                gains_t = self._gains_f32[t]
                for b, boff, ng, gs, n_planes, pb in self._tier_band_layout[t]:
                    c0, c1 = self.band_ranges[b]
                    w = c1 - c0
                    s_idx = raw[:, boff : boff + ng]
                    scales = lut_t[s_idx] * gains_t[b]  # [n_t, ng] fp32

                    p_off = boff + ng
                    q_acc = unpack_trits_np(raw[:, p_off : p_off + pb], w, packing).astype(np.float32)
                    mult = 3.0
                    for k in range(1, n_planes):
                        pk_off = p_off + k * pb
                        q_acc += unpack_trits_np(raw[:, pk_off : pk_off + pb], w, packing).astype(np.float32) * mult
                        mult *= 3.0

                    if ng == 1:
                        out[pos, c0:c1] = q_acc * scales
                    else:
                        out[pos, c0:c1] = (q_acc.reshape(pos.size, ng, gs) * scales[:, :, None]).reshape(pos.size, w)

            if self._global_mean_f32 is not None:
                out[pos] += self._global_mean_f32

        return out

    def _apply_residual_inplace_np(self, row_ids_np: np.ndarray, out_np: np.ndarray) -> None:
        """Vectorized sparse decoupled Layer 2 residual E_q^(2) addition grouped by band_mask."""
        if not self.has_residual_layer or row_ids_np.size == 0:
            return
        res_idx = self._res_row_to_idx[row_ids_np]
        hits = np.nonzero(res_idx >= 0)[0]
        if hits.size == 0:
            return

        hit_ri = res_idx[hits]
        hit_masks = self.res_band_masks[hit_ri]
        payload = self.res_payload
        packing = self.res_packing
        n_planes = self.res_planes

        for mask_u32 in np.unique(hit_masks):
            mask = int(mask_u32)
            if mask == 0:
                continue
            sub_pos = np.nonzero(hit_masks == mask_u32)[0]
            local_rows = hits[sub_pos]
            ri_sub = hit_ri[sub_pos]
            starts = self.res_row_offsets[ri_sub].astype(np.int64)
            r0 = int(ri_sub[0])
            row_len = int(self.res_row_offsets[r0 + 1] - self.res_row_offsets[r0])
            idx2d = starts[:, None] + np.arange(row_len, dtype=np.int64)[None, :]
            raw = payload[idx2d]
            n_m = local_rows.size
            cur = 0
            for b in range(self.n_bands):
                if not ((mask >> b) & 1):
                    continue
                c0, c1 = self.band_ranges[b]
                w = c1 - c0
                gs = self._res_band_gs(b)
                ng = w // gs
                pb = int(self._res_band_plane_bytes[b])
                scales = np.ascontiguousarray(raw[:, cur : cur + ng * 2]).view("<f2").astype(np.float32)
                cur += ng * 2

                q_acc = unpack_trits_np(raw[:, cur : cur + pb], w, packing).astype(np.float32)
                cur += pb
                mult = 3.0
                for _ in range(1, n_planes):
                    q_acc += unpack_trits_np(raw[:, cur : cur + pb], w, packing).astype(np.float32) * mult
                    cur += pb
                    mult *= 3.0

                if ng == 1:
                    out_np[local_rows, c0:c1] += q_acc * scales
                else:
                    out_np[local_rows, c0:c1] += (q_acc.reshape(n_m, ng, gs) * scales[:, :, None]).reshape(n_m, w)

    def _resolve_dag_subset_np(
        self,
        req_unique_np: np.ndarray,
        parent_cache: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Decode Layer 1 + BPE-DAG for req_unique_np with ZERO full-table materialization.

        Resolves ONLY req_unique_np and their transitive hot-parent DAG ancestors in
        strictly ascending tier order (exact same fp32 order/parenthesization as
        reconstruct_dense(), guaranteeing bit-exact parity).
        """
        if not self.has_dag:
            return self._decode_layer1_rows_np(req_unique_np)

        dag_map = self._dag_row_to_edge
        # Fast vectorized path when parent_cache=(p_to_idx, p_buf) holds all chunk parents
        if parent_cache is not None:
            p_to_idx, p_buf = parent_cache
            l1 = self._decode_layer1_rows_np(req_unique_np)
            edges = dag_map[req_unique_np]
            has_e = np.nonzero(edges >= 0)[0]
            if has_e.size > 0:
                e_sub = edges[has_e]
                p_l = p_to_idx[self.dag_left_ids[e_sub]]
                p_r = p_to_idx[self.dag_right_ids[e_sub]]
                if bool((p_l >= 0).all()) and bool((p_r >= 0).all()):
                    al = self._dag_alpha_left_f32[e_sub][:, None]
                    ar = self._dag_alpha_right_f32[e_sub][:, None]
                    l1[has_e] = l1[has_e] + (al * p_buf[p_l] + ar * p_buf[p_r])
                    return l1

        # Collect transitive hot-parent ancestor closure (fast set BFS for tiny batches,
        # vectorized bitmap BFS for large batches)
        if req_unique_np.size <= 64:
            needed_set: set[int] = set(int(x) for x in req_unique_np.tolist())
            frontier = [r for r in needed_set if int(dag_map[r]) >= 0]
            while frontier:
                next_f: list[int] = []
                for r in frontier:
                    ei = int(dag_map[r])
                    lp = int(self.dag_left_ids[ei])
                    rp = int(self.dag_right_ids[ei])
                    if lp not in needed_set:
                        needed_set.add(lp)
                        if int(dag_map[lp]) >= 0:
                            next_f.append(lp)
                    if rp not in needed_set:
                        needed_set.add(rp)
                        if int(dag_map[rp]) >= 0:
                            next_f.append(rp)
                frontier = next_f
            all_ids = np.array(sorted(needed_set), dtype=np.int64)
        else:
            needed_mask = np.zeros(self.vocab_size, dtype=bool)
            needed_mask[req_unique_np] = True
            has_dag_mask = dag_map >= 0
            frontier_mask = needed_mask & has_dag_mask
            while bool(frontier_mask.any()):
                f_edges = dag_map[frontier_mask]
                new_p = np.zeros(self.vocab_size, dtype=bool)
                new_p[self.dag_left_ids[f_edges]] = True
                new_p[self.dag_right_ids[f_edges]] = True
                new_p &= ~needed_mask
                needed_mask |= new_p
                frontier_mask = new_p & has_dag_mask
            all_ids = np.nonzero(needed_mask)[0].astype(np.int64)

        buf = self._decode_layer1_rows_np(all_ids)
        all_edges = dag_map[all_ids]
        dag_locs = np.nonzero(all_edges >= 0)[0]
        if dag_locs.size > 0:
            # Map vocab_id -> local index in `all_ids` (all_ids is sorted ascending -> searchsorted)
            dag_tiers = self.row_tier[all_ids[dag_locs]]
            for t_u8 in np.unique(dag_tiers):
                sub_locs = dag_locs[dag_tiers == t_u8]
                e_sub = all_edges[sub_locs]
                lp_locs = np.searchsorted(all_ids, self.dag_left_ids[e_sub])
                rp_locs = np.searchsorted(all_ids, self.dag_right_ids[e_sub])
                al = self._dag_alpha_left_f32[e_sub][:, None]
                ar = self._dag_alpha_right_f32[e_sub][:, None]
                buf[sub_locs] = buf[sub_locs] + (al * buf[lp_locs] + ar * buf[rp_locs])

        req_locs = np.searchsorted(all_ids, req_unique_np)
        return buf[req_locs]

    # -----------------------------------------------------------------------
    # Public Decode-on-Gather, Embed, Reconstruct Dense, and Streaming Logits
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def decode_rows(
        self,
        row_ids: torch.Tensor | np.ndarray | Sequence[int],
        *,
        apply_eos_row: bool = True,
        unrotate: bool = True,
        device: torch.device | str | None = None,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Decode-on-gather for arbitrary row_ids -> Tensor[len(row_ids), D].

        Resolves ONLY the requested rows and their bounded-depth hot BPE-DAG ancestors,
        adds sparse Layer 2 residual, optionally unrotates, and applies eos.row override.
        Bit-exact against reconstruct_dense()[row_ids].
        """
        if isinstance(row_ids, torch.Tensor):
            target_dev = row_ids.device if device is None else torch.device(device)
            ids_np = row_ids.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
        else:
            target_dev = torch.device("cpu") if device is None else torch.device(device)
            ids_np = np.asarray(row_ids, dtype=np.int64).reshape(-1)

        if ids_np.size == 0:
            return torch.empty((0, self.hidden_dim), dtype=out_dtype, device=target_dev)
        if int(ids_np.min()) < 0 or int(ids_np.max()) >= self.vocab_size:
            raise ValueError(f"row_ids out of range [0, {self.vocab_size})")

        uniq_ids, inv = np.unique(ids_np, return_inverse=True)
        uniq_np = self._resolve_dag_subset_np(uniq_ids)
        self._apply_residual_inplace_np(uniq_ids, uniq_np)

        uniq_t = torch.from_numpy(uniq_np).to(device=target_dev, dtype=torch.float32)
        if unrotate and self.rotation != Rotation.NONE:
            uniq_t = rotate_h128(uniq_t, self.rotation, inverse=True, signs=self.rot_signs, use_fwht=True)

        if apply_eos_row and self.eos_row is not None:
            eos_hits = np.nonzero(uniq_ids == self.eos_token_id)[0]
            if eos_hits.size > 0:
                uniq_t[int(eos_hits[0])] = self.eos_row.to(device=target_dev, dtype=torch.float32)

        inv_t = torch.from_numpy(inv.astype(np.int64, copy=False)).to(device=target_dev)
        return uniq_t.index_select(0, inv_t).to(out_dtype)

    @torch.no_grad()
    def embed(
        self,
        token_ids: torch.Tensor,
        *,
        override_embed_eos: bool = True,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Zero full-table materialization embedding lookup using decode_rows on unique IDs."""
        orig_shape = token_ids.shape
        if token_ids.numel() == 0:
            return torch.empty((*orig_shape, self.hidden_dim), dtype=out_dtype, device=token_ids.device)
        flat = token_ids.reshape(-1)
        rows = self.decode_rows(
            flat,
            apply_eos_row=override_embed_eos,
            unrotate=True,
            device=token_ids.device,
            out_dtype=out_dtype,
        )
        return rows.reshape(*orig_shape, self.hidden_dim)

    @torch.no_grad()
    def reconstruct_dense(
        self,
        *,
        apply_eos_row: bool = True,
        unrotate: bool = True,
        device: torch.device | str = "cpu",
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Full dense [V, D] reconstruction for parity verification."""
        target_dev = torch.device(device)
        all_ids = np.arange(self.vocab_size, dtype=np.int64)
        E_np = self._decode_layer1_rows_np(all_ids)

        if self.has_dag:
            for t in range(self.n_tiers):
                e_idxs = self._dag_edges_by_tier[t]
                if e_idxs.size == 0:
                    continue
                c_ids = self.dag_child_ids[e_idxs]
                l_ids = self.dag_left_ids[e_idxs]
                r_ids = self.dag_right_ids[e_idxs]
                al = self._dag_alpha_left_f32[e_idxs][:, None]
                ar = self._dag_alpha_right_f32[e_idxs][:, None]
                E_np[c_ids] = E_np[c_ids] + (al * E_np[l_ids] + ar * E_np[r_ids])

        self._apply_residual_inplace_np(all_ids, E_np)

        E_t = torch.from_numpy(E_np).to(device=target_dev, dtype=torch.float32)
        if unrotate and self.rotation != Rotation.NONE:
            E_t = rotate_h128(E_t, self.rotation, inverse=True, signs=self.rot_signs, use_fwht=True)

        if apply_eos_row and self.eos_row is not None:
            E_t[self.eos_token_id] = self.eos_row.to(device=target_dev, dtype=torch.float32)

        return E_t.to(out_dtype)

    def _build_small_dag_parent_cache(self, max_cached_rows: int) -> tuple[np.ndarray, np.ndarray] | None:
        """If the total DAG parent set is bounded (<= max_cached_rows), pre-decode ONLY those
        hot parents once into a compact (P, D) array + int32 lookup table so streaming logits
        never redundantly re-decodes them across chunks."""
        if not self.has_dag:
            return None
        parents = np.unique(np.concatenate([self.dag_left_ids, self.dag_right_ids]).astype(np.int64))
        if parents.size == 0 or parents.size > max_cached_rows:
            return None
        p_vals = self._resolve_dag_subset_np(parents)
        p_to_idx = np.full(self.vocab_size, -1, dtype=np.int32)
        p_to_idx[parents] = np.arange(parents.size, dtype=np.int32)
        return p_to_idx, p_vals

    def _can_use_triton_2bit_fastpath(self, h_mm: torch.Tensor) -> bool:
        """Check if a simple uniform single-plane 2-bit table can run fused Triton logits directly."""
        if not (_HAS_TRITON and h_mm.is_cuda):
            return False
        if self.packing != Packing.TWO_BIT or self.has_dag or self.has_residual_layer:
            return False
        if self.global_mean is not None or self.n_bands != 1:
            return False
        if not bool(np.all(self.tier_band_planes == 1)):
            return False
        if bool((self.row_tier == TSV5_UNUSED_TIER).any()):
            return False
        gs0 = int(self.tier_band_group_size[0, 0])
        return bool(np.all(self.tier_band_group_size == gs0)) and (gs0 % 16 == 0)

    @torch.no_grad()
    def logits(
        self,
        hidden: torch.Tensor,
        *,
        vocab_chunk_size: int = 8192,
        eos_token_id: int | None = None,
        approx_mode: int = 0,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Streaming/chunked tied-head logits without ever materializing full [V, D] table.

        - Default (`approx_mode=0`): exact fp32 accumulation.
        - Opt-in (`approx_mode=1`): per-token int8 activation quantization.
        - When `rotation != NONE`, rotates `hidden` ONCE and runs chunk matmuls in rotated space.
        - Applies exact unrotated fp32 `eos.row` dot product + `eos.bias` on `eos_token_id`.
        """
        if hidden.shape[-1] != self.hidden_dim:
            raise ValueError(f"Expected hidden last dim {self.hidden_dim}, got {hidden.shape[-1]}")
        if vocab_chunk_size <= 0:
            raise ValueError(f"vocab_chunk_size must be positive, got {vocab_chunk_size}")
        if approx_mode not in (0, 1):
            raise ValueError(f"approx_mode must be 0 (exact fp32) or 1 (opt-in int8 act), got {approx_mode}")

        eos_id = self.eos_token_id if eos_token_id is None else int(eos_token_id)
        lead_shape = hidden.shape[:-1]
        dev = hidden.device
        h_orig = hidden.to(torch.float32).reshape(-1, self.hidden_dim).contiguous()
        n_tok = int(h_orig.shape[0])
        if n_tok == 0:
            return torch.empty((*lead_shape, self.vocab_size), dtype=out_dtype, device=dev)

        # Rotate activations ONCE per call if table is stored in rotated basis
        if self.rotation != Rotation.NONE:
            h_mm = rotate_h128(h_orig, self.rotation, inverse=False, signs=self.rot_signs).contiguous()
        else:
            h_mm = h_orig

        out = torch.empty((n_tok, self.vocab_size), dtype=torch.float32, device=dev)

        # Optional CUDA Triton fused 2-bit fast path when applicable
        if approx_mode == 0 and self._can_use_triton_2bit_fastpath(h_mm):
            gs = int(self.tier_band_group_size[0, 0])
            ng = self.hidden_dim // gs
            pb = int(self._band_plane_bytes[0])
            rb = ng + pb
            for v0 in range(0, self.vocab_size, vocab_chunk_size):
                v1 = min(v0 + vocab_chunk_size, self.vocab_size)
                m = v1 - v0
                raw_chunk = self.layer1_payload[v0 * rb : v1 * rb].reshape(m, rb)
                tiers_c = self.row_tier[v0:v1]
                s_idx = raw_chunk[:, :ng]
                scales_np = self._scale_lut_f32[tiers_c[:, None], s_idx] * self._gains_f32[tiers_c, 0][:, None]
                packed_t = torch.from_numpy(np.ascontiguousarray(raw_chunk[:, ng:])).to(device=dev)
                scales_t = torch.from_numpy(np.ascontiguousarray(scales_np)).to(device=dev)
                chunk_out = torch.empty((n_tok, m), dtype=torch.float32, device=dev)
                grid = (triton.cdiv(n_tok, 16), triton.cdiv(m, 64))
                _tsv5_2bit_chunk_logits_kernel[grid](
                    h_mm,
                    packed_t,
                    scales_t,
                    chunk_out,
                    n_tok,
                    m,
                    self.hidden_dim,
                    GROUP_SIZE=gs,
                    BLOCK_N=16,
                    BLOCK_M=64,
                    BLOCK_K=64,
                )
                out[:, v0:v1] = chunk_out
        else:
            # General streaming path: bounded memory O(vocab_chunk_size * D), handles all bands,
            # planes (0..max_planes), PTQ1_0 & 2-bit, BPE-DAG, sparse L2 residual, and rotations.
            parent_cache = self._build_small_dag_parent_cache(max_cached_rows=2 * vocab_chunk_size)

            if approx_mode == 1:
                h_q, h_scale = _quantize_activations_int8_optin(h_mm)
            else:
                h_q = h_mm
                h_scale = None

            for v0 in range(0, self.vocab_size, vocab_chunk_size):
                v1 = min(v0 + vocab_chunk_size, self.vocab_size)
                chunk_ids = np.arange(v0, v1, dtype=np.int64)
                chunk_np = self._resolve_dag_subset_np(chunk_ids, parent_cache=parent_cache)
                self._apply_residual_inplace_np(chunk_ids, chunk_np)
                chunk_t = torch.from_numpy(chunk_np).to(device=dev, dtype=torch.float32)
                if approx_mode == 1:
                    out[:, v0:v1] = torch.matmul(h_q, chunk_t.T) * h_scale
                else:
                    out[:, v0:v1] = torch.matmul(h_mm, chunk_t.T)

        # Exact unrotated fp32 eos.row dot product & eos.bias overlay on eos_id
        if self.eos_row is not None and 0 <= eos_id < self.vocab_size:
            out[:, eos_id] = torch.matmul(h_orig, self.eos_row.to(device=dev, dtype=torch.float32))
        if self.eos_bias is not None and 0 <= eos_id < self.vocab_size:
            out[:, eos_id] = out[:, eos_id] + self.eos_bias

        return out.reshape(*lead_shape, self.vocab_size).to(out_dtype)


# ---------------------------------------------------------------------------
# High-Level Pack / Save / Load Helpers
# ---------------------------------------------------------------------------
def pack_tsv5(
    *,
    vocab_size: int,
    hidden_dim: int,
    row_tier: np.ndarray,
    tier_band_planes: np.ndarray,
    tier_band_group_size: np.ndarray,
    tier_band_scale_bits: np.ndarray,
    layer1_q_int: np.ndarray,
    layer1_scale_indices: list[list[np.ndarray]] | dict[tuple[int, int], np.ndarray],
    band_widths: Sequence[int] | None = None,
    packing: Packing | int = Packing.PTQ1_0,
    rotation: Rotation | str | int = Rotation.NONE,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
    scale_log_base: float = math.e,
    scale_min: float = -8.0,
    scale_step: float = 0.0625,
    tier_scale_lut: np.ndarray | None = None,
    scale_lut_dtype: int = TSV5_LUT_DTYPE_FP16,
    tier_band_gains: np.ndarray | None = None,
    global_mean: np.ndarray | None = None,
    rot_signs: np.ndarray | None = None,
    dag_edges: Sequence[tuple[int, int, int, float, float]] | None = None,
    residual_entries: Sequence[tuple[int, int, dict[int, tuple[np.ndarray, np.ndarray]]]] | None = None,
    res_planes: int = 1,
    res_packing: Packing | int | None = None,
    res_group_size: int = 0,
    eos_row: torch.Tensor | np.ndarray | None = None,
    eos_bias: float | torch.Tensor | None = None,
) -> PackedV5WordTable:
    """Pack structured v5 components into a byte-exact PackedV5WordTable (`TSV5` v1).

    Parameters:
      layer1_q_int: int16/int32/int64 array [V, D] holding integer balanced-ternary lattice
        coordinates q in [-(3^p - 1)//2 .. +(3^p - 1)//2] for active (row, band) cells.
      layer1_scale_indices: either a dict mapping (tier_id, band_idx) -> uint8[n_rows_in_tier, n_groups]
        (ordered by ascending row_id within tier) OR a full [V, n_bands] / list-of-bands uint8 structure.
        For convenience, if a dict {(t, b): arr} is passed, arr has rows matching `np.nonzero(row_tier == t)[0]`.
        If a list of length `n_bands` is passed where element `b` is uint8[V, n_groups_b] (when group count
        is uniform per band), rows are sliced automatically!
      dag_edges: optional sequence of (child_id, left_parent_id, right_parent_id, alpha_left, alpha_right).
        Automatically sorted by ascending child_id and checked for strict tier acyclicity.
      residual_entries: optional sequence of `(row_id, band_mask, {band_idx: (q_int_1d, scales_f16_1d)})`.
        Automatically sorted by ascending row_id and packed into sparse CSR Section 4.
    """
    if band_widths is None:
        if hidden_dim == 896:
            band_widths = DEFAULT_BANDS_896
        else:
            raise ValueError("band_widths must be provided when hidden_dim != 896")
    bw = tuple(int(w) for w in band_widths)
    n_bands = len(bw)
    tier_band_planes = np.ascontiguousarray(tier_band_planes, dtype=np.uint8)
    tier_band_group_size = np.ascontiguousarray(tier_band_group_size, dtype=np.uint16)
    tier_band_scale_bits = np.ascontiguousarray(tier_band_scale_bits, dtype=np.uint8)
    n_tiers = int(tier_band_planes.shape[0])
    row_tier_u8 = np.ascontiguousarray(row_tier, dtype=np.uint8)
    pack_enum = Packing(int(packing))

    # Band ranges and per-band plane byte sizes
    band_ranges: list[tuple[int, int]] = []
    c = 0
    for w in bw:
        band_ranges.append((c, c + w))
        c += w
    band_pb = [packed_band_bytes(w, pack_enum) for w in bw]

    # Compute deterministic tier row byte strides and vocab-order offsets
    tier_rb = np.zeros(256, dtype=np.int64)
    for t in range(n_tiers):
        boff = 0
        for b in range(n_bands):
            p = int(tier_band_planes[t, b])
            if p > 0:
                gs = int(tier_band_group_size[t, b])
                boff += (bw[b] // gs) + p * band_pb[b]
        tier_rb[t] = boff

    row_sizes = tier_rb[row_tier_u8]
    row_offsets = np.empty(vocab_size + 1, dtype=np.int64)
    row_offsets[0] = 0
    np.cumsum(row_sizes, out=row_offsets[1:])
    l1_payload = np.zeros(int(row_offsets[-1]), dtype=np.uint8)

    # Pack Layer 1 tier by tier (vectorized!)
    q_arr = np.asarray(layer1_q_int, dtype=np.int64)
    if q_arr.shape != (vocab_size, hidden_dim):
        raise ValueError(f"layer1_q_int shape {q_arr.shape} != ({vocab_size}, {hidden_dim})")

    is_dict_scales = isinstance(layer1_scale_indices, dict)
    for t in range(n_tiers):
        rows_t = np.nonzero(row_tier_u8 == t)[0]
        if rows_t.size == 0:
            continue
        rb = int(tier_rb[t])
        if rb == 0:
            continue
        buf_t = np.empty((rows_t.size, rb), dtype=np.uint8)
        boff = 0
        for b in range(n_bands):
            p = int(tier_band_planes[t, b])
            if p == 0:
                continue
            gs = int(tier_band_group_size[t, b])
            sb = int(tier_band_scale_bits[t, b])
            w = bw[b]
            ng = w // gs
            pb = band_pb[b]
            c0, c1 = band_ranges[b]

            if is_dict_scales:
                s_idx = np.asarray(layer1_scale_indices[(t, b)], dtype=np.uint8)
            else:
                s_idx = np.asarray(layer1_scale_indices[b], dtype=np.uint8)[rows_t]
            if s_idx.ndim == 1:
                s_idx = s_idx[:, None]
            if s_idx.shape != (rows_t.size, ng):
                raise ValueError(f"Scale index shape mismatch for (t={t}, b={b}): {s_idx.shape} != ({rows_t.size}, {ng})")
            max_idx = (1 << sb) - 1
            if s_idx.size and int(s_idx.max()) > max_idx:
                raise ValueError(f"Scale index {int(s_idx.max())} exceeds scale_bits={sb} limit {max_idx}")
            buf_t[:, boff : boff + ng] = s_idx
            boff += ng

            q_sub = q_arr[rows_t, c0:c1]
            planes_i8 = encode_balanced_ternary_planes(q_sub, p)  # [p, n_t, w]
            for k in range(p):
                buf_t[:, boff : boff + pb] = pack_trits_np(planes_i8[k], pack_enum)
                boff += pb

        starts = row_offsets[rows_t]
        idx2d = starts[:, None] + np.arange(rb, dtype=np.int64)[None, :]
        l1_payload[idx2d] = buf_t

    # Pack Section 3: DAG edges sorted by ascending child_id
    dag_child_ids = dag_left_ids = dag_right_ids = dag_alpha_left = dag_alpha_right = None
    if dag_edges is not None and len(dag_edges) > 0:
        sorted_edges = sorted(dag_edges, key=lambda e: int(e[0]))
        dag_child_ids = np.array([int(e[0]) for e in sorted_edges], dtype=np.uint32)
        dag_left_ids = np.array([int(e[1]) for e in sorted_edges], dtype=np.uint32)
        dag_right_ids = np.array([int(e[2]) for e in sorted_edges], dtype=np.uint32)
        dag_alpha_left = np.array([float(e[3]) for e in sorted_edges], dtype=np.float16)
        dag_alpha_right = np.array([float(e[4]) for e in sorted_edges], dtype=np.float16)

    # Pack Section 4: Sparse CSR decoupled 2nd residual layer (vectorized by band_mask)
    r_pack_enum = pack_enum if res_packing is None else Packing(int(res_packing))
    res_row_ids = res_band_masks = res_row_offsets = res_payload = None
    eff_res_planes = 0
    if residual_entries is not None and len(residual_entries) > 0:
        eff_res_planes = int(res_planes)
        sorted_res = sorted(residual_entries, key=lambda x: int(x[0]))
        k_res = len(sorted_res)
        res_row_ids = np.array([int(x[0]) for x in sorted_res], dtype=np.uint32)
        res_band_masks = np.array([int(x[1]) for x in sorted_res], dtype=np.uint32)
        res_band_pb = [packed_band_bytes(w, r_pack_enum) for w in bw]

        # Compute exact byte length per row from its band_mask
        row_lens = np.zeros(k_res, dtype=np.int64)
        for b, w in enumerate(bw):
            gs = w if res_group_size == 0 else min(res_group_size, w)
            ng = w // gs
            b_bytes = ng * 2 + eff_res_planes * res_band_pb[b]
            row_lens += ((res_band_masks >> b) & 1).astype(np.int64) * b_bytes

        res_row_offsets = np.empty(k_res + 1, dtype=np.uint32)
        res_row_offsets[0] = 0
        np.cumsum(row_lens, out=res_row_offsets[1:])
        res_payload = np.empty(int(res_row_offsets[-1]), dtype=np.uint8)

        # Group by unique band_mask for bulk vectorized packing
        for mask_u32 in np.unique(res_band_masks):
            mask = int(mask_u32)
            if mask == 0:
                continue
            idxs = np.nonzero(res_band_masks == mask_u32)[0]
            n_m = idxs.size
            rlen = int(row_lens[idxs[0]])
            buf_m = np.empty((n_m, rlen), dtype=np.uint8)
            cur = 0
            for b, w in enumerate(bw):
                if not ((mask >> b) & 1):
                    continue
                gs = w if res_group_size == 0 else min(res_group_size, w)
                ng = w // gs
                pb = res_band_pb[b]
                s_mat = np.stack(
                    [np.asarray(sorted_res[int(i)][2][b][1], dtype="<f2").reshape(ng) for i in idxs],
                    axis=0,
                )
                buf_m[:, cur : cur + ng * 2] = np.ascontiguousarray(s_mat).view(np.uint8).reshape(n_m, ng * 2)
                cur += ng * 2
                q_mat = np.stack(
                    [np.asarray(sorted_res[int(i)][2][b][0], dtype=np.int64).reshape(w) for i in idxs],
                    axis=0,
                )
                planes_i8 = encode_balanced_ternary_planes(q_mat, eff_res_planes)
                for k in range(eff_res_planes):
                    buf_m[:, cur : cur + pb] = pack_trits_np(planes_i8[k], r_pack_enum)
                    cur += pb
            starts = res_row_offsets[idxs].astype(np.int64)
            idx2d = starts[:, None] + np.arange(rlen, dtype=np.int64)[None, :]
            res_payload[idx2d] = buf_m

    return PackedV5WordTable(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        band_widths=bw,
        n_tiers=n_tiers,
        tier_band_planes=tier_band_planes,
        tier_band_group_size=tier_band_group_size,
        tier_band_scale_bits=tier_band_scale_bits,
        row_tier=row_tier_u8,
        layer1_payload=l1_payload,
        packing=pack_enum,
        rotation=rotation,
        eos_token_id=eos_token_id,
        scale_log_base=scale_log_base,
        scale_min=scale_min,
        scale_step=scale_step,
        tier_scale_lut=tier_scale_lut,
        scale_lut_dtype=scale_lut_dtype,
        tier_band_gains=tier_band_gains,
        global_mean=global_mean,
        rot_signs=rot_signs,
        dag_child_ids=dag_child_ids,
        dag_left_ids=dag_left_ids,
        dag_right_ids=dag_right_ids,
        dag_alpha_left=dag_alpha_left,
        dag_alpha_right=dag_alpha_right,
        res_planes=eff_res_planes,
        res_packing=r_pack_enum,
        res_group_size=res_group_size if eff_res_planes > 0 else 0,
        res_row_ids=res_row_ids,
        res_band_masks=res_band_masks,
        res_row_offsets=res_row_offsets,
        res_payload=res_payload,
        eos_row=eos_row,
        eos_bias=eos_bias,
    )


def save_tsv5(table: PackedV5WordTable, path: str | Path) -> Path:
    """Serialize a PackedV5WordTable to disk in TSV5 v1 format with CRC32C."""
    return table.save_tsv5(path)


def load_tsv5(path: str | Path, *, verify_crc: bool = True) -> PackedV5WordTable:
    """Load and CRC32C-verify a TSV5 v1 binary word table from disk."""
    return PackedV5WordTable.load_tsv5(path, verify_crc=verify_crc)


__all__ = [
    "TSV5_MAGIC",
    "TSV5_VERSION",
    "TSV5_HEADER_BYTES",
    "TSV5_UNUSED_TIER",
    "TSV5_NO_EOS",
    "DEFAULT_EOS_TOKEN_ID",
    "DEFAULT_BANDS_896",
    "TSV5_FLAG_TIER_SCALE_LUT",
    "TSV5_FLAG_TIER_BAND_GAINS",
    "TSV5_FLAG_GLOBAL_MEAN",
    "TSV5_FLAG_CUSTOM_ROT_SIGNS",
    "TSV5_LUT_DTYPE_FP32",
    "TSV5_LUT_DTYPE_FP16",
    "packed_band_bytes",
    "pack_trits_2bit_np",
    "unpack_trits_2bit_np",
    "pack_trits_ptq1_0_np",
    "unpack_trits_ptq1_0_np",
    "pack_trits_np",
    "unpack_trits_np",
    "encode_balanced_ternary_planes",
    "decode_balanced_ternary_planes",
    "DenseWordTable",
    "PackedV5WordTable",
    "pack_tsv5",
    "save_tsv5",
    "load_tsv5",
]
