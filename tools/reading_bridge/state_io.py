"""Exact binary parser, serializer, and converter for Qwen4Exp hybrid reading states.

Bridges the exact memory-layout differences between:
  1. `tritspeed` (`llama.cpp` `llama_memory_hybrid_idx`: `mem_attn` + `mem_recr` + optional `mem_idx`):
     - Session file (`GGSN` v11) or Sequence state file (`GGSQ` v4)
     - Full-attention KV (`mem_attn`): F32/F16/BF16/Q8_0, shape `[n_tokens, n_kv_heads, head_dim]`
       (or transposed V `[n_kv_heads * head_dim, n_tokens]` when `v_trans=1`).
     - GDN Conv1d (`r_l`): FP32, shape `[conv_channels, conv_kernel - 1]` (`tap` innermost;
       V-head channels in llama.cpp tiled order when `v_head_reorder=True`).
     - PLE Conv1d (`p_l`, optional): FP32 per-layer conv history attached to recurrent layers.
     - GDN Recurrent State (`s_l`): FP32, per-head shape **`[S_v, S_k]`** (`k_idx` innermost,
       i.e. `[H_v, 128, 128]`), with `H_v` in llama.cpp tiled order when `v_head_reorder=True`.
     - QSA Indexer Cache (`mem_idx`, optional suffix): `llama_kv_cache` wire format on full-attn
       layers; `llama_memory_hybrid_idx::state_read` marks it stale and rebuilds pool layout on load.

  2. `tritspeed-android` (`TFSTATE1` v1, PR #27 `vk_engine.zig`):
     - Exact 88-byte `StateHeader` (`<8sIIQQQIIIIIIIIIIII`) + IEEE CRC32 over payload.
     - Token history: `stepped_len` × `u32`.
     - Per layer `0..n_layers-1`:
       - GDN layers:
         - `b_conv`: BF16 (`u16`), `(5 if has_mtp else 1)` banks × **`[conv_kernel - 1, conv_channels]`**
           (`CH` innermost, active bank = `conv_bank`, V-heads in HF grouped order).
         - `b_state`: FP32, `(2 if has_mtp else 1)` banks × **`[H_v, S_k, S_v]`** (`v_idx` innermost ->
           **128×128 TRANSPOSED per head vs `llama.cpp`**, active bank = `cur_bank`, HF grouped order).
         - `b_undo` (only when `gdn_pending != 0`): FP32, `(3 if has_mtp else 1) * H_v * gdn_undo_stride`.
       - Full-attention layers (`L % full_attn_interval == full_attn_interval - 1`):
         - `b_kc`, `b_vc`: BF16 (`u16`), shape `[pos, n_kv_heads, head_dim]`.
     - Optional MTP buffers (when `has_mtp != 0`): `mtp.b_kc`, `mtp.b_vc`, `mtp.b_saved_h` (BF16).
     - Tail buffers: `b_h` (BF16), `b_ple_tail` (BF16).

Canonical in-memory representation (`HybridReadingState`):
  All tensors are stored in **FP32** with **HF grouped head order** and explicit named shapes:
    - `attn_k[L]`: `[n_tokens, n_kv_heads, head_dim]`
    - `attn_v[L]`: `[n_tokens, n_kv_heads, head_dim]`
    - `gdn_state[L]`: `[gdn_n_v_heads, gdn_head_dim (S_k), gdn_head_dim (S_v)]` (matches `S_k x S_v` math)
    - `gdn_conv[L]`: `[gdn_conv_kernel - 1, gdn_conv_channels]`
  Exact format conversion (`llama.cpp <-> TFSTATE1`) passes through this canonical representation,
  applying the 128×128 per-head transpose, conv `[CH, 3] <-> [3, CH]` transpose, V-head tile/group
  permutation, and FP32 <-> BF16/F16/Q8_0 conversion while strictly preserving PR #27 compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
from pathlib import Path
import struct
from typing import Any, Sequence
import zlib

import numpy as np

# ---------------------------------------------------------------------------
# Wire constants
# ---------------------------------------------------------------------------

TFSTATE1_MAGIC = b"TFSTATE1"
TFSTATE1_VERSION = 1
TFSTATE1_HEADER_FMT = "<8sIIQQQIIIIIIIIIIII"
TFSTATE1_HEADER_BYTES = struct.calcsize(TFSTATE1_HEADER_FMT)
assert TFSTATE1_HEADER_BYTES == 88, f"Expected 88-byte TFSTATE1 header, got {TFSTATE1_HEADER_BYTES}"

LLAMA_SESSION_MAGIC = 0x6767736E     # 'ggsn'
LLAMA_SESSION_VERSION = 11
LLAMA_STATE_SEQ_MAGIC = 0x67677371   # 'ggsq'
LLAMA_STATE_SEQ_VERSION = 4

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# ---------------------------------------------------------------------------
# Precision & head-order helpers (zero torch dependency)
# ---------------------------------------------------------------------------


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to IEEE 754 BF16 stored as little-endian uint16 (RNE rounding)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), rounded)
    return np.ascontiguousarray(rounded, dtype="<u2")


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Convert BF16 stored as uint16 to float32 (exact bit-shift)."""
    u16 = np.ascontiguousarray(arr, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _encode_q8_0_rows(arr_f32: np.ndarray) -> bytes:
    """Encode 2D float32 array `[n_rows, row_elems]` into GGML Q8_0 (34 B per 32 elems)."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] % 32 != 0:
        raise ValueError(f"Q8_0 requires 2D array with cols % 32 == 0, got {a.shape}")
    n_rows, cols = a.shape
    nb = cols // 32
    blocks = a.reshape(n_rows * nb, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    d = (amax / 127.0).astype("<f2")
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    out = np.empty((n_rows * nb, 34), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def _decode_q8_0_rows(raw: bytes, n_rows: int, cols: int) -> np.ndarray:
    """Decode GGML Q8_0 bytes into float32 `[n_rows, cols]`."""
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 requires cols % 32 == 0, got {cols}")
    nb_total = n_rows * (cols // 32)
    expected = nb_total * 34
    if len(raw) != expected:
        raise ValueError(f"Q8_0 byte length mismatch: got {len(raw)}, expected {expected}")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb_total, 34)
    d = np.ascontiguousarray(arr[:, 0:2]).view("<f2").astype(np.float32)
    qs = arr[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d).reshape(n_rows, cols)


def ggml_row_bytes(ggml_type: int, n_elems: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return n_elems * 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return n_elems * 2
    if ggml_type == GGML_TYPE_Q8_0:
        if n_elems % 32 != 0:
            raise ValueError(f"Q8_0 row elements {n_elems} not divisible by 32")
        return (n_elems // 32) * 34
    raise ValueError(f"Unsupported GGML tensor type for reading state: {ggml_type}")


def ggml_elem_bytes(ggml_type: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return 2
    raise ValueError(f"Unsupported element-transposed GGML type: {ggml_type}")


def encode_ggml_rows(arr_f32: np.ndarray, ggml_type: int) -> bytes:
    """Encode 2D `[n_rows, row_elems]` float32 array to GGML bytes."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if ggml_type == GGML_TYPE_F32:
        return a.astype("<f4").tobytes()
    if ggml_type == GGML_TYPE_F16:
        return a.astype("<f2").tobytes()
    if ggml_type == GGML_TYPE_BF16:
        return f32_to_bf16_u16(a).tobytes()
    if ggml_type == GGML_TYPE_Q8_0:
        return _encode_q8_0_rows(a)
    raise ValueError(f"Unsupported GGML type {ggml_type}")


def decode_ggml_rows(raw: bytes, n_rows: int, cols: int, ggml_type: int) -> np.ndarray:
    """Decode GGML bytes to float32 `[n_rows, cols]`."""
    expected = n_rows * ggml_row_bytes(ggml_type, cols)
    if len(raw) != expected:
        raise ValueError(
            f"GGML tensor byte length mismatch for type={ggml_type} shape=({n_rows}, {cols}): "
            f"got {len(raw)}, expected {expected}"
        )
    if n_rows == 0:
        return np.zeros((0, cols), dtype=np.float32)
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(n_rows, cols).astype(np.float32, copy=True)
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype="<f2").reshape(n_rows, cols).astype(np.float32)
    if ggml_type == GGML_TYPE_BF16:
        return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").reshape(n_rows, cols))
    if ggml_type == GGML_TYPE_Q8_0:
        return _decode_q8_0_rows(raw, n_rows, cols)
    raise ValueError(f"Unsupported GGML type {ggml_type}")


def hf_to_gguf_v_heads(x: np.ndarray, axis: int, n_k_heads: int, n_v_heads: int) -> np.ndarray:
    """Permute V-heads along `axis` from HF grouped order -> llama.cpp tiled order.

    For Qwen4-35B-A3B (`n_k_heads=16, n_v_heads=32`, ratio=2):
      HF grouped `[0, 1, 2, 3, ..., 30, 31]` -> llama.cpp tiled `[0, 2, ..., 30, 1, 3, ..., 31]`.
    """
    if n_k_heads <= 0 or n_v_heads <= 0 or n_v_heads == n_k_heads:
        return np.array(x, copy=True)
    if n_v_heads % n_k_heads != 0:
        raise ValueError(f"n_v_heads={n_v_heads} not divisible by n_k_heads={n_k_heads}")
    ratio = n_v_heads // n_k_heads
    ax = axis % x.ndim
    dim = x.shape[ax]
    if dim % n_v_heads != 0:
        raise ValueError(f"Axis {ax} size {dim} not divisible by n_v_heads={n_v_heads}")
    head_span = dim // n_v_heads
    new_shape = x.shape[:ax] + (n_k_heads, ratio, head_span) + x.shape[ax + 1 :]
    perm = list(range(len(new_shape)))
    perm[ax], perm[ax + 1] = perm[ax + 1], perm[ax]
    return np.ascontiguousarray(x.reshape(new_shape).transpose(perm).reshape(x.shape))


def gguf_to_hf_v_heads(x: np.ndarray, axis: int, n_k_heads: int, n_v_heads: int) -> np.ndarray:
    """Inverse of `hf_to_gguf_v_heads`: llama.cpp tiled order -> HF grouped order."""
    if n_k_heads <= 0 or n_v_heads <= 0 or n_v_heads == n_k_heads:
        return np.array(x, copy=True)
    if n_v_heads % n_k_heads != 0:
        raise ValueError(f"n_v_heads={n_v_heads} not divisible by n_k_heads={n_k_heads}")
    ratio = n_v_heads // n_k_heads
    ax = axis % x.ndim
    dim = x.shape[ax]
    if dim % n_v_heads != 0:
        raise ValueError(f"Axis {ax} size {dim} not divisible by n_v_heads={n_v_heads}")
    head_span = dim // n_v_heads
    new_shape = x.shape[:ax] + (ratio, n_k_heads, head_span) + x.shape[ax + 1 :]
    perm = list(range(len(new_shape)))
    perm[ax], perm[ax + 1] = perm[ax + 1], perm[ax]
    return np.ascontiguousarray(x.reshape(new_shape).transpose(perm).reshape(x.shape))


# ---------------------------------------------------------------------------
# Model specification & canonical state dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelStateSpec:
    """Architecture geometry for Qwen4Exp hybrid state serialization.

    Defaults match Qwen4-35B-A3B (`qwen4exp`, 40 layers, full attention on 3, 7, ..., 39).
    Smaller specs can be constructed directly for fast CPU unit tests.
    """

    arch: str = "qwen4exp"
    n_layers: int = 40
    full_attn_interval: int = 4
    n_kv_heads: int = 2
    head_dim: int = 256
    gdn_n_k_heads: int = 16
    gdn_n_v_heads: int = 32
    gdn_head_dim: int = 128
    gdn_conv_kernel: int = 4
    hidden_dim: int = 2048
    hc_mult: int = 4
    ple_conv: int = 4
    ple_ngram: int = 3
    ple_layers: tuple[int, ...] = (1,)
    gdn_undo_stride: int = 260
    indexer_n_head: int = 0
    indexer_head_size: int = 0
    v_head_reorder: bool = True
    has_cell_ext: bool = False

    @property
    def full_attn_layers(self) -> tuple[int, ...]:
        return tuple(
            il for il in range(self.n_layers) if (il + 1) % self.full_attn_interval == 0
        )

    @property
    def gdn_layers(self) -> tuple[int, ...]:
        full = set(self.full_attn_layers)
        return tuple(il for il in range(self.n_layers) if il not in full)

    @property
    def n_embd_kv(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def gdn_conv_tail(self) -> int:
        return self.gdn_conv_kernel - 1

    @property
    def gdn_conv_channels(self) -> int:
        return 2 * self.gdn_n_k_heads * self.gdn_head_dim + self.gdn_n_v_heads * self.gdn_head_dim

    @property
    def gdn_state_elems(self) -> int:
        return self.gdn_n_v_heads * self.gdn_head_dim * self.gdn_head_dim

    @property
    def hc_width(self) -> int:
        return self.hc_mult * self.hidden_dim

    def is_full_attn(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.full_attn_interval == 0

    def expected_tfstate1_bytes(self, n_tokens: int, *, has_mtp: bool = False, gdn_pending: bool = False) -> int:
        """Compute exact PR #27 TFSTATE1 file size in bytes."""
        n_conv_banks = 5 if has_mtp else 1
        m2_mult = 2 if has_mtp else 1
        m4_mult = 4 if has_mtp else 1
        n_undo_banks = 3 if has_mtp else 1
        row_bytes = self.n_kv_heads * self.head_dim * 2
        payload = n_tokens * 4  # stepped_ids (u32)
        for il in range(self.n_layers):
            if self.is_full_attn(il):
                payload += 2 * row_bytes * n_tokens  # b_kc + b_vc
            else:
                payload += n_conv_banks * self.gdn_conv_tail * self.gdn_conv_channels * 2
                payload += m2_mult * self.gdn_state_elems * 4
                if gdn_pending:
                    payload += n_undo_banks * self.gdn_n_v_heads * self.gdn_undo_stride * 4
        if has_mtp:
            payload += 2 * row_bytes * n_tokens  # mtp.b_kc + mtp.b_vc
            payload += self.hc_width * 2         # mtp.b_saved_h
        payload += m4_mult * self.hc_width * 2   # b_h
        payload += n_conv_banks * (self.ple_conv - 1) * self.ple_ngram * self.hc_width * 2  # b_ple_tail
        return TFSTATE1_HEADER_BYTES + payload


@dataclass
class TfState1Header:
    """Exact 88-byte PR #27 TFSTATE1 binary header (`vk_engine.zig::StateHeader`)."""

    magic: bytes = TFSTATE1_MAGIC
    version: int = TFSTATE1_VERSION
    hdr_bytes: int = TFSTATE1_HEADER_BYTES
    sig: int = 0
    shape: int = 0
    payload_bytes: int = 0
    pos: int = 0
    stepped_len: int = 0
    mtp_pos: int = 0
    cur_bank: int = 0
    conv_bank: int = 0
    gdn_pending: int = 0
    gdn_pending_undo: int = 0
    ple_tail0: int = 0
    ple_tail1: int = 0
    has_mtp: int = 0
    crc: int = 0
    pad: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            TFSTATE1_HEADER_FMT,
            self.magic,
            self.version,
            self.hdr_bytes,
            self.sig,
            self.shape,
            self.payload_bytes,
            self.pos,
            self.stepped_len,
            self.mtp_pos,
            self.cur_bank,
            self.conv_bank,
            self.gdn_pending,
            self.gdn_pending_undo,
            self.ple_tail0,
            self.ple_tail1,
            self.has_mtp,
            self.crc,
            self.pad,
        )

    @classmethod
    def unpack(cls, buf: bytes) -> TfState1Header:
        if len(buf) < TFSTATE1_HEADER_BYTES:
            raise ValueError(f"TFSTATE1 header truncated: got {len(buf)} < {TFSTATE1_HEADER_BYTES}")
        vals = struct.unpack(TFSTATE1_HEADER_FMT, buf[:TFSTATE1_HEADER_BYTES])
        hdr = cls(*vals)
        if hdr.magic != TFSTATE1_MAGIC:
            raise ValueError(f"Bad TFSTATE1 magic: {hdr.magic!r}")
        if hdr.version != TFSTATE1_VERSION:
            raise ValueError(f"Unsupported TFSTATE1 version: {hdr.version}")
        if hdr.hdr_bytes != TFSTATE1_HEADER_BYTES:
            raise ValueError(f"Unexpected TFSTATE1 hdr_bytes: {hdr.hdr_bytes}")
        return hdr


@dataclass
class HybridReadingState:
    """Canonical FP32 in-memory representation of a Qwen4Exp hybrid reading state.

    All tensors use HF grouped head order and explicit shapes:
      - `attn_k[L]`, `attn_v[L]`: float32 `[n_tokens, n_kv_heads, head_dim]`
      - `gdn_state[L]`: float32 `[gdn_n_v_heads, S_k, S_v]` (`v_idx` innermost)
      - `gdn_conv[L]`: float32 `[conv_k - 1, conv_channels]`
      - `ple_conv[L]` (optional): float32 `[n_ple_elems]` (llama.cpp `p_l` rows)
      - `idx_k[L]` (optional): float32 `[n_tokens, indexer_dim]` (`llama.cpp` `mem_idx` QSA indexer cache)
      - `idx_v[L]` (optional): float32 `[n_tokens, indexer_v_dim]`
    Extra engine-specific sidecar fields preserve PR #27 MTP / hidden / PLE tail buffers cleanly.
    """

    spec: ModelStateSpec
    tokens: np.ndarray  # int32 [n_tokens]
    attn_k: dict[int, np.ndarray] = field(default_factory=dict)
    attn_v: dict[int, np.ndarray] = field(default_factory=dict)
    gdn_state: dict[int, np.ndarray] = field(default_factory=dict)
    gdn_conv: dict[int, np.ndarray] = field(default_factory=dict)
    ple_conv: dict[int, np.ndarray] = field(default_factory=dict)
    idx_k: dict[int, np.ndarray] = field(default_factory=dict)
    idx_v: dict[int, np.ndarray] = field(default_factory=dict)
    positions: np.ndarray | None = None  # int32 [n_tokens]; defaults to arange(n_tokens)
    cell_ext: np.ndarray | None = None   # int32 [n_tokens, 3] = (x, y, tok) for llama_kv_cell_ext
    # Optional Android TFSTATE1 auxiliary state (preserved on round-trip; zero-initialized when converting from llama.cpp)
    tf_header: TfState1Header | None = None
    tf_mtp_k: np.ndarray | None = None          # float32 [n_tokens, n_kv_heads, head_dim]
    tf_mtp_v: np.ndarray | None = None          # float32 [n_tokens, n_kv_heads, head_dim]
    tf_mtp_saved_h: np.ndarray | None = None    # float32 [hc_width]
    tf_b_h: np.ndarray | None = None            # float32 [m4_mult, hc_width]
    tf_ple_tail: np.ndarray | None = None       # float32 [n_conv_banks, ple_conv-1, ple_ngram, hc_width]
    tf_gdn_undo: dict[int, np.ndarray] = field(default_factory=dict)
    tf_extra_state_banks: dict[int, np.ndarray] = field(default_factory=dict)  # full [m2_mult, H_v, S_k, S_v]
    tf_extra_conv_banks: dict[int, np.ndarray] = field(default_factory=dict)   # full [n_conv_banks, 3, CH]
    # Provenance metadata (never breaks binary wire formats)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_tokens(self) -> int:
        return int(self.tokens.shape[0])

    def clone(self) -> HybridReadingState:
        return HybridReadingState(
            spec=self.spec,
            tokens=np.array(self.tokens, copy=True),
            attn_k={k: np.array(v, copy=True) for k, v in self.attn_k.items()},
            attn_v={k: np.array(v, copy=True) for k, v in self.attn_v.items()},
            gdn_state={k: np.array(v, copy=True) for k, v in self.gdn_state.items()},
            gdn_conv={k: np.array(v, copy=True) for k, v in self.gdn_conv.items()},
            ple_conv={k: np.array(v, copy=True) for k, v in self.ple_conv.items()},
            idx_k={k: np.array(v, copy=True) for k, v in self.idx_k.items()},
            idx_v={k: np.array(v, copy=True) for k, v in self.idx_v.items()},
            positions=None if self.positions is None else np.array(self.positions, copy=True),
            cell_ext=None if self.cell_ext is None else np.array(self.cell_ext, copy=True),
            tf_header=None if self.tf_header is None else TfState1Header(**self.tf_header.__dict__),
            tf_mtp_k=None if self.tf_mtp_k is None else np.array(self.tf_mtp_k, copy=True),
            tf_mtp_v=None if self.tf_mtp_v is None else np.array(self.tf_mtp_v, copy=True),
            tf_mtp_saved_h=None if self.tf_mtp_saved_h is None else np.array(self.tf_mtp_saved_h, copy=True),
            tf_b_h=None if self.tf_b_h is None else np.array(self.tf_b_h, copy=True),
            tf_ple_tail=None if self.tf_ple_tail is None else np.array(self.tf_ple_tail, copy=True),
            tf_gdn_undo={k: np.array(v, copy=True) for k, v in self.tf_gdn_undo.items()},
            tf_extra_state_banks={k: np.array(v, copy=True) for k, v in self.tf_extra_state_banks.items()},
            tf_extra_conv_banks={k: np.array(v, copy=True) for k, v in self.tf_extra_conv_banks.items()},
            meta=dict(self.meta),
        )


# ---------------------------------------------------------------------------
# TFSTATE1 (tritspeed-android PR #27) parser & serializer
# ---------------------------------------------------------------------------


def parse_tfstate1(data: bytes, spec: ModelStateSpec) -> HybridReadingState:
    """Parse a PR #27 `TFSTATE1` binary blob, verifying exact payload length and IEEE CRC32."""
    hdr = TfState1Header.unpack(data)
    payload = data[TFSTATE1_HEADER_BYTES:]
    if len(payload) != hdr.payload_bytes:
        raise ValueError(
            f"TFSTATE1 payload size mismatch: file has {len(payload)} B, header says {hdr.payload_bytes} B"
        )
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != hdr.crc:
        raise ValueError(
            f"TFSTATE1 CRC32 mismatch: computed 0x{actual_crc:08x}, header 0x{hdr.crc:08x}"
        )
    if hdr.pos != hdr.stepped_len:
        raise ValueError(f"TFSTATE1 pos ({hdr.pos}) != stepped_len ({hdr.stepped_len})")

    pos = hdr.pos
    has_mtp = hdr.has_mtp != 0
    gdn_pending = hdr.gdn_pending != 0
    n_conv_banks = 5 if has_mtp else 1
    m2_mult = 2 if has_mtp else 1
    m4_mult = 4 if has_mtp else 1
    n_undo_banks = 3 if has_mtp else 1
    cur_bank = hdr.cur_bank % m2_mult
    conv_bank = hdr.conv_bank % n_conv_banks

    off = 0

    def take(n: int) -> bytes:
        nonlocal off
        if off + n > len(payload):
            raise ValueError(f"TFSTATE1 truncated at offset {off} requesting {n} B")
        chunk = payload[off : off + n]
        off += n
        return chunk

    tokens = np.frombuffer(take(pos * 4), dtype="<u4").astype(np.int32, copy=True)
    attn_k: dict[int, np.ndarray] = {}
    attn_v: dict[int, np.ndarray] = {}
    gdn_state: dict[int, np.ndarray] = {}
    gdn_conv: dict[int, np.ndarray] = {}
    tf_gdn_undo: dict[int, np.ndarray] = {}
    tf_extra_state_banks: dict[int, np.ndarray] = {}
    tf_extra_conv_banks: dict[int, np.ndarray] = {}

    conv_bank_elems = spec.gdn_conv_tail * spec.gdn_conv_channels
    state_bank_elems = spec.gdn_state_elems
    undo_elems = n_undo_banks * spec.gdn_n_v_heads * spec.gdn_undo_stride
    kv_elems = pos * spec.n_kv_heads * spec.head_dim

    for il in range(spec.n_layers):
        if spec.is_full_attn(il):
            kc_raw = take(kv_elems * 2)
            vc_raw = take(kv_elems * 2)
            attn_k[il] = bf16_u16_to_f32(np.frombuffer(kc_raw, dtype="<u2")).reshape(
                pos, spec.n_kv_heads, spec.head_dim
            )
            attn_v[il] = bf16_u16_to_f32(np.frombuffer(vc_raw, dtype="<u2")).reshape(
                pos, spec.n_kv_heads, spec.head_dim
            )
        else:
            conv_raw = take(n_conv_banks * conv_bank_elems * 2)
            conv_all = bf16_u16_to_f32(np.frombuffer(conv_raw, dtype="<u2")).reshape(
                n_conv_banks, spec.gdn_conv_tail, spec.gdn_conv_channels
            )
            gdn_conv[il] = np.array(conv_all[conv_bank], copy=True)
            if n_conv_banks > 1:
                tf_extra_conv_banks[il] = conv_all

            state_raw = take(m2_mult * state_bank_elems * 4)
            state_all = (
                np.frombuffer(state_raw, dtype="<f4")
                .reshape(m2_mult, spec.gdn_n_v_heads, spec.gdn_head_dim, spec.gdn_head_dim)
                .astype(np.float32, copy=True)
            )
            gdn_state[il] = np.array(state_all[cur_bank], copy=True)
            if m2_mult > 1:
                tf_extra_state_banks[il] = state_all

            if gdn_pending:
                undo_raw = take(undo_elems * 4)
                tf_gdn_undo[il] = np.frombuffer(undo_raw, dtype="<f4").astype(np.float32, copy=True)

    tf_mtp_k = None
    tf_mtp_v = None
    tf_mtp_saved_h = None
    if has_mtp:
        tf_mtp_k = bf16_u16_to_f32(np.frombuffer(take(kv_elems * 2), dtype="<u2")).reshape(
            pos, spec.n_kv_heads, spec.head_dim
        )
        tf_mtp_v = bf16_u16_to_f32(np.frombuffer(take(kv_elems * 2), dtype="<u2")).reshape(
            pos, spec.n_kv_heads, spec.head_dim
        )
        tf_mtp_saved_h = bf16_u16_to_f32(np.frombuffer(take(spec.hc_width * 2), dtype="<u2")).reshape(
            spec.hc_width
        )

    tf_b_h = bf16_u16_to_f32(np.frombuffer(take(m4_mult * spec.hc_width * 2), dtype="<u2")).reshape(
        m4_mult, spec.hc_width
    )
    ple_tail_shape = (n_conv_banks, spec.ple_conv - 1, spec.ple_ngram, spec.hc_width)
    ple_tail_elems = int(np.prod(ple_tail_shape))
    tf_ple_tail = bf16_u16_to_f32(np.frombuffer(take(ple_tail_elems * 2), dtype="<u2")).reshape(
        ple_tail_shape
    )

    if off != len(payload):
        raise ValueError(f"TFSTATE1 trailing unread payload bytes: consumed {off} != {len(payload)}")

    return HybridReadingState(
        spec=spec,
        tokens=tokens,
        attn_k=attn_k,
        attn_v=attn_v,
        gdn_state=gdn_state,
        gdn_conv=gdn_conv,
        positions=np.arange(pos, dtype=np.int32),
        tf_header=hdr,
        tf_mtp_k=tf_mtp_k,
        tf_mtp_v=tf_mtp_v,
        tf_mtp_saved_h=tf_mtp_saved_h,
        tf_b_h=tf_b_h,
        tf_ple_tail=tf_ple_tail,
        tf_gdn_undo=tf_gdn_undo,
        tf_extra_state_banks=tf_extra_state_banks,
        tf_extra_conv_banks=tf_extra_conv_banks,
        meta={"source_format": "tfstate1", "sig": hdr.sig, "shape": hdr.shape, "has_mtp": has_mtp},
    )


def serialize_tfstate1(
    state: HybridReadingState,
    *,
    sig: int | None = None,
    shape: int | None = None,
    has_mtp: bool | None = None,
    gdn_pending: bool | None = None,
    cur_bank: int | None = None,
    conv_bank: int | None = None,
    mtp_pos: int | None = None,
) -> bytes:
    """Serialize a canonical `HybridReadingState` to a strict PR #27 `TFSTATE1` binary blob."""
    spec = state.spec
    base_hdr = state.tf_header or TfState1Header()
    pos = state.n_tokens
    use_mtp = bool(base_hdr.has_mtp) if has_mtp is None else bool(has_mtp)
    use_pending = bool(base_hdr.gdn_pending) if gdn_pending is None else bool(gdn_pending)
    n_conv_banks = 5 if use_mtp else 1
    m2_mult = 2 if use_mtp else 1
    m4_mult = 4 if use_mtp else 1
    n_undo_banks = 3 if use_mtp else 1
    cb_idx = (base_hdr.cur_bank if cur_bank is None else cur_bank) % m2_mult
    cv_idx = (base_hdr.conv_bank if conv_bank is None else conv_bank) % n_conv_banks

    buf = io.BytesIO()
    buf.write(np.ascontiguousarray(state.tokens, dtype="<u4").tobytes())

    for il in range(spec.n_layers):
        if spec.is_full_attn(il):
            k = state.attn_k.get(il)
            v = state.attn_v.get(il)
            if k is None:
                k = np.zeros((pos, spec.n_kv_heads, spec.head_dim), dtype=np.float32)
            if v is None:
                v = np.zeros((pos, spec.n_kv_heads, spec.head_dim), dtype=np.float32)
            if k.shape != (pos, spec.n_kv_heads, spec.head_dim):
                raise ValueError(f"Layer {il} K shape {k.shape} != {(pos, spec.n_kv_heads, spec.head_dim)}")
            if v.shape != (pos, spec.n_kv_heads, spec.head_dim):
                raise ValueError(f"Layer {il} V shape {v.shape} != {(pos, spec.n_kv_heads, spec.head_dim)}")
            buf.write(f32_to_bf16_u16(k).tobytes())
            buf.write(f32_to_bf16_u16(v).tobytes())
        else:
            conv_layer = state.gdn_conv.get(il)
            if conv_layer is None:
                conv_layer = np.zeros((spec.gdn_conv_tail, spec.gdn_conv_channels), dtype=np.float32)
            if il in state.tf_extra_conv_banks and state.tf_extra_conv_banks[il].shape[0] == n_conv_banks:
                conv_banks = np.array(state.tf_extra_conv_banks[il], dtype=np.float32, copy=True)
            else:
                conv_banks = np.zeros(
                    (n_conv_banks, spec.gdn_conv_tail, spec.gdn_conv_channels), dtype=np.float32
                )
            conv_banks[cv_idx] = conv_layer
            buf.write(f32_to_bf16_u16(conv_banks).tobytes())

            st_layer = state.gdn_state.get(il)
            if st_layer is None:
                st_layer = np.zeros((spec.gdn_n_v_heads, spec.gdn_head_dim, spec.gdn_head_dim), dtype=np.float32)
            if il in state.tf_extra_state_banks and state.tf_extra_state_banks[il].shape[0] == m2_mult:
                st_banks = np.array(state.tf_extra_state_banks[il], dtype=np.float32, copy=True)
            else:
                st_banks = np.zeros(
                    (m2_mult, spec.gdn_n_v_heads, spec.gdn_head_dim, spec.gdn_head_dim), dtype=np.float32
                )
            st_banks[cb_idx] = st_layer
            buf.write(np.ascontiguousarray(st_banks, dtype="<f4").tobytes())

            if use_pending:
                undo = state.tf_gdn_undo.get(il)
                undo_len = n_undo_banks * spec.gdn_n_v_heads * spec.gdn_undo_stride
                if undo is None:
                    undo = np.zeros(undo_len, dtype=np.float32)
                buf.write(np.ascontiguousarray(undo, dtype="<f4").tobytes())

    if use_mtp:
        mtp_k = state.tf_mtp_k if state.tf_mtp_k is not None else np.zeros(
            (pos, spec.n_kv_heads, spec.head_dim), dtype=np.float32
        )
        mtp_v = state.tf_mtp_v if state.tf_mtp_v is not None else np.zeros(
            (pos, spec.n_kv_heads, spec.head_dim), dtype=np.float32
        )
        mtp_h = state.tf_mtp_saved_h if state.tf_mtp_saved_h is not None else np.zeros(
            (spec.hc_width,), dtype=np.float32
        )
        buf.write(f32_to_bf16_u16(mtp_k).tobytes())
        buf.write(f32_to_bf16_u16(mtp_v).tobytes())
        buf.write(f32_to_bf16_u16(mtp_h).tobytes())

    if state.tf_b_h is not None and state.tf_b_h.shape == (m4_mult, spec.hc_width):
        b_h = state.tf_b_h
    else:
        b_h = np.zeros((m4_mult, spec.hc_width), dtype=np.float32)
        if state.tf_b_h is not None:
            copy_rows = min(m4_mult, state.tf_b_h.shape[0])
            b_h[:copy_rows] = state.tf_b_h[:copy_rows]
    buf.write(f32_to_bf16_u16(b_h).tobytes())

    ple_shape = (n_conv_banks, spec.ple_conv - 1, spec.ple_ngram, spec.hc_width)
    if state.tf_ple_tail is not None and state.tf_ple_tail.shape == ple_shape:
        ple_tail = state.tf_ple_tail
    else:
        ple_tail = np.zeros(ple_shape, dtype=np.float32)
        if state.tf_ple_tail is not None:
            cb_copy = min(n_conv_banks, state.tf_ple_tail.shape[0])
            ple_tail[:cb_copy] = state.tf_ple_tail[:cb_copy]
    buf.write(f32_to_bf16_u16(ple_tail).tobytes())

    payload = buf.getvalue()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    out_hdr = TfState1Header(
        magic=TFSTATE1_MAGIC,
        version=TFSTATE1_VERSION,
        hdr_bytes=TFSTATE1_HEADER_BYTES,
        sig=base_hdr.sig if sig is None else int(sig),
        shape=base_hdr.shape if shape is None else int(shape),
        payload_bytes=len(payload),
        pos=pos,
        stepped_len=pos,
        mtp_pos=min(pos, base_hdr.mtp_pos if mtp_pos is None else int(mtp_pos)),
        cur_bank=cb_idx,
        conv_bank=cv_idx,
        gdn_pending=1 if use_pending else 0,
        gdn_pending_undo=base_hdr.gdn_pending_undo if use_pending else 0,
        ple_tail0=base_hdr.ple_tail0,
        ple_tail1=base_hdr.ple_tail1,
        has_mtp=1 if use_mtp else 0,
        crc=crc,
        pad=0,
    )
    return out_hdr.pack() + payload


# ---------------------------------------------------------------------------
# llama.cpp (`llama_memory_hybrid_idx`) parser & serializer
# ---------------------------------------------------------------------------


class _BinReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    @property
    def remaining(self) -> int:
        return len(self.data) - self.pos

    def read(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise ValueError(f"Unexpected EOF at {self.pos}, need {n} B (total {len(self.data)} B)")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(sz))

    def read_string(self) -> str:
        (n,) = self.unpack("<I")
        return self.read(n).decode("utf-8")


def _write_llama_kv_section(
    buf: io.BytesIO,
    layers: Sequence[int],
    k_map: dict[int, np.ndarray],
    v_map: dict[int, np.ndarray],
    positions: np.ndarray,
    *,
    k_type: int,
    v_type: int,
    v_trans: bool,
    seq_id: int,
    n_rot_k: int = 0,
    n_rot_v: int = 0,
    has_cell_ext: bool = False,
    cell_ext: np.ndarray | None = None,
    tokens: np.ndarray | None = None,
) -> None:
    """Serialize a `llama_kv_cache::state_write` section (used by both `mem_attn` and `mem_idx`)."""
    n_stream = 1
    cell_count = int(positions.shape[0])
    buf.write(struct.pack("<II", n_stream, cell_count))
    if cell_count == 0:
        return

    # state_write_meta (matches llama-kv-cache.cpp:2572-2583: pos, n_seq_id, [ext: x,y,tok (12 B)], seq_ids[])
    eff_sid = 0 if seq_id == -1 else int(seq_id)
    for i, p in enumerate(positions):
        buf.write(struct.pack("<iI", int(p), 1))
        if has_cell_ext:
            if cell_ext is not None and i < len(cell_ext):
                ex_x, ex_y, ex_tok = int(cell_ext[i, 0]), int(cell_ext[i, 1]), int(cell_ext[i, 2])
            else:
                ex_x = 0
                ex_y = 0
                ex_tok = int(tokens[i]) if (tokens is not None and i < len(tokens)) else -1
            buf.write(struct.pack("<iii", ex_x, ex_y, ex_tok))
        buf.write(struct.pack("<i", eff_sid))

    # state_write_data
    buf.write(struct.pack("<IIII", 1 if v_trans else 0, len(layers), n_rot_k, n_rot_v))
    for il in layers:
        k_arr = k_map[il].reshape(cell_count, -1)
        row_b = ggml_row_bytes(k_type, k_arr.shape[1])
        buf.write(struct.pack("<iQ", int(k_type), int(row_b)))
        buf.write(encode_ggml_rows(k_arr, k_type))

    has_v = any(il in v_map for il in layers)
    if not has_v:
        return

    if not v_trans:
        for il in layers:
            if il not in v_map:
                continue
            v_arr = v_map[il].reshape(cell_count, -1)
            row_b = ggml_row_bytes(v_type, v_arr.shape[1])
            buf.write(struct.pack("<iQ", int(v_type), int(row_b)))
            buf.write(encode_ggml_rows(v_arr, v_type))
    else:
        el_b = ggml_elem_bytes(v_type)
        for il in layers:
            if il not in v_map:
                continue
            v_arr = v_map[il].reshape(cell_count, -1)  # [cell_count, n_embd_v]
            n_embd_v = v_arr.shape[1]
            buf.write(struct.pack("<iII", int(v_type), int(el_b), int(n_embd_v)))
            v_t = np.ascontiguousarray(v_arr.T)  # [n_embd_v, cell_count]
            buf.write(encode_ggml_rows(v_t, v_type))


def _read_llama_kv_section(
    rd: _BinReader,
    layers: Sequence[int],
    *,
    expect_v: bool = True,
    has_cell_ext: bool = False,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray], dict[str, Any]]:
    """Parse a `llama_kv_cache::state_write` section."""
    (n_stream,) = rd.unpack("<I")
    if n_stream < 1:
        raise ValueError(f"Invalid llama_kv_cache n_stream={n_stream}")
    all_positions: list[int] = []
    all_cell_ext: list[tuple[int, int, int]] = []
    k_out: dict[int, np.ndarray] = {}
    v_out: dict[int, np.ndarray] = {}
    info: dict[str, Any] = {
        "n_stream": n_stream,
        "v_trans": False,
        "has_cell_ext": bool(has_cell_ext),
        "k_types": {},
        "v_types": {},
    }

    for s in range(n_stream):
        (cell_count,) = rd.unpack("<I")
        if cell_count == 0:
            continue
        pos_list: list[int] = []
        ext_list: list[tuple[int, int, int]] = []
        for _ in range(cell_count):
            pos_val, n_seq_id = rd.unpack("<iI")
            pos_list.append(pos_val)
            if has_cell_ext:
                # llama_kv_cell_ext (llama-kv-cells.h:45-52): {int32 x, int32 y, int32 tok} = 12 bytes
                ex_x, ex_y, ex_tok = rd.unpack("<iii")
                ext_list.append((ex_x, ex_y, ex_tok))
            if n_seq_id:
                rd.read(4 * n_seq_id)
        if s == 0:
            all_positions = pos_list
            if has_cell_ext:
                all_cell_ext = ext_list

        v_trans_u, n_layer, n_rot_k, n_rot_v = rd.unpack("<IIII")
        v_trans = v_trans_u != 0
        if n_layer != len(layers):
            raise ValueError(f"KV section n_layer={n_layer} != expected {len(layers)}")
        info["v_trans"] = v_trans
        info["n_rot_k"] = n_rot_k
        info["n_rot_v"] = n_rot_v

        for il in layers:
            k_type, k_size_row = rd.unpack("<iQ")
            info["k_types"][il] = k_type
            raw = rd.read(cell_count * k_size_row)
            cols = _infer_cols_from_row_bytes(k_type, k_size_row)
            arr = decode_ggml_rows(raw, cell_count, cols, k_type)
            if s == 0:
                k_out[il] = arr

        if expect_v:
            if not v_trans:
                for il in layers:
                    v_type, v_size_row = rd.unpack("<iQ")
                    info["v_types"][il] = v_type
                    raw = rd.read(cell_count * v_size_row)
                    cols = _infer_cols_from_row_bytes(v_type, v_size_row)
                    arr = decode_ggml_rows(raw, cell_count, cols, v_type)
                    if s == 0:
                        v_out[il] = arr
            else:
                for il in layers:
                    v_type, v_size_el, n_embd_v = rd.unpack("<iII")
                    info["v_types"][il] = v_type
                    raw = rd.read(n_embd_v * cell_count * v_size_el)
                    arr_t = decode_ggml_rows(raw, n_embd_v, cell_count, v_type)
                    if s == 0:
                        v_out[il] = np.ascontiguousarray(arr_t.T)

    if all_cell_ext:
        info["cell_ext"] = np.array(all_cell_ext, dtype=np.int32)
    return np.array(all_positions, dtype=np.int32), k_out, v_out, info


def _infer_cols_from_row_bytes(ggml_type: int, row_bytes: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return row_bytes // 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return row_bytes // 2
    if ggml_type == GGML_TYPE_Q8_0:
        if row_bytes % 34 != 0:
            raise ValueError(f"Invalid Q8_0 row_bytes={row_bytes}")
        return (row_bytes // 34) * 32
    raise ValueError(f"Unsupported GGML type {ggml_type}")


def parse_llama_state(
    data: bytes,
    spec: ModelStateSpec,
    *,
    has_ple_conv: bool = False,
    ple_layers: Sequence[int] | None = None,
    has_idx_section: bool | None = None,
    idx_has_v: bool = False,
    has_cell_ext: bool | None = None,
    rs_replay: bool = False,
) -> HybridReadingState:
    """Parse a `llama.cpp` Qwen4Exp state file (`GGSN` session v11 or `GGSQ` seq v4).

    Automatically handles:
      - `GGSN` (session file with `arch_str`) and `GGSQ` (sequence state file)
      - `mem_attn` (`v_trans=0` or `v_trans=1`, F32/F16/BF16/Q8_0, optional 12-byte `llama_kv_cell_ext`)
      - `mem_recr` (`r_l` `[CH, conv_k-1]` FP32 -> canonical `[conv_k-1, CH]` + HF V-heads,
        `s_l` `[H_v, S_v, S_k]` FP32 -> **128×128 per-head transpose** to canonical `[H_v, S_k, S_v]` + HF V-heads,
        optional `p_l` PLE conv rows on `ple_layers` — layer 1 only on Qwen4Exp)
      - Optional `mem_idx` (QSA indexer cache suffix)
    """
    if rs_replay:
        raise NotImplementedError(
            "rs_replay=True with pending spk/spv/spgb replay tensors is not supported; "
            "flush pending replay state before saving."
        )
    eff_cell_ext = spec.has_cell_ext if has_cell_ext is None else bool(has_cell_ext)
    eff_ple_layers = set(spec.ple_layers if ple_layers is None else (int(x) for x in ple_layers))

    rd = _BinReader(data)
    magic, version = rd.unpack("<II")
    if magic == LLAMA_SESSION_MAGIC:
        if version != LLAMA_SESSION_VERSION:
            raise ValueError(f"Unsupported GGSN session version {version} (expected {LLAMA_SESSION_VERSION})")
        fmt = "ggsn"
        (n_tok,) = rd.unpack("<I")
        tokens = np.frombuffer(rd.read(n_tok * 4), dtype="<i4").copy()
        arch_str = rd.read_string()
        seq_id = -1
    elif magic == LLAMA_STATE_SEQ_MAGIC:
        if version != LLAMA_STATE_SEQ_VERSION:
            raise ValueError(f"Unsupported GGSQ seq version {version} (expected {LLAMA_STATE_SEQ_VERSION})")
        fmt = "ggsq"
        (n_tok,) = rd.unpack("<I")
        tokens = np.frombuffer(rd.read(n_tok * 4), dtype="<i4").copy()
        arch_str = spec.arch
        seq_id = 0
    else:
        raise ValueError(f"Unknown llama.cpp state magic: 0x{magic:08x}")

    full_layers = spec.full_attn_layers
    gdn_layers = spec.gdn_layers

    # 1. mem_attn
    positions, raw_k, raw_v, attn_info = _read_llama_kv_section(
        rd, full_layers, expect_v=True, has_cell_ext=eff_cell_ext
    )
    n_cells = int(positions.shape[0])
    attn_k: dict[int, np.ndarray] = {}
    attn_v: dict[int, np.ndarray] = {}
    for il in full_layers:
        if il in raw_k:
            attn_k[il] = raw_k[il].reshape(n_cells, spec.n_kv_heads, spec.head_dim)
        if il in raw_v:
            attn_v[il] = raw_v[il].reshape(n_cells, spec.n_kv_heads, spec.head_dim)

    # 2. mem_recr
    (recr_cells,) = rd.unpack("<I")
    for _ in range(recr_cells):
        _rpos, r_n_seq = rd.unpack("<iI")
        if r_n_seq:
            rd.read(4 * r_n_seq)

    s_trans, n_layer_recr = rd.unpack("<II")
    if s_trans != 0:
        raise ValueError(f"Unsupported llama_memory_recurrent s_trans={s_trans} (expected 0)")
    if n_layer_recr != spec.n_layers:
        raise ValueError(f"mem_recr n_layer={n_layer_recr} != spec.n_layers={spec.n_layers}")

    gdn_conv: dict[int, np.ndarray] = {}
    ple_conv: dict[int, np.ndarray] = {}
    gdn_state: dict[int, np.ndarray] = {}

    q_dim = spec.gdn_n_k_heads * spec.gdn_head_dim
    k_dim = spec.gdn_n_k_heads * spec.gdn_head_dim
    v_offset = q_dim + k_dim

    for il in gdn_layers:
        r_type, r_size_row = rd.unpack("<iQ")
        raw_r = rd.read(recr_cells * r_size_row)
        if recr_cells > 0:
            r_cols = _infer_cols_from_row_bytes(r_type, r_size_row)
            r_arr = decode_ggml_rows(raw_r, recr_cells, r_cols, r_type)[0]
            # llama.cpp r_l: [CH, conv_k - 1] -> canonical [conv_k - 1, CH]
            r_ch_tap = r_arr.reshape(spec.gdn_conv_channels, spec.gdn_conv_tail)
            if spec.v_head_reorder:
                r_ch_tap = r_ch_tap.copy()
                r_ch_tap[v_offset:, :] = gguf_to_hf_v_heads(
                    r_ch_tap[v_offset:, :], 0, spec.gdn_n_k_heads, spec.gdn_n_v_heads
                )
            gdn_conv[il] = np.ascontiguousarray(r_ch_tap.T)
        else:
            gdn_conv[il] = np.zeros((spec.gdn_conv_tail, spec.gdn_conv_channels), dtype=np.float32)

        if has_ple_conv and il in eff_ple_layers:
            (p_size_row,) = rd.unpack("<Q")
            raw_p = rd.read(recr_cells * p_size_row)
            if recr_cells > 0:
                ple_conv[il] = np.frombuffer(raw_p, dtype="<f4").reshape(recr_cells, -1)[0].copy()

    for il in gdn_layers:
        s_type, s_size_row = rd.unpack("<iQ")
        raw_s = rd.read(recr_cells * s_size_row)
        if recr_cells > 0:
            s_cols = _infer_cols_from_row_bytes(s_type, s_size_row)
            s_arr = decode_ggml_rows(raw_s, recr_cells, s_cols, s_type)[0]
            # llama.cpp s_l: [H_v, S_v, S_k] (k_idx innermost) -> transpose last 2 axes -> [H_v, S_k, S_v]
            s_llama = s_arr.reshape(spec.gdn_n_v_heads, spec.gdn_head_dim, spec.gdn_head_dim)
            s_canon = np.ascontiguousarray(s_llama.transpose(0, 2, 1))
            if spec.v_head_reorder:
                s_canon = gguf_to_hf_v_heads(s_canon, 0, spec.gdn_n_k_heads, spec.gdn_n_v_heads)
            gdn_state[il] = s_canon
        else:
            gdn_state[il] = np.zeros(
                (spec.gdn_n_v_heads, spec.gdn_head_dim, spec.gdn_head_dim), dtype=np.float32
            )

    # 3. Optional mem_idx (QSA indexer suffix)
    idx_k: dict[int, np.ndarray] = {}
    idx_v: dict[int, np.ndarray] = {}
    should_read_idx = (rd.remaining > 0) if has_idx_section is None else has_idx_section
    if should_read_idx and rd.remaining > 0:
        _, idx_k, idx_v, _ = _read_llama_kv_section(
            rd, full_layers, expect_v=idx_has_v, has_cell_ext=eff_cell_ext
        )

    if rd.remaining != 0:
        raise ValueError(f"llama.cpp state has {rd.remaining} unread trailing bytes")

    cell_ext_arr = attn_info.pop("cell_ext", None)
    return HybridReadingState(
        spec=spec,
        tokens=tokens,
        attn_k=attn_k,
        attn_v=attn_v,
        gdn_state=gdn_state,
        gdn_conv=gdn_conv,
        ple_conv=ple_conv,
        idx_k=idx_k,
        idx_v=idx_v,
        positions=positions if n_cells > 0 else np.arange(len(tokens), dtype=np.int32),
        cell_ext=cell_ext_arr,
        meta={
            "source_format": fmt,
            "arch": arch_str,
            "seq_id": seq_id,
            "attn_info": attn_info,
            "recr_cells": recr_cells,
            "has_idx": bool(idx_k),
            "has_cell_ext": eff_cell_ext,
        },
    )


def serialize_llama_state(
    state: HybridReadingState,
    *,
    container: str = "ggsn",
    kv_type: int = GGML_TYPE_F16,
    v_trans: bool = False,
    include_idx: bool = True,
    has_cell_ext: bool | None = None,
    recr_cells: int | None = None,
    seq_id: int = -1,
) -> bytes:
    """Serialize canonical `HybridReadingState` to `llama.cpp` `GGSN` (v11) or `GGSQ` (v4) bytes.

    Applies the exact inverse layout transformations:
      - GDN `S`: HF grouped `[H_v, S_k, S_v]` -> llama.cpp tiled `[H_v, S_v, S_k]` (128×128 transpose!)
      - GDN `conv`: `[conv_k - 1, CH]` -> `[CH, conv_k - 1]` FP32 with tiled V-heads
      - Full-attn KV: `[n_tokens, NKV, HD]` -> `kv_type` (F16 / BF16 / F32 / Q8_0), optional `v_trans`
        and optional 12-byte `llama_kv_cell_ext` (`x, y, tok`)
      - Optional `mem_idx` suffix if present and `include_idx=True`
    """
    spec = state.spec
    eff_cell_ext = (
        (spec.has_cell_ext or state.cell_ext is not None)
        if has_cell_ext is None
        else bool(has_cell_ext)
    )
    buf = io.BytesIO()
    n_tok = state.n_tokens

    if container == "ggsn":
        buf.write(struct.pack("<III", LLAMA_SESSION_MAGIC, LLAMA_SESSION_VERSION, n_tok))
        buf.write(np.ascontiguousarray(state.tokens, dtype="<i4").tobytes())
        arch_b = spec.arch.encode("utf-8")
        buf.write(struct.pack("<I", len(arch_b)) + arch_b)
        eff_seq_id = -1
    elif container == "ggsq":
        buf.write(struct.pack("<III", LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_VERSION, n_tok))
        buf.write(np.ascontiguousarray(state.tokens, dtype="<i4").tobytes())
        eff_seq_id = 0 if seq_id < 0 else seq_id
    else:
        raise ValueError(f"Unsupported container {container!r} (want 'ggsn' or 'ggsq')")

    full_layers = spec.full_attn_layers
    gdn_layers = spec.gdn_layers
    positions = (
        state.positions
        if state.positions is not None and len(state.positions) == n_tok
        else np.arange(n_tok, dtype=np.int32)
    )

    # 1. mem_attn
    k_map = {
        il: state.attn_k.get(il, np.zeros((n_tok, spec.n_kv_heads, spec.head_dim), dtype=np.float32))
        for il in full_layers
    }
    v_map = {
        il: state.attn_v.get(il, np.zeros((n_tok, spec.n_kv_heads, spec.head_dim), dtype=np.float32))
        for il in full_layers
    }
    _write_llama_kv_section(
        buf,
        full_layers,
        k_map,
        v_map,
        positions,
        k_type=kv_type,
        v_type=kv_type,
        v_trans=v_trans,
        seq_id=eff_seq_id,
        has_cell_ext=eff_cell_ext,
        cell_ext=state.cell_ext,
        tokens=state.tokens,
    )

    # 2. mem_recr
    n_rc = (1 if n_tok > 0 else 0) if recr_cells is None else int(recr_cells)
    buf.write(struct.pack("<I", n_rc))
    for _ in range(n_rc):
        last_pos = int(positions[-1]) if len(positions) > 0 else 0
        if eff_seq_id == -1:
            buf.write(struct.pack("<iIi", last_pos, 1, 0))
        else:
            buf.write(struct.pack("<iI", last_pos, 0))

    buf.write(struct.pack("<II", 0, spec.n_layers))  # s_trans=0, n_layer

    q_dim = spec.gdn_n_k_heads * spec.gdn_head_dim
    k_dim = spec.gdn_n_k_heads * spec.gdn_head_dim
    v_offset = q_dim + k_dim

    for il in gdn_layers:
        r_row_bytes = spec.gdn_conv_channels * spec.gdn_conv_tail * 4
        buf.write(struct.pack("<iQ", GGML_TYPE_F32, r_row_bytes))
        if n_rc > 0:
            conv_canon = state.gdn_conv.get(
                il, np.zeros((spec.gdn_conv_tail, spec.gdn_conv_channels), dtype=np.float32)
            )
            r_ch_tap = np.ascontiguousarray(conv_canon.T, dtype=np.float32)  # [CH, conv_k - 1]
            if spec.v_head_reorder:
                r_ch_tap = r_ch_tap.copy()
                r_ch_tap[v_offset:, :] = hf_to_gguf_v_heads(
                    r_ch_tap[v_offset:, :], 0, spec.gdn_n_k_heads, spec.gdn_n_v_heads
                )
            row_bytes = np.ascontiguousarray(r_ch_tap, dtype="<f4").tobytes()
            for _ in range(n_rc):
                buf.write(row_bytes)
        if il in state.ple_conv:
            p_arr = np.ascontiguousarray(state.ple_conv[il], dtype="<f4")
            buf.write(struct.pack("<Q", p_arr.nbytes))
            for _ in range(n_rc):
                buf.write(p_arr.tobytes())

    for il in gdn_layers:
        s_row_bytes = spec.gdn_state_elems * 4
        buf.write(struct.pack("<iQ", GGML_TYPE_F32, s_row_bytes))
        if n_rc > 0:
            s_canon = state.gdn_state.get(
                il, np.zeros((spec.gdn_n_v_heads, spec.gdn_head_dim, spec.gdn_head_dim), dtype=np.float32)
            )
            s_work = (
                hf_to_gguf_v_heads(s_canon, 0, spec.gdn_n_k_heads, spec.gdn_n_v_heads)
                if spec.v_head_reorder
                else s_canon
            )
            # Canonical [H_v, S_k, S_v] -> llama.cpp [H_v, S_v, S_k] (128x128 per-head transpose!)
            s_llama = np.ascontiguousarray(s_work.transpose(0, 2, 1), dtype="<f4")
            row_bytes = s_llama.tobytes()
            for _ in range(n_rc):
                buf.write(row_bytes)

    # 3. Optional mem_idx (QSA indexer cache suffix)
    if include_idx and state.idx_k:
        _write_llama_kv_section(
            buf,
            full_layers,
            state.idx_k,
            state.idx_v,
            positions,
            k_type=kv_type,
            v_type=kv_type,
            v_trans=False,
            seq_id=eff_seq_id,
            has_cell_ext=eff_cell_ext,
            cell_ext=state.cell_ext,
            tokens=state.tokens,
        )

    return buf.getvalue()


def convert_llama_file_to_tfstate1(
    src_path: Path | str,
    dst_path: Path | str,
    spec: ModelStateSpec,
    *,
    target_sig: int = 0,
    target_shape: int = 0,
    has_mtp: bool = False,
    has_ple_conv: bool = False,
    has_cell_ext: bool | None = None,
) -> dict[str, Any]:
    """File-level converter: `llama.cpp` state (`GGSN`/`GGSQ`) -> PR #27 `TFSTATE1`."""
    raw = Path(src_path).read_bytes()
    st = parse_llama_state(raw, spec, has_ple_conv=has_ple_conv, has_cell_ext=has_cell_ext)
    out_bytes = serialize_tfstate1(st, sig=target_sig, shape=target_shape, has_mtp=has_mtp)
    out_p = Path(dst_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(out_bytes)
    return {
        "src": str(src_path),
        "dst": str(dst_path),
        "direction": "llama_to_tfstate1",
        "n_tokens": st.n_tokens,
        "src_bytes": len(raw),
        "dst_bytes": len(out_bytes),
        "gdn_transposed_per_head": True,
        "v_head_reordered": spec.v_head_reorder,
    }


def convert_tfstate1_file_to_llama(
    src_path: Path | str,
    dst_path: Path | str,
    spec: ModelStateSpec,
    *,
    container: str = "ggsn",
    kv_type: int = GGML_TYPE_F16,
    v_trans: bool = False,
    has_cell_ext: bool | None = None,
) -> dict[str, Any]:
    """File-level converter: PR #27 `TFSTATE1` -> `llama.cpp` state (`GGSN`/`GGSQ`)."""
    raw = Path(src_path).read_bytes()
    st = parse_tfstate1(raw, spec)
    out_bytes = serialize_llama_state(
        st, container=container, kv_type=kv_type, v_trans=v_trans, has_cell_ext=has_cell_ext
    )
    out_p = Path(dst_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(out_bytes)
    return {
        "src": str(src_path),
        "dst": str(dst_path),
        "direction": "tfstate1_to_llama",
        "n_tokens": st.n_tokens,
        "src_bytes": len(raw),
        "dst_bytes": len(out_bytes),
        "gdn_transposed_per_head": True,
        "v_head_reordered": spec.v_head_reorder,
    }


# ---------------------------------------------------------------------------
# Stage 1 state surgery & DroidSpeak per-layer drift diagnostics
# ---------------------------------------------------------------------------


def extract_kv_only_state(state: HybridReadingState) -> HybridReadingState:
    """Condition (iv): keep full-attention KV caches intact, clear GDN recurrent & conv states."""
    out = state.clone()
    for il in out.spec.gdn_layers:
        out.gdn_state[il] = np.zeros(
            (out.spec.gdn_n_v_heads, out.spec.gdn_head_dim, out.spec.gdn_head_dim), dtype=np.float32
        )
        out.gdn_conv[il] = np.zeros(
            (out.spec.gdn_conv_tail, out.spec.gdn_conv_channels), dtype=np.float32
        )
        if il in out.tf_extra_state_banks:
            out.tf_extra_state_banks[il].fill(0.0)
        if il in out.tf_extra_conv_banks:
            out.tf_extra_conv_banks[il].fill(0.0)
    out.meta["surgery"] = "kv_only_gdn_cleared"
    return out


def truncate_state_tail(state: HybridReadingState, drop_last_n: int) -> tuple[HybridReadingState, np.ndarray]:
    """Condition (iii): drop the last `drop_last_n` tokens from KV caches so B can re-read them.

    Returns `(truncated_state, tail_tokens_to_reread)`.
    """
    if drop_last_n < 0:
        raise ValueError(f"drop_last_n must be >= 0, got {drop_last_n}")
    n = state.n_tokens
    keep = max(0, n - drop_last_n)
    tail_tokens = np.array(state.tokens[keep:], copy=True)
    out = state.clone()
    out.tokens = np.array(state.tokens[:keep], copy=True)
    if out.positions is not None:
        out.positions = np.array(out.positions[:keep], copy=True)
    if out.cell_ext is not None:
        out.cell_ext = np.array(out.cell_ext[:keep], copy=True)
    for il in list(out.attn_k):
        out.attn_k[il] = np.array(out.attn_k[il][:keep], copy=True)
    for il in list(out.attn_v):
        out.attn_v[il] = np.array(out.attn_v[il][:keep], copy=True)
    for il in list(out.idx_k):
        out.idx_k[il] = np.array(out.idx_k[il][:keep], copy=True)
    for il in list(out.idx_v):
        out.idx_v[il] = np.array(out.idx_v[il][:keep], copy=True)
    if out.tf_mtp_k is not None:
        out.tf_mtp_k = np.array(out.tf_mtp_k[:keep], copy=True)
    if out.tf_mtp_v is not None:
        out.tf_mtp_v = np.array(out.tf_mtp_v[:keep], copy=True)
    out.meta["surgery"] = f"truncate_tail_{drop_last_n}"
    return out, tail_tokens


def apply_selective_layer_mask(
    source_state: HybridReadingState,
    target_native_state: HybridReadingState,
    recompute_layers: Sequence[int],
) -> HybridReadingState:
    """Condition (vi, DroidSpeak diagnostic): copy source A on kept layers, substitute target B on `recompute_layers`."""
    recompute_set = set(int(il) for il in recompute_layers)
    out = source_state.clone()
    for il in recompute_set:
        if il in target_native_state.attn_k:
            out.attn_k[il] = np.array(target_native_state.attn_k[il], copy=True)
        if il in target_native_state.attn_v:
            out.attn_v[il] = np.array(target_native_state.attn_v[il], copy=True)
        if il in target_native_state.gdn_state:
            out.gdn_state[il] = np.array(target_native_state.gdn_state[il], copy=True)
        if il in target_native_state.gdn_conv:
            out.gdn_conv[il] = np.array(target_native_state.gdn_conv[il], copy=True)
        if il in target_native_state.idx_k:
            out.idx_k[il] = np.array(target_native_state.idx_k[il], copy=True)
    out.meta["surgery"] = "droidspeak_selective_recompute"
    out.meta["recomputed_layers"] = sorted(recompute_set)
    return out


@dataclass
class LayerDriftStats:
    layer: int
    layer_type: str  # "full_attn" or "gdn"
    cosine_sim: float
    rel_l2_err: float
    max_abs_diff: float
    aux_cosine_sim: float      # V cosine for full_attn; conv cosine for gdn
    aux_rel_l2_err: float      # V rel_l2 for full_attn; conv rel_l2 for gdn
    worst_head_idx: int
    worst_head_rel_l2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "layer_type": self.layer_type,
            "cosine_sim": round(self.cosine_sim, 6),
            "rel_l2_err": round(self.rel_l2_err, 6),
            "max_abs_diff": round(self.max_abs_diff, 6),
            "aux_cosine_sim": round(self.aux_cosine_sim, 6),
            "aux_rel_l2_err": round(self.aux_rel_l2_err, 6),
            "worst_head_idx": self.worst_head_idx,
            "worst_head_rel_l2": round(self.worst_head_rel_l2, 6),
        }


def _cos_and_rel_l2(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if af.size == 0 or bf.size == 0:
        return 1.0, 0.0, 0.0
    diff = af - bf
    norm_a = float(np.linalg.norm(af))
    norm_b = float(np.linalg.norm(bf))
    norm_d = float(np.linalg.norm(diff))
    max_abs = float(np.max(np.abs(diff)))
    if norm_a < 1e-12 and norm_b < 1e-12:
        return 1.0, 0.0, max_abs
    cos = float(np.dot(af, bf) / max(norm_a * norm_b, 1e-30))
    cos = max(-1.0, min(1.0, cos))
    rel = norm_d / max(norm_b, 1e-12)
    return cos, rel, max_abs


def compute_layer_drift(
    state_a: HybridReadingState,
    state_b: HybridReadingState,
) -> dict[str, Any]:
    """Compute per-layer KV & GDN cosine/L2 drift between source A and target B (DroidSpeak diagnostic)."""
    spec = state_b.spec
    per_layer: list[LayerDriftStats] = []
    full_rels: list[float] = []
    gdn_rels: list[float] = []

    for il in range(spec.n_layers):
        if spec.is_full_attn(il):
            ka, kb = state_a.attn_k[il], state_b.attn_k[il]
            va, vb = state_a.attn_v[il], state_b.attn_v[il]
            k_cos, k_rel, k_max = _cos_and_rel_l2(ka, kb)
            v_cos, v_rel, v_max = _cos_and_rel_l2(va, vb)
            worst_h, worst_val = 0, -1.0
            for h in range(spec.n_kv_heads):
                _, hk, _ = _cos_and_rel_l2(ka[:, h, :], kb[:, h, :])
                _, hv, _ = _cos_and_rel_l2(va[:, h, :], vb[:, h, :])
                h_err = 0.5 * (hk + hv)
                if h_err > worst_val:
                    worst_val = h_err
                    worst_h = h
            combined_rel = 0.5 * (k_rel + v_rel)
            full_rels.append(combined_rel)
            per_layer.append(
                LayerDriftStats(
                    layer=il,
                    layer_type="full_attn",
                    cosine_sim=k_cos,
                    rel_l2_err=k_rel,
                    max_abs_diff=max(k_max, v_max),
                    aux_cosine_sim=v_cos,
                    aux_rel_l2_err=v_rel,
                    worst_head_idx=worst_h,
                    worst_head_rel_l2=worst_val,
                )
            )
        else:
            sa, sb = state_a.gdn_state[il], state_b.gdn_state[il]
            ca, cb = state_a.gdn_conv[il], state_b.gdn_conv[il]
            s_cos, s_rel, s_max = _cos_and_rel_l2(sa, sb)
            c_cos, c_rel, c_max = _cos_and_rel_l2(ca, cb)
            worst_h, worst_val = 0, -1.0
            for h in range(spec.gdn_n_v_heads):
                _, hs, _ = _cos_and_rel_l2(sa[h], sb[h])
                if hs > worst_val:
                    worst_val = hs
                    worst_h = h
            gdn_rels.append(s_rel)
            per_layer.append(
                LayerDriftStats(
                    layer=il,
                    layer_type="gdn",
                    cosine_sim=s_cos,
                    rel_l2_err=s_rel,
                    max_abs_diff=max(s_max, c_max),
                    aux_cosine_sim=c_cos,
                    aux_rel_l2_err=c_rel,
                    worst_head_idx=worst_h,
                    worst_head_rel_l2=worst_val,
                )
            )

    ranked = sorted(per_layer, key=lambda x: x.rel_l2_err, reverse=True)
    return {
        "n_layers": spec.n_layers,
        "mean_full_attn_rel_l2": round(float(np.mean(full_rels)) if full_rels else 0.0, 6),
        "mean_gdn_rel_l2": round(float(np.mean(gdn_rels)) if gdn_rels else 0.0, 6),
        "dominant_drift_family": (
            "gdn"
            if (float(np.mean(gdn_rels)) if gdn_rels else 0.0)
            >= (float(np.mean(full_rels)) if full_rels else 0.0)
            else "full_attn"
        ),
        "top_drifting_layers": [s.layer for s in ranked[:8]],
        "per_layer": [s.to_dict() for s in per_layer],
    }
