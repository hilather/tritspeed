#!/usr/bin/env python3
"""Export packed MiniCPM5 brew3bit (split320, sub4_postmerge_v1) to TritSpeed v2 GGUF.

Layout: Option A + W_gu=2 split-slice (`ffn_exp_map` I16 [320, 3]: gate, up, down)
Gears:
  - gear 0: GGML_TYPE_TQ1_0    (ID=34,  QK=256,  54 B/blk = 1.6875 bpw) for 1-plane matrices
  - gear 1: GGML_TYPE_TS_TQ2_0 (ID=206, QK=256, 108 B/blk = 3.3750 bpw) for 2-plane matrices
            4-byte aligned block layout:
              qs1[48] (0..47), qh1[4] (48..51),
              qs2[48] (52..99), qh2[4] (100..103),
              d1 fp16 LE (104..105), d2 fp16 LE (106..107)

Lossless against `packed_minicpm5.py:dequant_2p` (bit-identical fp32 weights across all
27 x 320 x 3 = 25,920 matrices). Zero wasted plane-2 rows across the 867 asym_up1p experts.
Total routed expert bytes: 4,854,878,208 B (4.855 GB, 44.0 MB smaller than compact r2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from safetensors import safe_open


# ---------------------------------------------------------------------------
# Constants & GGML/GGUF Binary ABI (TritSpeed v2 + GGML_TYPE_TS_TQ2_0 = 206)
# ---------------------------------------------------------------------------

GGUF_MAGIC = 0x46554747  # "GGUF" LE
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 16384  # 16 KiB offload-friendly alignment (§2 & §8)

EXPECTED_BUNDLE_SHA256 = "b5ede11d216ebb17bfec6f52252d969cd332bc0cde86aafe3a0011f5e2d33e97"
COMPACT_R2_EXPERT_BYTES = 4_898_843_136


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q8_0 = 8
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    IQ4_NL = 20
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    BF16 = 30
    TQ1_0 = 34
    Q2_0 = 42
    TS_LM9 = 200
    TS_LM16 = 201
    TS_TP2_0 = 202
    TS_PTQ1_0 = 203
    TS_PTQ2_0 = 204
    TS_V5_PLE = 205
    TS_TQ2_0 = 206


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


GGML_TYPE_TRAITS: dict[GGMLType, tuple[str, int, int]] = {
    GGMLType.F32: ("F32", 1, 4),
    GGMLType.F16: ("F16", 1, 2),
    GGMLType.Q4_0: ("Q4_0", 32, 18),
    GGMLType.Q8_0: ("Q8_0", 32, 34),
    GGMLType.Q4_K: ("Q4_K", 256, 144),
    GGMLType.Q5_K: ("Q5_K", 256, 176),
    GGMLType.Q6_K: ("Q6_K", 256, 210),
    GGMLType.IQ4_NL: ("IQ4_NL", 32, 18),
    GGMLType.I8: ("I8", 1, 1),
    GGMLType.I16: ("I16", 1, 2),
    GGMLType.I32: ("I32", 1, 4),
    GGMLType.I64: ("I64", 1, 8),
    GGMLType.BF16: ("BF16", 1, 2),
    GGMLType.TQ1_0: ("TQ1_0", 256, 54),
    GGMLType.Q2_0: ("Q2_0", 64, 18),
    GGMLType.TS_LM9: ("TS_LM9", 256, 106),
    GGMLType.TS_LM16: ("TS_LM16", 256, 130),
    GGMLType.TS_TP2_0: ("TS_TP2_0", 128, 68),
    GGMLType.TS_PTQ1_0: ("TS_PTQ1_0", 128, 28),
    GGMLType.TS_PTQ2_0: ("TS_PTQ2_0", 128, 56),
    GGMLType.TS_V5_PLE: ("TS_V5_PLE", 128, 0),
    GGMLType.TS_TQ2_0: ("TS_TQ2_0", 256, 108),
}

TS_GGUF_TYPE_REGISTRY_JSON = (
    '{"TQ1_0":{"id":34,"qk":256,"bytes":54},'
    '"TS_LM9":{"id":200,"qk":256,"bytes":106},'
    '"TS_LM16":{"id":201,"qk":256,"bytes":130},'
    '"TS_TP2_0":{"id":202,"qk":128,"bytes":68},'
    '"TS_PTQ1_0":{"id":203,"qk":128,"bytes":28},'
    '"TS_PTQ2_0":{"id":204,"qk":128,"bytes":56},'
    '"TS_V5_PLE":{"id":205,"qk":128,"bytes":0},'
    '"TS_TQ2_0":{"id":206,"qk":256,"bytes":108}}'
)

EXP_MAP_GEAR_IDS: dict[str, int] = {"tq1_0": 0, "tq2_0": 1}


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def ggml_row_nbytes(ggml_type: GGMLType, n_cols: int) -> int:
    _, qk, bsz = GGML_TYPE_TRAITS[ggml_type]
    if n_cols % qk != 0:
        raise ValueError(f"{ggml_type.name} requires innermost dim % {qk} == 0, got {n_cols}")
    return (n_cols // qk) * bsz


def ggml_tensor_nbytes(ggml_type: GGMLType, shape_np: Sequence[int]) -> int:
    n_cols = int(shape_np[-1])
    n_rows = 1
    for s in shape_np[:-1]:
        n_rows *= int(s)
    return n_rows * ggml_row_nbytes(ggml_type, n_cols)


# ---------------------------------------------------------------------------
# Fast Castagnoli CRC32C (for §8 offload manifest)
# ---------------------------------------------------------------------------

def _make_crc32c_table() -> np.ndarray:
    tbl = np.empty(256, dtype=np.uint32)
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
        tbl[i] = c
    return tbl


_CRC32C_TBL = _make_crc32c_table()


def crc32c_bytes(data: bytes | bytearray | memoryview | np.ndarray) -> int:
    arr = np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else np.ascontiguousarray(data).view(np.uint8).ravel()
    c = 0xFFFFFFFF
    tbl = _CRC32C_TBL
    for b in arr.tolist():
        c = int(tbl[(c ^ b) & 0xFF]) ^ (c >> 8)
    return (c ^ 0xFFFFFFFF) & 0xFFFFFFFF


_FAST_CRC32C_FN: Callable[[Any], int] | None = None


def _init_fast_crc32c() -> Callable[[Any], int]:
    global _FAST_CRC32C_FN
    if _FAST_CRC32C_FN is not None:
        return _FAST_CRC32C_FN
    try:
        import google_crc32c  # type: ignore
        _FAST_CRC32C_FN = lambda mv: int(google_crc32c.value(mv))
        return _FAST_CRC32C_FN
    except Exception:
        pass
    try:
        import ctypes
        import subprocess
        import tempfile
        so_path = Path(tempfile.gettempdir()) / "ts_minicpm5_crc32c.so"
        if not so_path.exists():
            c_src = r"""
#include <stdint.h>
#include <stddef.h>
static uint32_t tbl[256];
static int inited = 0;
static void init_tbl(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        tbl[i] = c;
    }
    inited = 1;
}
uint32_t ts_crc32c(const uint8_t * p, size_t n) {
    if (!inited) init_tbl();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}
"""
            c_path = so_path.with_suffix(".c")
            c_path.write_text(c_src)
            subprocess.run(["cc", "-O3", "-fPIC", "-shared", str(c_path), "-o", str(so_path)], check=True)
        lib = ctypes.CDLL(str(so_path))
        lib.ts_crc32c.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.ts_crc32c.restype = ctypes.c_uint32

        def _call_c(data: Any) -> int:
            arr = np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else np.ascontiguousarray(data).view(np.uint8).ravel()
            return int(lib.ts_crc32c(arr.ctypes.data, arr.nbytes))

        _FAST_CRC32C_FN = _call_c
        return _FAST_CRC32C_FN
    except Exception:
        tbl = _CRC32C_TBL.tolist()

        def _call_py(data: Any) -> int:
            buf = memoryview(data).cast("B").tobytes() if isinstance(data, np.ndarray) else bytes(data)
            c = 0xFFFFFFFF
            for b in buf:
                c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
            return (c ^ 0xFFFFFFFF) & 0xFFFFFFFF

        _FAST_CRC32C_FN = _call_py
        return _FAST_CRC32C_FN


def _try_fast_crc32c(data: bytes | bytearray | memoryview | np.ndarray) -> int:
    return _init_fast_crc32c()(data)


# ---------------------------------------------------------------------------
# Packing & Unpacking: 2-bit bundle, TQ1_0 (54 B), TS_TQ2_0 (108 B), Q8_0, Q6_K, BF16
# ---------------------------------------------------------------------------

def _fp16_le_bytes(sc: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(sc, dtype=np.dtype("<f2")).view(np.uint8).reshape(sc.shape + (2,))


def _bytes_to_fp16(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b, dtype=np.uint8).view(np.dtype("<f2")).reshape(b.shape[:-1])


def unpack_2bit_bundle(p_u8: np.ndarray) -> np.ndarray:
    """Decode bundle 2-bit packed bytes -> uint8 trit_idx in {0, 1, 2} (representing {-1, 0, +1}).
    Refuses unused 2-bit code 3!
    """
    arr = np.asarray(p_u8, dtype=np.uint8)
    s0 = arr & 3
    s1 = (arr >> 2) & 3
    s2 = (arr >> 4) & 3
    s3 = (arr >> 6) & 3
    if ((s0 == 3) | (s1 == 3) | (s2 == 3) | (s3 == 3)).any():
        raise RuntimeError("REFUSE: bundle 2-bit plane contains unused code 3")
    out = np.stack([s0, s1, s2, s3], axis=-1)
    return out.reshape(*arr.shape[:-1], arr.shape[-1] * 4)


def _pack_tq1_plane_52(trit_idx: np.ndarray) -> np.ndarray:
    """Pack uint8 trit_idx in {0, 1, 2} [..., nb, 256] -> uint8 [..., nb, 52] (qs[48] + qh[4])."""
    lead = trit_idx.shape[:-2]
    nb = trit_idx.shape[-2]
    w = trit_idx.astype(np.uint16, copy=False)
    out = np.empty((*lead, nb, 52), dtype=np.uint8)

    p0 = w[..., 0:160].reshape(*lead, nb, 5, 32)
    v0 = ((((p0[..., 0, :] * 3 + p0[..., 1, :]) * 3 + p0[..., 2, :]) * 3 + p0[..., 3, :]) * 3 + p0[..., 4, :])
    out[..., 0:32] = ((v0.astype(np.uint32) * 256 + 242) // 243).astype(np.uint8)

    p1 = w[..., 160:240].reshape(*lead, nb, 5, 16)
    v1 = ((((p1[..., 0, :] * 3 + p1[..., 1, :]) * 3 + p1[..., 2, :]) * 3 + p1[..., 3, :]) * 3 + p1[..., 4, :])
    out[..., 32:48] = ((v1.astype(np.uint32) * 256 + 242) // 243).astype(np.uint8)

    p2 = w[..., 240:256].reshape(*lead, nb, 4, 4)
    v2 = (((p2[..., 0, :] * 3 + p2[..., 1, :]) * 3 + p2[..., 2, :]) * 3 + p2[..., 3, :])
    out[..., 48:52] = (((v2.astype(np.uint32) * 3) * 256 + 242) // 243).astype(np.uint8)
    return out


def _unpack_tq1_plane_52(plane52: np.ndarray) -> np.ndarray:
    """Decode uint8 [..., nb, 52] -> uint8 trit_idx in {0, 1, 2} [..., nb, 256]."""
    lead = plane52.shape[:-2]
    nb = plane52.shape[-2]
    idx = np.empty((*lead, nb, 256), dtype=np.uint8)
    pow3 = (1, 3, 9, 27, 81)

    q0 = plane52[..., 0:32].astype(np.uint16)
    for n in range(5):
        idx[..., n * 32 : (n + 1) * 32] = ((((q0 * pow3[n]) & 0xFF) * 3) >> 8).astype(np.uint8)

    q1 = plane52[..., 32:48].astype(np.uint16)
    for n in range(5):
        idx[..., 160 + n * 16 : 160 + (n + 1) * 16] = ((((q1 * pow3[n]) & 0xFF) * 3) >> 8).astype(np.uint8)

    qh = plane52[..., 48:52].astype(np.uint16)
    for n in range(4):
        idx[..., 240 + n * 4 : 240 + (n + 1) * 4] = ((((qh * pow3[n]) & 0xFF) * 3) >> 8).astype(np.uint8)
    return idx


def pack_tq1_0(trit_idx: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    lead = trit_idx.shape[:-1]
    nb = trit_idx.shape[-1] // 256
    assert scales_f16.shape == (*lead, nb)
    out = np.empty((*lead, nb, 54), dtype=np.uint8)
    out[..., 0:52] = _pack_tq1_plane_52(trit_idx.reshape(*lead, nb, 256))
    out[..., 52:54] = _fp16_le_bytes(scales_f16)
    return out.reshape(*lead, nb * 54)


def dequant_tq1_0(raw: np.ndarray | bytes, shape: Sequence[int]) -> np.ndarray:
    lead = tuple(int(s) for s in shape[:-1])
    nb = int(shape[-1]) // 256
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8)
    blocks = buf.reshape(*lead, nb, 54)
    idx = _unpack_tq1_plane_52(blocks[..., 0:52])
    s1 = _bytes_to_fp16(blocks[..., 52:54]).astype(np.float32)
    t1 = idx.astype(np.float32) - 1.0
    return (t1 * s1[..., None]).reshape(shape)


def pack_ts_tq2_0(
    trit_idx1: np.ndarray,
    scales1_f16: np.ndarray,
    trit_idx2: np.ndarray,
    scales2_f16: np.ndarray,
) -> np.ndarray:
    """Pack two ternary planes + two raw fp16 scales into 4-byte aligned `block_ts_tq2_0` (108 B/256)."""
    lead = trit_idx1.shape[:-1]
    nb = trit_idx1.shape[-1] // 256
    assert trit_idx2.shape == trit_idx1.shape
    assert scales1_f16.shape == (*lead, nb) and scales2_f16.shape == (*lead, nb)
    out = np.empty((*lead, nb, 108), dtype=np.uint8)
    out[..., 0:52] = _pack_tq1_plane_52(trit_idx1.reshape(*lead, nb, 256))
    out[..., 52:104] = _pack_tq1_plane_52(trit_idx2.reshape(*lead, nb, 256))
    out[..., 104:106] = _fp16_le_bytes(scales1_f16)
    out[..., 106:108] = _fp16_le_bytes(scales2_f16)
    return out.reshape(*lead, nb * 108)


def dequant_ts_tq2_0(raw: np.ndarray | bytes, shape: Sequence[int]) -> np.ndarray:
    lead = tuple(int(s) for s in shape[:-1])
    nb = int(shape[-1]) // 256
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8)
    blocks = buf.reshape(*lead, nb, 108)
    idx1 = _unpack_tq1_plane_52(blocks[..., 0:52])
    idx2 = _unpack_tq1_plane_52(blocks[..., 52:104])
    s1 = _bytes_to_fp16(blocks[..., 104:106]).astype(np.float32)
    s2 = _bytes_to_fp16(blocks[..., 106:108]).astype(np.float32)
    t1 = idx1.astype(np.float32) - 1.0
    t2 = idx2.astype(np.float32) - 1.0
    # Match packed_minicpm5.py:dequant_2p exact float32 ops: t1 * s1 + t2 * s2
    return (t1 * s1[..., None] + t2 * s2[..., None]).reshape(shape)


def quantize_pack_q8_0(w: np.ndarray) -> np.ndarray:
    """Exact mainline llama.cpp block_q8_0 (34 B / 32 weights)."""
    wf = np.asarray(w, dtype=np.float32)
    assert wf.shape[-1] % 32 == 0, f"Q8_0 requires last dim % 32 == 0, got {wf.shape}"
    lead = wf.shape[:-1]
    nb = wf.shape[-1] // 32
    x = wf.reshape(*lead, nb, 32)
    amax = np.max(np.abs(x), axis=-1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    inv_d = np.where(df > 0.0, 1.0 / np.where(df > 0.0, df, 1.0), 0.0)
    # Match ggml quantize_row_q8_0_ref: roundf(x * id)
    q = np.clip(np.trunc(x * inv_d + np.where(x >= 0, 0.5, -0.5)), -127.0, 127.0).astype(np.int8)
    out = np.empty((*lead, nb, 34), dtype=np.uint8)
    out[..., 0:2] = _fp16_le_bytes(d)
    out[..., 2:34] = q.view(np.uint8)
    return out.reshape(*lead, nb * 34)


def quantize_pack_q6_k(w: np.ndarray, *, ls_iters: int = 2) -> np.ndarray:
    """Exact mainline block_q6_K (210 B / 256 weights) with 2-iter LS scale refinement."""
    wf = np.asarray(w, dtype=np.float32)
    assert wf.shape[-1] % 256 == 0, f"Q6_K requires last dim % 256 == 0, got {wf.shape}"
    lead = wf.shape[:-1]
    nb = wf.shape[-1] // 256
    x = wf.reshape(*lead, nb, 16, 16)
    sub_s = np.max(np.abs(x), axis=-1) / 31.0
    for _ in range(ls_iters):
        safe_s = np.where(sub_s > 1e-12, sub_s, 1.0)
        q_tmp = np.where(sub_s[..., None] > 1e-12, np.clip(np.rint(x / safe_s[..., None]), -32.0, 31.0), 0.0)
        den = np.sum(q_tmp * q_tmp, axis=-1)
        num = np.sum(x * q_tmp, axis=-1)
        sub_s = np.where(den > 0.0, np.abs(num) / np.maximum(den, 1.0), sub_s)
    d = (np.max(sub_s, axis=-1) / 127.0).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    sc = np.where(df > 0.0, np.clip(np.rint(sub_s / np.where(df > 0.0, df, 1.0)), 0, 127), 0).astype(np.int8)
    eff_s = (df * sc.astype(np.float32))[..., None]
    q = np.where(eff_s > 0.0, np.clip(np.rint(x / np.where(eff_s > 0.0, eff_s, 1.0)), -32, 31), 0).astype(np.int8)

    out = np.empty((*lead, nb, 210), dtype=np.uint8)
    L = (q.astype(np.int16) + 32).astype(np.uint8).reshape(*lead, nb, 2, 4, 32)
    ql = np.empty((*lead, nb, 2, 64), dtype=np.uint8)
    qh = np.empty((*lead, nb, 2, 32), dtype=np.uint8)
    ql[..., 0:32] = (L[..., 0, :] & 0x0F) | ((L[..., 2, :] & 0x0F) << 4)
    ql[..., 32:64] = (L[..., 1, :] & 0x0F) | ((L[..., 3, :] & 0x0F) << 4)
    qh[...] = (
        ((L[..., 0, :] >> 4) & 3)
        | (((L[..., 1, :] >> 4) & 3) << 2)
        | (((L[..., 2, :] >> 4) & 3) << 4)
        | (((L[..., 3, :] >> 4) & 3) << 6)
    )
    out[..., 0:128] = ql.reshape(*lead, nb, 128)
    out[..., 128:192] = qh.reshape(*lead, nb, 64)
    out[..., 192:208] = np.ascontiguousarray(sc, dtype=np.int8).view(np.uint8).reshape(*lead, nb, 16)
    out[..., 208:210] = _fp16_le_bytes(d)
    return out.reshape(*lead, nb * 210)


def tensor_to_bf16_bytes(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()


def tensor_to_f32_np(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy(), dtype=np.dtype("<f4"))


# ---------------------------------------------------------------------------
# Minimal Self-Contained GGUF v3 Writer & Reader (supports private type 206)
# ---------------------------------------------------------------------------

def _pack_gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_scalar(val: Any, vtype: GGUFValueType) -> bytes:
    if vtype == GGUFValueType.UINT8:
        return struct.pack("<B", int(val))
    if vtype == GGUFValueType.INT8:
        return struct.pack("<b", int(val))
    if vtype == GGUFValueType.UINT16:
        return struct.pack("<H", int(val))
    if vtype == GGUFValueType.INT16:
        return struct.pack("<h", int(val))
    if vtype == GGUFValueType.UINT32:
        return struct.pack("<I", int(val))
    if vtype == GGUFValueType.INT32:
        return struct.pack("<i", int(val))
    if vtype == GGUFValueType.FLOAT32:
        return struct.pack("<f", float(val))
    if vtype == GGUFValueType.BOOL:
        return struct.pack("<B", 1 if bool(val) else 0)
    if vtype == GGUFValueType.STRING:
        return _pack_gguf_string(str(val))
    if vtype == GGUFValueType.UINT64:
        return struct.pack("<Q", int(val))
    if vtype == GGUFValueType.INT64:
        return struct.pack("<q", int(val))
    if vtype == GGUFValueType.FLOAT64:
        return struct.pack("<d", float(val))
    raise ValueError(f"Unsupported scalar GGUFValueType: {vtype}")


def _pack_gguf_value(val: Any, vtype: GGUFValueType, sub_type: GGUFValueType | None = None) -> bytes:
    if vtype == GGUFValueType.ARRAY:
        assert sub_type is not None
        out = bytearray(struct.pack("<IQ", int(sub_type), len(val)))
        for item in val:
            out += _pack_gguf_scalar(item, sub_type)
        return bytes(out)
    return _pack_gguf_scalar(val, vtype)


@dataclass
class _TensorEntry:
    name: str
    shape_np: tuple[int, ...]
    ggml_type: GGMLType
    nbytes: int
    data: bytes | bytearray | np.ndarray | Callable[[Any], int]


class GGUFWriter:
    def __init__(self, alignment: int = DEFAULT_ALIGNMENT) -> None:
        assert alignment > 0 and (alignment & (alignment - 1)) == 0
        self.alignment = int(alignment)
        self._kv: list[tuple[str, GGUFValueType, Any, GGUFValueType | None]] = []
        self._kv_keys: set[str] = set()
        self._tensors: list[_TensorEntry] = []
        self._tensor_names: set[str] = set()
        self.add_uint32("general.alignment", self.alignment)

    def _add_kv(self, key: str, vtype: GGUFValueType, val: Any, sub_type: GGUFValueType | None = None) -> None:
        if key in self._kv_keys:
            self._kv = [
                (key, vtype, val, sub_type) if k == key else (k, vt, v, st)
                for (k, vt, v, st) in self._kv
            ]
        else:
            self._kv_keys.add(key)
            self._kv.append((key, vtype, val, sub_type))

    def add_uint32(self, key: str, val: int) -> None:
        self._add_kv(key, GGUFValueType.UINT32, int(val))

    def add_int32(self, key: str, val: int) -> None:
        self._add_kv(key, GGUFValueType.INT32, int(val))

    def add_float32(self, key: str, val: float) -> None:
        self._add_kv(key, GGUFValueType.FLOAT32, float(val))

    def add_bool(self, key: str, val: bool) -> None:
        self._add_kv(key, GGUFValueType.BOOL, bool(val))

    def add_string(self, key: str, val: str) -> None:
        self._add_kv(key, GGUFValueType.STRING, str(val))

    def add_array(self, key: str, vals: Sequence[Any], sub_type: GGUFValueType) -> None:
        self._add_kv(key, GGUFValueType.ARRAY, list(vals), sub_type=sub_type)

    def add_tensor(
        self,
        name: str,
        shape_np: Sequence[int],
        ggml_type: GGMLType,
        data: bytes | bytearray | np.ndarray | Callable[[Any], int],
    ) -> None:
        if name in self._tensor_names:
            raise ValueError(f"Duplicate tensor: {name}")
        shp = tuple(int(s) for s in shape_np)
        nbytes = ggml_tensor_nbytes(ggml_type, shp)
        if not callable(data):
            if isinstance(data, np.ndarray):
                arr = np.ascontiguousarray(data)
                if arr.nbytes != nbytes:
                    raise ValueError(f"{name}: ndarray nbytes {arr.nbytes} != {nbytes}")
                data = arr
            elif len(data) != nbytes:
                raise ValueError(f"{name}: bytes len {len(data)} != {nbytes}")
        self._tensor_names.add(name)
        self._tensors.append(_TensorEntry(name=name, shape_np=shp, ggml_type=ggml_type, nbytes=nbytes, data=data))

    def write(self, out_path: Path) -> dict[str, Any]:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        A = self.alignment
        zeros = bytes(min(A, 65536))

        def _pad(fp: Any, pos: int) -> int:
            rem = align_up(pos, A) - pos
            while rem > 0:
                c = zeros[:rem]
                fp.write(c)
                rem -= len(c)
            return align_up(pos, A)

        kv_buf = bytearray()
        for key, vtype, val, sub_type in self._kv:
            kv_buf += _pack_gguf_string(key)
            kv_buf += struct.pack("<I", int(vtype))
            kv_buf += _pack_gguf_value(val, vtype, sub_type=sub_type)

        ti_buf = bytearray()
        rel_off = 0
        rel_offsets: dict[str, int] = {}
        for t in self._tensors:
            ti_buf += _pack_gguf_string(t.name)
            ti_buf += struct.pack("<I", len(t.shape_np))
            for d in reversed(t.shape_np):
                ti_buf += struct.pack("<Q", int(d))
            ti_buf += struct.pack("<IQ", int(t.ggml_type), rel_off)
            rel_offsets[t.name] = rel_off
            rel_off = align_up(rel_off + t.nbytes, A)

        file_offsets: dict[str, int] = {}
        with open(out_path, "wb") as fp:
            fp.write(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(self._tensors), len(self._kv)))
            fp.write(kv_buf)
            fp.write(ti_buf)
            data_start = _pad(fp, fp.tell())
            for t in self._tensors:
                cur = fp.tell()
                exp = data_start + rel_offsets[t.name]
                if cur != exp:
                    raise RuntimeError(f"Alignment bug at {t.name}: {cur} != {exp}")
                file_offsets[t.name] = cur
                if callable(t.data):
                    written = t.data(fp)
                    if written != t.nbytes:
                        raise RuntimeError(f"Streamed {t.name} wrote {written} != {t.nbytes}")
                elif isinstance(t.data, np.ndarray):
                    fp.write(memoryview(t.data).cast("B"))
                else:
                    fp.write(t.data)
                _pad(fp, fp.tell())
            total_bytes = fp.tell()

        return {
            "path": str(out_path),
            "alignment": A,
            "data_start": data_start,
            "total_bytes": total_bytes,
            "num_tensors": len(self._tensors),
            "tensor_file_offsets": file_offsets,
        }


def read_gguf_header(path: Path) -> tuple[dict[str, tuple[GGUFValueType, Any, GGUFValueType | None]], dict[str, dict[str, Any]], int]:
    """Parse GGUF v3 header (KV + tensor table + data_start), supporting private type IDs."""
    with open(path, "rb") as fp:
        magic, ver, n_tensors, n_kv = struct.unpack("<IIQQ", fp.read(24))
        if magic != GGUF_MAGIC or ver != GGUF_VERSION:
            raise ValueError(f"Not GGUF v3: magic={hex(magic)} ver={ver}")

        def rd_str() -> str:
            (n,) = struct.unpack("<Q", fp.read(8))
            return fp.read(n).decode("utf-8")

        def rd_scalar(vt: GGUFValueType) -> Any:
            fmts = {
                GGUFValueType.UINT8: ("<B", 1),
                GGUFValueType.INT8: ("<b", 1),
                GGUFValueType.UINT16: ("<H", 2),
                GGUFValueType.INT16: ("<h", 2),
                GGUFValueType.UINT32: ("<I", 4),
                GGUFValueType.INT32: ("<i", 4),
                GGUFValueType.FLOAT32: ("<f", 4),
                GGUFValueType.BOOL: ("<B", 1),
                GGUFValueType.UINT64: ("<Q", 8),
                GGUFValueType.INT64: ("<q", 8),
                GGUFValueType.FLOAT64: ("<d", 8),
            }
            if vt == GGUFValueType.STRING:
                return rd_str()
            fmt, sz = fmts[vt]
            val = struct.unpack(fmt, fp.read(sz))[0]
            return bool(val) if vt == GGUFValueType.BOOL else val

        kv: dict[str, tuple[GGUFValueType, Any, GGUFValueType | None]] = {}
        for _ in range(n_kv):
            k = rd_str()
            vt = GGUFValueType(struct.unpack("<I", fp.read(4))[0])
            if vt == GGUFValueType.ARRAY:
                st = GGUFValueType(struct.unpack("<I", fp.read(4))[0])
                (cnt,) = struct.unpack("<Q", fp.read(8))
                arr = [rd_scalar(st) for _ in range(cnt)]
                kv[k] = (vt, arr, st)
            else:
                kv[k] = (vt, rd_scalar(vt), None)

        alignment = int(kv["general.alignment"][1]) if "general.alignment" in kv else 32
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            name = rd_str()
            (nd,) = struct.unpack("<I", fp.read(4))
            ne = [struct.unpack("<Q", fp.read(8))[0] for _ in range(nd)]
            shape_np = tuple(int(x) for x in reversed(ne))
            tid, rel_off = struct.unpack("<IQ", fp.read(12))
            gt = GGMLType(tid)
            tensors[name] = {
                "name": name,
                "shape_np": shape_np,
                "ne": tuple(int(x) for x in ne),
                "type": gt,
                "rel_offset": int(rel_off),
                "nbytes": ggml_tensor_nbytes(gt, shape_np),
            }
        data_start = align_up(fp.tell(), alignment)
        for info in tensors.values():
            info["file_offset"] = data_start + info["rel_offset"]
    return kv, tensors, data_start


# ---------------------------------------------------------------------------
# Rotation Signs (matching packed_minicpm5.py & Qwen4 tritspeed contract)
# ---------------------------------------------------------------------------

def make_rotation_signs(dim: int, seed: int) -> tuple[np.ndarray, str]:
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1, 1], size=dim).astype(np.int8)
    sha = hashlib.sha256(signs.tobytes()).hexdigest()
    return signs, sha


# ---------------------------------------------------------------------------
# HF Safetensors Loader + Body Quantizer
# ---------------------------------------------------------------------------

class HFShardReader:
    def __init__(self, hf_dir: Path) -> None:
        self.hf_dir = hf_dir
        idx_path = hf_dir / "model.safetensors.index.json"
        if idx_path.exists():
            self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            single = hf_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No safetensors found in {hf_dir}")
            with safe_open(str(single), framework="pt") as h:
                self.weight_map = {k: "model.safetensors" for k in h.keys()}
        self._handles: dict[str, Any] = {}

    def get(self, key: str) -> torch.Tensor:
        fname = self.weight_map[key]
        h = self._handles.get(fname)
        if h is None:
            h = safe_open(str(self.hf_dir / fname), framework="pt")
            self._handles[fname] = h
        return h.get_tensor(key)

    def keys(self) -> set[str]:
        return set(self.weight_map.keys())


def encode_body_tensor(t: torch.Tensor, target_type: GGMLType) -> np.ndarray:
    if target_type == GGMLType.F32:
        return tensor_to_f32_np(t)
    if target_type == GGMLType.BF16:
        return tensor_to_bf16_bytes(t)
    if target_type == GGMLType.Q8_0:
        return quantize_pack_q8_0(tensor_to_f32_np(t))
    if target_type == GGMLType.Q6_K:
        return quantize_pack_q6_k(tensor_to_f32_np(t))
    raise ValueError(f"Unsupported body target_type: {target_type}")


def load_tokenizer_kv(hf_dir: Path, template_gguf: Path | None) -> list[tuple[str, GGUFValueType, Any, GGUFValueType | None]]:
    """Load exact tokenizer.* and general.sampling/metadata KV fields from template GGUF or HF tokenizer."""
    if template_gguf is not None:
        kv, _, _ = read_gguf_header(template_gguf)
        out = []
        for k, (vt, val, st) in kv.items():
            if k.startswith("tokenizer.") or k in (
                "general.sampling.top_p",
                "general.sampling.temp",
                "general.name",
                "general.organization",
                "general.basename",
                "general.size_label",
                "general.license",
                "general.tags",
                "general.languages",
            ):
                out.append((k, vt, val, st))
        return out

    # Fallback: build tokenizer.* directly from HF tokenizer.json + tokenizer_config.json + chat_template.jinja
    tok_json = json.loads((hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((hf_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    vocab_dict: dict[str, int] = tok_json["model"]["vocab"]
    added_tokens = tok_json.get("added_tokens", [])
    max_id = max(max(vocab_dict.values()), max((int(a["id"]) for a in added_tokens), default=0))
    cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    vocab_size = max(int(cfg["vocab_size"]), max_id + 1)
    tokens = [""] * vocab_size
    token_types = [1] * vocab_size  # NORMAL=1
    for tok_str, tid in vocab_dict.items():
        tokens[int(tid)] = tok_str
    for a in added_tokens:
        tid = int(a["id"])
        tokens[tid] = a["content"]
        token_types[tid] = 3 if a.get("special", False) else 4  # CONTROL=3, USER_DEFINED=4
    for i in range(vocab_size):
        if tokens[i] == "" and i > max_id:
            tokens[i] = f"[PAD{i}]"
            token_types[i] = 6  # UNUSED=6
    merges_raw = tok_json["model"].get("merges", [])
    merges = [" ".join(m) if isinstance(m, (list, tuple)) else str(m) for m in merges_raw]

    out = [
        ("tokenizer.ggml.model", GGUFValueType.STRING, "gpt2", None),
        ("tokenizer.ggml.pre", GGUFValueType.STRING, "minicpm5", None),
        ("tokenizer.ggml.tokens", GGUFValueType.ARRAY, tokens, GGUFValueType.STRING),
        ("tokenizer.ggml.token_type", GGUFValueType.ARRAY, token_types, GGUFValueType.INT32),
        ("tokenizer.ggml.merges", GGUFValueType.ARRAY, merges, GGUFValueType.STRING),
        ("tokenizer.ggml.bos_token_id", GGUFValueType.UINT32, int(cfg.get("bos_token_id", 0)), None),
        ("tokenizer.ggml.eos_token_id", GGUFValueType.UINT32, int(cfg["eos_token_id"][0] if isinstance(cfg["eos_token_id"], list) else cfg["eos_token_id"]), None),
        ("tokenizer.ggml.padding_token_id", GGUFValueType.UINT32, int(cfg.get("pad_token_id", 1)), None),
        ("tokenizer.ggml.add_bos_token", GGUFValueType.BOOL, True, None),
        ("tokenizer.ggml.add_sep_token", GGUFValueType.BOOL, False, None),
        ("tokenizer.ggml.add_eos_token", GGUFValueType.BOOL, False, None),
        ("tokenizer.ggml.clean_spaces", GGUFValueType.BOOL, False, None),
    ]
    ct_path = hf_dir / "chat_template.jinja"
    if ct_path.exists():
        out.append(("tokenizer.chat_template", GGUFValueType.STRING, ct_path.read_text(encoding="utf-8"), None))
    elif "chat_template" in tok_cfg and tok_cfg["chat_template"]:
        out.append(("tokenizer.chat_template", GGUFValueType.STRING, str(tok_cfg["chat_template"]), None))
    return out


# ---------------------------------------------------------------------------
# Reference FP32 Dequant (bit-identical to packed_minicpm5.py:dequant_2p)
# ---------------------------------------------------------------------------

def ref_dequant_2p_np(p1_u8: np.ndarray, s1_f16: np.ndarray, p2_u8: np.ndarray, s2_f16: np.ndarray) -> np.ndarray:
    t1 = unpack_2bit_bundle(p1_u8).astype(np.float32) - 1.0
    t2 = unpack_2bit_bundle(p2_u8).astype(np.float32) - 1.0
    *lead, Out, In = t1.shape
    ng = s1_f16.shape[-1]
    g = In // ng
    w = (
        t1.reshape(*lead, Out, ng, g) * s1_f16.astype(np.float32)[..., None]
        + t2.reshape(*lead, Out, ng, g) * s2_f16.astype(np.float32)[..., None]
    )
    return w.reshape(*lead, Out, In)


# ---------------------------------------------------------------------------
# Self-Check (§4 Step 5 & §7 Test 1)
# ---------------------------------------------------------------------------

def verify_exported_gguf_lossless(
    gguf_path: Path,
    bundle_experts: dict[int, dict[str, Any]],
    n_experts: int,
    d_model: int,
    d_ff_exp: int,
    compute_crc: bool = True,
) -> dict[str, Any]:
    """Re-open written GGUF from disk and prove BIT-FOR-BIT FP32 equality across all 27x320x3 matrices."""
    t0 = time.perf_counter()
    kv, tensors, data_start = read_gguf_header(gguf_path)

    # Check required metadata
    assert kv["general.architecture"][1] == "minicpm5_moe"
    assert int(kv["minicpm5_moe.expert_feed_forward_length"][1]) == d_ff_exp
    assert int(kv["minicpm5_moe.expert_shared_feed_forward_length"][1]) == 512
    assert int(kv["general.alignment"][1]) == DEFAULT_ALIGNMENT
    assert kv["tritspeed.layout"][1] == "split_gear_fused"
    assert kv["tritspeed.layout_variant"][1] == "minicpm5_two_plane"
    assert kv["tritspeed.rot_mode"][1] == "signed_hadamard"

    gear_ids = json.loads(kv["tritspeed.exp_map_gear_ids"][1])
    gid_tq1 = int(gear_ids["tq1_0"])
    gid_tq2 = int(gear_ids["tq2_0"])

    total_mats = 0
    exact_mats = 0
    sha_ref_all = hashlib.sha256()
    sha_gguf_all = hashlib.sha256()
    expert_manifest_layers: dict[str, Any] = {}

    with open(gguf_path, "rb") as fp:
        for li in sorted(bundle_experts.keys()):
            ed = bundle_experts[li]
            em_info = tensors[f"blk.{li}.ffn_exp_map"]
            assert em_info["shape_np"] == (3, n_experts), f"Bad exp_map shape {em_info['shape_np']}"
            fp.seek(em_info["file_offset"])
            exp_map = np.frombuffer(fp.read(em_info["nbytes"]), dtype=np.dtype("<i2")).reshape(3, n_experts)

            # Read raw gear tensors for this layer once from disk
            raw_tensors: dict[str, tuple[dict[str, Any], memoryview]] = {}
            for base_name in (
                f"blk.{li}.ffn_gate_up_exps.tq1_0",
                f"blk.{li}.ffn_gate_up_exps.tq2_0",
                f"blk.{li}.ffn_down_exps.tq1_0",
                f"blk.{li}.ffn_down_exps.tq2_0",
            ):
                if base_name in tensors:
                    info = tensors[base_name]
                    fp.seek(info["file_offset"])
                    raw_tensors[base_name] = (info, memoryview(fp.read(info["nbytes"])))

            layer_exp_entries = []
            for name, row_idx, out_dim, in_dim, prefix in (
                ("gate", 0, d_ff_exp, d_model, f"blk.{li}.ffn_gate_up_exps"),
                ("up", 1, d_ff_exp, d_model, f"blk.{li}.ffn_gate_up_exps"),
                ("down", 2, d_model, d_ff_exp, f"blk.{li}.ffn_down_exps"),
            ):
                p1 = ed["packed_p1"][name].numpy()
                s1 = ed["scales_p1"][name].numpy()
                p2 = ed["packed_p2"][name].numpy()
                s2 = ed["scales_p2"][name].numpy()
                ref_all = ref_dequant_2p_np(p1, s1, p2, s2)  # [E, out_dim, in_dim] fp32

                for e in range(n_experts):
                    code = int(exp_map[row_idx, e])
                    gid = (code >> 12) & 0x7
                    loc = code & 0xFFF
                    if gid == gid_tq1:
                        tkey = f"{prefix}.tq1_0"
                        info, mv = raw_tensors[tkey]
                        slice_bytes = ggml_tensor_nbytes(GGMLType.TQ1_0, (out_dim, in_dim))
                        sl = mv[loc * slice_bytes : (loc + 1) * slice_bytes]
                        dec = dequant_tq1_0(sl, (out_dim, in_dim))
                    elif gid == gid_tq2:
                        tkey = f"{prefix}.tq2_0"
                        info, mv = raw_tensors[tkey]
                        slice_bytes = ggml_tensor_nbytes(GGMLType.TS_TQ2_0, (out_dim, in_dim))
                        sl = mv[loc * slice_bytes : (loc + 1) * slice_bytes]
                        dec = dequant_ts_tq2_0(sl, (out_dim, in_dim))
                    else:
                        raise RuntimeError(f"Unknown gear id {gid} at L{li} e{e} {name}")

                    ref_e = ref_all[e]
                    # Check BIT-FOR-BIT equality on raw IEEE-754 uint32 representation
                    # Note: (-0.0f vs +0.0f) normalize signed zero only if numerically equal, check strict first
                    ref_u32 = ref_e.view(np.uint32)
                    dec_u32 = dec.view(np.uint32)
                    if not np.array_equal(ref_u32, dec_u32):
                        # Check if difference is strictly -0.0 vs +0.0
                        if not np.array_equal(ref_e, dec):
                            max_diff = float(np.max(np.abs(ref_e - dec)))
                            raise RuntimeError(
                                f"SELF-CHECK FAILED at L{li} e{e} {name}: max_abs={max_diff:.6e}"
                            )
                    exact_mats += 1
                    total_mats += 1
                    sha_ref_all.update(ref_e.tobytes())
                    sha_gguf_all.update(dec.tobytes())

            # Build per-expert §8 manifest entries for this layer
            for e in range(n_experts):
                e_bytes = 0
                slices_meta = {}
                for name, row_idx, out_dim, in_dim, prefix in (
                    ("gate", 0, d_ff_exp, d_model, f"blk.{li}.ffn_gate_up_exps"),
                    ("up", 1, d_ff_exp, d_model, f"blk.{li}.ffn_gate_up_exps"),
                    ("down", 2, d_model, d_ff_exp, f"blk.{li}.ffn_down_exps"),
                ):
                    code = int(exp_map[row_idx, e])
                    gid = (code >> 12) & 0x7
                    loc = code & 0xFFF
                    gname = "tq1_0" if gid == gid_tq1 else "tq2_0"
                    gtype = GGMLType.TQ1_0 if gid == gid_tq1 else GGMLType.TS_TQ2_0
                    tkey = f"{prefix}.{gname}"
                    info, mv = raw_tensors[tkey]
                    sb = ggml_tensor_nbytes(gtype, (out_dim, in_dim))
                    off = info["file_offset"] + loc * sb
                    entry = {"gear": gname, "loc": loc, "offset": off, "bytes": sb}
                    if compute_crc:
                        entry["crc32c"] = f"{_try_fast_crc32c(mv[loc * sb : (loc + 1) * sb]):08x}"
                    slices_meta[name] = entry
                    e_bytes += sb
                layer_exp_entries.append({"expert": e, "total_bytes": e_bytes, "slices": slices_meta})
            expert_manifest_layers[str(li)] = layer_exp_entries

    assert sha_ref_all.hexdigest() == sha_gguf_all.hexdigest(), "Decoded FP32 SHA-256 mismatch!"
    dt = time.perf_counter() - t0
    return {
        "verdict": "PASS",
        "matrices_checked": total_mats,
        "matrices_bit_exact": exact_mats,
        "decoded_fp32_sha256": sha_gguf_all.hexdigest(),
        "verify_seconds": round(dt, 2),
        "expert_manifest_layers": expert_manifest_layers,
    }


# ---------------------------------------------------------------------------
# Main Export Pipeline
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, type=Path, help="Path to s4_klmckp_ptq303_fable_postmerge.pt")
    ap.add_argument("--hf-row", required=True, type=Path, help="Path to split320 HF model directory")
    ap.add_argument("--out", required=True, type=Path, help="Output GGUF path")
    ap.add_argument("--body-variant", choices=("bf16", "q8_q6k"), required=True, help="Variant 1 (bf16) or Variant 2 (q8_q6k)")
    ap.add_argument("--template-gguf", type=Path, default=None, help="Optional template GGUF for exact tokenizer KV copy")
    ap.add_argument("--expected-sha256", default=EXPECTED_BUNDLE_SHA256)
    ap.add_argument("--skip-bundle-sha256", action="store_true", help="Skip bundle sha256 check (testing only)")
    ap.add_argument("--skip-self-check", action="store_true", help="Skip post-write self-check")
    ap.add_argument("--no-crc", action="store_true", help="Skip per-slice CRC32C in manifest")
    ap.add_argument("--manifest-out", type=Path, default=None, help="Optional path for §8 expert-manifest JSON (default: <out>.expert-manifest.json)")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()

    # 1. Verify bundle sha256 & schema (§1.1, §4)
    if not args.skip_bundle_sha256:
        h = hashlib.sha256()
        with open(args.bundle, "rb") as fp:
            for chunk in iter(lambda: fp.read(16 * 1024 * 1024), b""):
                h.update(chunk)
        got_sha = h.hexdigest()
        if got_sha != args.expected_sha256:
            raise SystemExit(f"REFUSE: bundle sha256 {got_sha} != expected {args.expected_sha256}")
        print(f"[check] bundle sha256 OK: {got_sha}", flush=True)

    bundle = torch.load(str(args.bundle), map_location="cpu", weights_only=True, mmap=True)
    if bundle.get("format_version") != "sub4_postmerge_v1" or int(bundle.get("split_width", 0)) != 2:
        raise SystemExit(f"REFUSE: bad bundle format_version={bundle.get('format_version')!r} split_width={bundle.get('split_width')!r}")
    if bundle.get("rot_mode") != "r2048_r256":
        raise SystemExit(f"REFUSE: bad rot_mode={bundle.get('rot_mode')!r}")
    rot_seeds = bundle.get("rot_seeds") or {}
    seed_in = int(rot_seeds.get("in_2048", 404))
    seed_mid = int(rot_seeds.get("mid_256", 505))
    bundle_experts: dict[int, dict[str, Any]] = bundle["experts"]

    # 2. Verify HF row config (§1.2, §4)
    cfg = json.loads((args.hf_row / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") != "minicpm5_moe":
        raise SystemExit(f"REFUSE: HF model_type={cfg.get('model_type')!r} != 'minicpm5_moe'")
    n_layers = int(cfg["num_hidden_layers"])
    d_model = int(cfg["hidden_size"])
    d_ff_dense = int(cfg["intermediate_size"])
    d_ff_exp = int(cfg["moe_intermediate_size"])
    n_experts = int(cfg["n_routed_experts"])
    n_exp_used = int(cfg["num_experts_per_tok"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", d_model // n_head))
    n_dense_lead = int(cfg["first_k_dense_replace"])
    n_shared = int(cfg["n_shared_experts"])
    vocab_size = int(cfg["vocab_size"])
    routed_scale = float(cfg["routed_scaling_factor"])
    rms_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    max_pos = int(cfg["max_position_embeddings"])

    if (n_layers, d_model, d_ff_exp, n_experts, n_exp_used) != (28, 2048, 256, 320, 32):
        raise SystemExit(f"REFUSE: unexpected MiniCPM5 shapes {(n_layers, d_model, d_ff_exp, n_experts, n_exp_used)}")
    expected_moe_layers = list(range(n_dense_lead, n_layers))
    if sorted(bundle_experts.keys()) != expected_moe_layers:
        raise SystemExit(f"REFUSE: bundle layers {sorted(bundle_experts.keys())} != {expected_moe_layers}")

    hf = HFShardReader(args.hf_row)
    # Infer shared expert width from HF safetensors
    shexp_w = hf.get(f"model.layers.{n_dense_lead}.mlp.shared_experts.gate_proj.weight")
    d_ff_shexp = int(shexp_w.shape[0])
    assert d_ff_shexp == 512, f"Expected shared expert width 512, got {d_ff_shexp}"
    print(
        f"[config] minicpm5_moe L={n_layers} (dense={n_dense_lead}, moe={len(expected_moe_layers)}) "
        f"D={d_model} E={n_experts} K={n_exp_used} I_exp={d_ff_exp} I_shexp={d_ff_shexp} variant={args.body_variant}",
        flush=True,
    )

    # 3. Rotation signs
    rot_in_signs, rot_in_sha = make_rotation_signs(d_model, seed_in)
    rot_mid_signs, rot_mid_sha = make_rotation_signs(d_ff_exp, seed_mid)
    print(f"[rot] R{d_model} (seed={seed_in}) sha256={rot_in_sha}", flush=True)
    print(f"[rot] R{d_ff_exp} (seed={seed_mid}) sha256={rot_mid_sha}", flush=True)

    # 4. Initialize GGUF writer & metadata (§2)
    w = GGUFWriter(alignment=DEFAULT_ALIGNMENT)
    w.add_string("general.architecture", "minicpm5_moe")
    w.add_string("general.type", "model")
    w.add_uint32("general.quantization_version", 2)
    w.add_uint32("general.file_type", 32 if args.body_variant == "bf16" else 7)  # 32=MOSTLY_BF16, 7=MOSTLY_Q8_0

    for k, vt, val, st in load_tokenizer_kv(args.hf_row, args.template_gguf):
        if vt == GGUFValueType.ARRAY:
            assert st is not None
            w.add_array(k, val, st)
        else:
            w._add_kv(k, vt, val, st)

    # Arch hparams (exact match to upstream minicpm5-moe.cpp + new expert_shared_feed_forward_length)
    w.add_uint32("minicpm5_moe.block_count", n_layers)
    w.add_uint32("minicpm5_moe.context_length", max_pos)
    w.add_uint32("minicpm5_moe.embedding_length", d_model)
    w.add_uint32("minicpm5_moe.feed_forward_length", d_ff_dense)
    w.add_uint32("minicpm5_moe.attention.head_count", n_head)
    w.add_uint32("minicpm5_moe.attention.head_count_kv", n_head_kv)
    w.add_uint32("minicpm5_moe.attention.key_length", head_dim)
    w.add_uint32("minicpm5_moe.attention.value_length", head_dim)
    w.add_float32("minicpm5_moe.attention.layer_norm_rms_epsilon", rms_eps)
    w.add_float32("minicpm5_moe.rope.freq_base", rope_theta)
    w.add_uint32("minicpm5_moe.rope.dimension_count", head_dim)
    w.add_uint32("minicpm5_moe.vocab_size", vocab_size)
    w.add_uint32("minicpm5_moe.leading_dense_block_count", n_dense_lead)
    w.add_uint32("minicpm5_moe.expert_count", n_experts)
    w.add_uint32("minicpm5_moe.expert_used_count", n_exp_used)
    w.add_uint32("minicpm5_moe.expert_feed_forward_length", d_ff_exp)
    w.add_uint32("minicpm5_moe.expert_shared_count", n_shared)
    w.add_uint32("minicpm5_moe.expert_shared_feed_forward_length", d_ff_shexp)
    w.add_bool("minicpm5_moe.expert_weights_norm", bool(cfg.get("norm_topk_prob", True)))
    w.add_float32("minicpm5_moe.expert_weights_scale", routed_scale)

    # TritSpeed v2 metadata
    w.add_uint32("tritspeed.format_version", 2)
    w.add_string("tritspeed.type_registry", TS_GGUF_TYPE_REGISTRY_JSON)
    w.add_string("tritspeed.layout", "split_gear_fused")
    w.add_string("tritspeed.layout_variant", "minicpm5_two_plane")
    w.add_bool("tritspeed.gate_up_fused", True)
    w.add_string("tritspeed.rot_mode", "signed_hadamard")
    w.add_uint32("tritspeed.rot_in_dim", d_model)
    w.add_uint32("tritspeed.rot_mid_dim", d_ff_exp)
    w.add_string("tritspeed.rot_in_sha256", rot_in_sha)
    w.add_string("tritspeed.rot_mid_sha256", rot_mid_sha)
    w.add_string("tritspeed.exp_map_gear_ids", json.dumps(EXP_MAP_GEAR_IDS, separators=(",", ":")))
    w.add_string("tritspeed.source_bundle_sha256", args.expected_sha256)
    w.add_string("tritspeed.body_variant", args.body_variant)

    # Rotation sign tensors
    w.add_tensor("tritspeed.rot_in_signs", (d_model,), GGMLType.I8, rot_in_signs)
    w.add_tensor("tritspeed.rot_mid_signs", (d_ff_exp,), GGMLType.I8, rot_mid_signs)

    # Byte accounting per tensor family
    family_bytes: dict[str, int] = {
        "routed_experts_tq1_0": 0,
        "routed_experts_ts_tq2_0": 0,
        "routed_exp_map": 0,
        "rot_signs": d_model + d_ff_exp,
        "token_embd": 0,
        "output": 0,
        "attention": 0,
        "dense_l0": 0,
        "shared_experts": 0,
        "routers_and_biases": 0,
        "norms": 0,
    }

    # Body target dtypes per variant
    if args.body_variant == "bf16":
        t_embd_type = GGMLType.BF16
        t_out_type = GGMLType.BF16
        t_attn_type = GGMLType.BF16
        t_dense_type = GGMLType.BF16
        t_shexp_type = GGMLType.BF16
    else:
        # Variant 2: Q8_0 attention, shared expert, L0 dense, token_embd; Q6_K output table; F32 routers & norms
        t_embd_type = GGMLType.Q8_0
        t_out_type = GGMLType.Q6_K
        t_attn_type = GGMLType.Q8_0
        t_dense_type = GGMLType.Q8_0
        t_shexp_type = GGMLType.Q8_0

    def add_body(gguf_name: str, tensor: torch.Tensor, gtype: GGMLType, family: str) -> None:
        shp = tuple(int(x) for x in tensor.shape)
        raw = encode_body_tensor(tensor, gtype)
        w.add_tensor(gguf_name, shp, gtype, raw)
        family_bytes[family] += ggml_tensor_nbytes(gtype, shp)

    # 5. Global body tensors
    print("[export] encoding global tensors (token_embd, output_norm, output)...", flush=True)
    add_body("token_embd.weight", hf.get("model.embed_tokens.weight"), t_embd_type, "token_embd")
    add_body("output_norm.weight", hf.get("model.norm.weight"), GGMLType.F32, "norms")
    add_body("output.weight", hf.get("lm_head.weight"), t_out_type, "output")

    # 6. Per-layer body + packed split-gear W_gu=2 routed experts
    layer_stats: list[dict[str, Any]] = []
    for il in range(n_layers):
        p = f"model.layers.{il}."
        add_body(f"blk.{il}.attn_norm.weight", hf.get(f"{p}input_layernorm.weight"), GGMLType.F32, "norms")
        add_body(f"blk.{il}.ffn_norm.weight", hf.get(f"{p}post_attention_layernorm.weight"), GGMLType.F32, "norms")

        # Attention: MiniCPM5 q_proj packs [n_head, 2 * head_dim, hidden] interleaved per head (query, gate)
        q_raw = hf.get(f"{p}self_attn.q_proj.weight")
        assert tuple(q_raw.shape) == (n_head * 2 * head_dim, d_model), f"Unexpected q_proj shape {q_raw.shape}"
        q_part, gate_part = q_raw.reshape(n_head, 2 * head_dim, d_model).chunk(2, dim=1)
        q_part = q_part.reshape(n_head * head_dim, d_model).contiguous()
        gate_part = gate_part.reshape(n_head * head_dim, d_model).contiguous()
        add_body(f"blk.{il}.attn_q.weight", q_part, t_attn_type, "attention")
        add_body(f"blk.{il}.attn_gate.weight", gate_part, t_attn_type, "attention")
        add_body(f"blk.{il}.attn_k.weight", hf.get(f"{p}self_attn.k_proj.weight"), t_attn_type, "attention")
        add_body(f"blk.{il}.attn_v.weight", hf.get(f"{p}self_attn.v_proj.weight"), t_attn_type, "attention")
        add_body(f"blk.{il}.attn_output.weight", hf.get(f"{p}self_attn.o_proj.weight"), t_attn_type, "attention")

        if il < n_dense_lead:
            add_body(f"blk.{il}.ffn_gate.weight", hf.get(f"{p}mlp.gate_proj.weight"), t_dense_type, "dense_l0")
            add_body(f"blk.{il}.ffn_up.weight", hf.get(f"{p}mlp.up_proj.weight"), t_dense_type, "dense_l0")
            add_body(f"blk.{il}.ffn_down.weight", hf.get(f"{p}mlp.down_proj.weight"), t_dense_type, "dense_l0")
            print(f"[export] blk.{il:2d} (dense) done", flush=True)
            continue

        # MoE router (always F32) & shared expert
        add_body(f"blk.{il}.ffn_gate_inp.weight", hf.get(f"{p}mlp.gate.weight"), GGMLType.F32, "routers_and_biases")
        add_body(f"blk.{il}.exp_probs_b.bias", hf.get(f"{p}mlp.gate.e_score_correction_bias"), GGMLType.F32, "routers_and_biases")
        add_body(f"blk.{il}.ffn_gate_shexp.weight", hf.get(f"{p}mlp.shared_experts.gate_proj.weight"), t_shexp_type, "shared_experts")
        add_body(f"blk.{il}.ffn_up_shexp.weight", hf.get(f"{p}mlp.shared_experts.up_proj.weight"), t_shexp_type, "shared_experts")
        add_body(f"blk.{il}.ffn_down_shexp.weight", hf.get(f"{p}mlp.shared_experts.down_proj.weight"), t_shexp_type, "shared_experts")

        # Routed experts from bundle (W_gu=2: row 0 = gate, row 1 = up, row 2 = down)
        ed = bundle_experts[il]
        exp_map = np.empty((3, n_experts), dtype=np.dtype("<i2"))

        gu_tq1_slices: list[np.ndarray] = []
        gu_tq2_slices: list[np.ndarray] = []
        dn_tq1_slices: list[np.ndarray] = []
        dn_tq2_slices: list[np.ndarray] = []

        for name, row_idx, out_dim, in_dim, is_dn in (
            ("gate", 0, d_ff_exp, d_model, False),
            ("up", 1, d_ff_exp, d_model, False),
            ("down", 2, d_model, d_ff_exp, True),
        ):
            p1_u8 = ed["packed_p1"][name].numpy()
            s1_f16 = ed["scales_p1"][name].numpy()
            p2_u8 = ed["packed_p2"][name].numpy()
            s2_f16 = ed["scales_p2"][name].numpy()
            assert p1_u8.shape == (n_experts, out_dim, in_dim // 4)
            assert p2_u8.shape == p1_u8.shape
            assert s1_f16.shape == (n_experts, out_dim, in_dim // 256)
            assert s2_f16.shape == s1_f16.shape

            t1_all = unpack_2bit_bundle(p1_u8)  # refuses code 3!
            t2_all = unpack_2bit_bundle(p2_u8)  # refuses code 3!

            # Determine 1-plane vs 2-plane per expert matrix (assert zero partial matrices!)
            p2_nz_row = (t2_all != 1).any(axis=-1)  # [E, out_dim]
            row_cnt = p2_nz_row.sum(axis=-1)
            if ((row_cnt > 0) & (row_cnt < out_dim)).any():
                raise RuntimeError(f"Unexpected partial plane-2 matrix at blk.{il} {name}")
            is_2p = (row_cnt == out_dim)
            # Also confirm s2 == 0 on all 1-plane matrices
            if (s2_f16[~is_2p] != 0).any():
                raise RuntimeError(f"Nonzero s2 on 1-plane matrix at blk.{il} {name}")

            # Vectorized pack per gear group
            idx_1p = np.flatnonzero(~is_2p)
            idx_2p = np.flatnonzero(is_2p)

            packed_1p = pack_tq1_0(t1_all[idx_1p], s1_f16[idx_1p]) if len(idx_1p) else None
            packed_2p = pack_ts_tq2_0(t1_all[idx_2p], s1_f16[idx_2p], t2_all[idx_2p], s2_f16[idx_2p]) if len(idx_2p) else None

            tq1_list = dn_tq1_slices if is_dn else gu_tq1_slices
            tq2_list = dn_tq2_slices if is_dn else gu_tq2_slices

            for k_i, e in enumerate(idx_1p.tolist()):
                loc = len(tq1_list)
                assert loc < 4095, f"loc {loc} exceeds 12-bit map"
                exp_map[row_idx, e] = np.int16((EXP_MAP_GEAR_IDS["tq1_0"] << 12) | loc)
                tq1_list.append(packed_1p[k_i])

            for k_i, e in enumerate(idx_2p.tolist()):
                loc = len(tq2_list)
                assert loc < 4095, f"loc {loc} exceeds 12-bit map"
                exp_map[row_idx, e] = np.int16((EXP_MAP_GEAR_IDS["tq2_0"] << 12) | loc)
                tq2_list.append(packed_2p[k_i])

        w.add_tensor(f"blk.{il}.ffn_exp_map", (3, n_experts), GGMLType.I16, exp_map)
        family_bytes["routed_exp_map"] += ggml_tensor_nbytes(GGMLType.I16, (3, n_experts))

        if gu_tq1_slices:
            arr = np.ascontiguousarray(np.stack(gu_tq1_slices, axis=0))
            w.add_tensor(f"blk.{il}.ffn_gate_up_exps.tq1_0", (len(gu_tq1_slices), d_ff_exp, d_model), GGMLType.TQ1_0, arr)
            family_bytes["routed_experts_tq1_0"] += arr.nbytes
        if gu_tq2_slices:
            arr = np.ascontiguousarray(np.stack(gu_tq2_slices, axis=0))
            w.add_tensor(f"blk.{il}.ffn_gate_up_exps.tq2_0", (len(gu_tq2_slices), d_ff_exp, d_model), GGMLType.TS_TQ2_0, arr)
            family_bytes["routed_experts_ts_tq2_0"] += arr.nbytes
        if dn_tq1_slices:
            arr = np.ascontiguousarray(np.stack(dn_tq1_slices, axis=0))
            w.add_tensor(f"blk.{il}.ffn_down_exps.tq1_0", (len(dn_tq1_slices), d_model, d_ff_exp), GGMLType.TQ1_0, arr)
            family_bytes["routed_experts_tq1_0"] += arr.nbytes
        if dn_tq2_slices:
            arr = np.ascontiguousarray(np.stack(dn_tq2_slices, axis=0))
            w.add_tensor(f"blk.{il}.ffn_down_exps.tq2_0", (len(dn_tq2_slices), d_model, d_ff_exp), GGMLType.TS_TQ2_0, arr)
            family_bytes["routed_experts_ts_tq2_0"] += arr.nbytes

        layer_stats.append({
            "layer": il,
            "gu_tq1": len(gu_tq1_slices),
            "gu_tq2": len(gu_tq2_slices),
            "dn_tq1": len(dn_tq1_slices),
            "dn_tq2": len(dn_tq2_slices),
        })
        print(
            f"[export] blk.{il:2d} (MoE) gu=(tq1:{len(gu_tq1_slices):3d}, tq2:{len(gu_tq2_slices):3d}) "
            f"dn=(tq1:{len(dn_tq1_slices):3d}, tq2:{len(dn_tq2_slices):3d})",
            flush=True,
        )

    routed_total = family_bytes["routed_experts_tq1_0"] + family_bytes["routed_experts_ts_tq2_0"]
    routed_with_map = routed_total + family_bytes["routed_exp_map"]
    all_tensors_bytes = sum(family_bytes.values())

    bpw_manifest = {
        "architecture": "minicpm5_moe",
        "layout": "split_gear_fused",
        "layout_variant": "minicpm5_two_plane",
        "w_gu": 2,
        "body_variant": args.body_variant,
        "family_bytes": family_bytes,
        "routed_expert_bytes": routed_total,
        "routed_expert_plus_map_bytes": routed_with_map,
        "compact_r2_reference_bytes": COMPACT_R2_EXPERT_BYTES,
        "delta_vs_compact_r2_bytes": routed_total - COMPACT_R2_EXPERT_BYTES,
        "total_tensor_bytes": all_tensors_bytes,
    }
    w.add_string("tritspeed.exact_bpw_manifest", json.dumps(bpw_manifest, separators=(",", ":")))

    print(f"[write] writing {args.out} ({w._tensors.__len__()} tensors)...", flush=True)
    write_info = w.write(args.out)
    t_write = time.perf_counter() - t_start

    print("\n=== BYTE SUMMARY BY TENSOR FAMILY ===")
    for fam, nb in family_bytes.items():
        print(f"  {fam:26s}: {nb:14,d} B ({nb / 1e9:7.4f} GB)")
    print(f"  {'ROUTED_EXPERTS_TOTAL':26s}: {routed_total:14,d} B ({routed_total / 1e9:7.4f} GB)")
    print(f"  {'COMPACT_R2_REFERENCE':26s}: {COMPACT_R2_EXPERT_BYTES:14,d} B ({COMPACT_R2_EXPERT_BYTES / 1e9:7.4f} GB)")
    print(f"  {'DELTA_VS_COMPACT_R2':26s}: {routed_total - COMPACT_R2_EXPERT_BYTES:+14,d} B ({(routed_total - COMPACT_R2_EXPERT_BYTES) / 1e6:+.2f} MB)")
    print(f"  {'GGUF_FILE_TOTAL':26s}: {write_info['total_bytes']:14,d} B ({write_info['total_bytes'] / 1e9:7.4f} GB)")
    print(f"[write] finished in {t_write:.1f}s", flush=True)

    # 7. Lossless self-check (§4 Step 5 & §7 Test 1)
    if not args.skip_self_check:
        print("\n[self-check] decoding all 27 x 320 x 3 = 25,920 expert matrices from written GGUF...", flush=True)
        sc = verify_exported_gguf_lossless(
            args.out,
            bundle_experts,
            n_experts=n_experts,
            d_model=d_model,
            d_ff_exp=d_ff_exp,
            compute_crc=not args.no_crc,
        )
        print(
            f"[self-check] {sc['verdict']}: {sc['matrices_bit_exact']}/{sc['matrices_checked']} bit-exact "
            f"(sha256={sc['decoded_fp32_sha256']}, {sc['verify_seconds']}s)",
            flush=True,
        )
        manifest_path = args.manifest_out or Path(str(args.out) + ".expert-manifest.json")
        manifest_doc = {
            "version": 1,
            "gguf_path": str(args.out),
            "gguf_bytes": write_info["total_bytes"],
            "architecture": "minicpm5_moe",
            "layout_variant": "minicpm5_two_plane",
            "w_gu": 2,
            "body_variant": args.body_variant,
            "routed_expert_bytes": routed_total,
            "family_bytes": family_bytes,
            "self_check": {
                "verdict": sc["verdict"],
                "matrices_checked": sc["matrices_checked"],
                "matrices_bit_exact": sc["matrices_bit_exact"],
                "decoded_fp32_sha256": sc["decoded_fp32_sha256"],
            },
            "layers": sc["expert_manifest_layers"],
        }
        manifest_path.write_text(json.dumps(manifest_doc, separators=(",", ":")) + "\n", encoding="utf-8")
        print(f"[manifest] wrote §8 expert manifest to {manifest_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
