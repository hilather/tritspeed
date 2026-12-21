"""Ternary block codecs, format readers, and float ternary detection (MIT, tritspeed).

Ported/written fresh from tritspeed's C reference (ggml-quants.c) and Matt's MIT
research exporter (export_ts_ptq.py). Zero AGPL code.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# GGML type IDs & traits
# ---------------------------------------------------------------------------

QK = 128

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34
GGML_TYPE_TQ2_0 = 35
GGML_TYPE_Q1_0 = 41
GGML_TYPE_Q2_0 = 42

# PrismML fork (af30f919) input-only types
PRISM_TYPE_PQ2_0 = 142
PRISM_TYPE_PTQ1_0 = 143

# TritSpeed v2 types
GGML_TYPE_TS_LM9 = 200
GGML_TYPE_TS_LM16 = 201
GGML_TYPE_TS_TP2_0 = 202
GGML_TYPE_TS_PTQ1_0 = 203
GGML_TYPE_TS_PTQ2_0 = 204
GGML_TYPE_TS_V5_PLE = 205
GGML_TYPE_TS_TQ2_0 = 206

# Split-gear IDs (matching export_ts_ptq.py and llama-model.cpp ts_parse_exp_map_gear_ids)
GEARS = ("tq1_0", "lm9", "lm16", "ptq1_0", "ptq2_0")
GEAR_ID = {g: i for i, g in enumerate(GEARS)}
GEAR_GGML_TYPE = {"ptq1_0": GGML_TYPE_TS_PTQ1_0, "ptq2_0": GGML_TYPE_TS_PTQ2_0}
GEAR_BLOCK_BYTES = {"ptq1_0": 28, "ptq2_0": 56}

# Registry metadata validated by ggml/src/gguf.cpp
TS_TYPE_REGISTRY_SPECS: dict[int, tuple[str, int, int]] = {
    GGML_TYPE_TQ1_0: ("TQ1_0", 256, 54),
    GGML_TYPE_TS_LM9: ("TS_LM9", 256, 106),
    GGML_TYPE_TS_LM16: ("TS_LM16", 256, 130),
    GGML_TYPE_TS_TP2_0: ("TS_TP2_0", 128, 68),
    GGML_TYPE_TS_PTQ1_0: ("TS_PTQ1_0", 128, 28),
    GGML_TYPE_TS_PTQ2_0: ("TS_PTQ2_0", 128, 56),
    GGML_TYPE_TS_V5_PLE: ("TS_V5_PLE", 128, 0),
    GGML_TYPE_TS_TQ2_0: ("TS_TQ2_0", 256, 108),
}

# Known block sizes (qk, type_size) including Prism types for input reading
EXTRA_QUANT_SIZES: dict[int, tuple[int, int]] = {
    PRISM_TYPE_PQ2_0: (128, 34),
    PRISM_TYPE_PTQ1_0: (128, 28),
}

EXTRA_TYPE_NAMES: dict[int, str] = {
    PRISM_TYPE_PQ2_0: "PRISM_PQ2_0",
    PRISM_TYPE_PTQ1_0: "PRISM_PTQ1_0",
}

TERNARY_SOURCE_TYPES = frozenset({
    GGML_TYPE_Q2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_TQ2_0,
    PRISM_TYPE_PQ2_0,
    PRISM_TYPE_PTQ1_0,
})

FLOAT_SOURCE_TYPES = frozenset({
    GGML_TYPE_F32,
    GGML_TYPE_F16,
    GGML_TYPE_BF16,
})


def build_type_registry_json(used_type_ids: Iterable[int]) -> str:
    """Build compact `tritspeed.type_registry` JSON containing only the TritSpeed types used."""
    obj = {}
    for tid in sorted(set(used_type_ids)):
        if tid in TS_TYPE_REGISTRY_SPECS and tid >= 200:
            name, qk, nbytes = TS_TYPE_REGISTRY_SPECS[tid]
            obj[name] = {"id": tid, "qk": qk, "bytes": nbytes}
    return json.dumps(obj, separators=(",", ":"))


# ---------------------------------------------------------------------------
# 2-bit plane-file trit packing/unpacking
# ---------------------------------------------------------------------------

def pack_trits_2bit(trits: np.ndarray) -> np.ndarray:
    """Pack balanced trits in {-1, 0, 1} into uint8 (4 trits/byte, code = t + 1, low bits first)."""
    t = np.asarray(trits)
    if t.shape[-1] % 4 != 0:
        raise ValueError(f"pack_trits_2bit requires last dim % 4 == 0, got {t.shape}")
    if np.any((t < -1) | (t > 1)):
        raise ValueError("pack_trits_2bit: values must be in {-1, 0, 1}")
    c = (t.astype(np.uint8) + np.uint8(1)).reshape(*t.shape[:-1], t.shape[-1] // 4, 4)
    return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).astype(np.uint8)


def unpack_trits_2bit(packed: np.ndarray) -> np.ndarray:
    """Inverse of pack_trits_2bit: uint8 [..., cols/4] -> int8 [..., cols] in {-1, 0, 1}. Refuses code 3."""
    p = np.asarray(packed, dtype=np.uint8)
    codes = np.stack([(p >> s) & np.uint8(3) for s in (0, 2, 4, 6)], axis=-1)
    if np.any(codes == 3):
        raise ValueError("REFUSE: 2-bit packed trit holds code 3 (not a balanced trit)")
    trits = codes.astype(np.int8) - np.int8(1)
    return trits.reshape(*p.shape[:-1], p.shape[-1] * 4)


# ---------------------------------------------------------------------------
# TS_PTQ1_0 / TS_PTQ2_0 codecs (matching ggml_ts_pack/dequant_ptq1_0_block)
# ---------------------------------------------------------------------------

_POW3_ENC = np.array([81, 27, 9, 3, 1], dtype=np.int32)
_POW3_DEC = np.array([1, 3, 9, 27, 81], dtype=np.uint8)


def _pack_digits(t: np.ndarray) -> np.ndarray:
    """t [..., k, m] in {-1, 0, 1}, k = 5 or 4 (first = most significant) -> uint8 [..., m]."""
    k = t.shape[-2]
    q = ((t.astype(np.int32) + 1) * _POW3_ENC[:k, None]).sum(axis=-2)
    return ((q * 256 + 242) // 243).astype(np.uint8)


def encode_ptq1_0(trits: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Encode trits int8 [nb, 128] and scales fp16 [nb] -> uint8 [nb, 28].

    Layout matches ggml_ts_dequant_ptq1_0_block:
      qs[0:16]  -> 5 digits x 16 bytes (weights 0..79, index 16*n + m)
      qs[16:24] -> 5 digits x 8 bytes  (weights 80..119, index 80 + 8*n + m)
      qs[24:26] -> 4 digits x 2 bytes  (weights 120..127, index 120 + 2*n + m)
      d[26:28]  -> little-endian fp16 scale
    """
    t = np.asarray(trits, dtype=np.int8)
    if t.ndim != 2 or t.shape[1] != QK:
        raise ValueError(f"encode_ptq1_0 expects trits [nb, 128], got {t.shape}")
    if np.any((t < -1) | (t > 1)):
        raise ValueError("encode_ptq1_0: trits must be in {-1, 0, 1}")
    nb = t.shape[0]
    s = np.ascontiguousarray(d, dtype="<f2").reshape(-1)
    if s.shape[0] != nb:
        raise ValueError(f"encode_ptq1_0: scale count {s.shape[0]} != nb {nb}")
    out = np.empty((nb, 28), dtype=np.uint8)
    out[:, 0:16] = _pack_digits(t[:, 0:80].reshape(nb, 5, 16))
    out[:, 16:24] = _pack_digits(t[:, 80:120].reshape(nb, 5, 8))
    out[:, 24:26] = _pack_digits(t[:, 120:128].reshape(nb, 4, 2))
    out[:, 26:28] = s.view(np.uint8).reshape(nb, 2)
    return out


def encode_ptq2_0(
    trits1: np.ndarray,
    d1: np.ndarray,
    trits2: np.ndarray,
    d2: np.ndarray,
) -> np.ndarray:
    """Encode two planes into TS_PTQ2_0 blocks uint8 [nb, 56] (p1 block then p2 block per 128)."""
    b1 = encode_ptq1_0(trits1, d1)
    b2 = encode_ptq1_0(trits2, d2)
    return np.concatenate([b1, b2], axis=1)


def rows_to_blocks(planes: Sequence[np.ndarray], scales: Sequence[np.ndarray]) -> bytes:
    """Pack 1 or 2 planes of shape [..., width] int8 and fp16 scales [..., width // 128] into bytes."""
    if len(planes) not in (1, 2) or len(planes) != len(scales):
        raise ValueError(f"rows_to_blocks expects 1 or 2 planes with matching scales, got {len(planes)}/{len(scales)}")
    blocks = []
    for t, s in zip(planes, scales):
        t_arr = np.asarray(t, dtype=np.int8)
        if t_arr.shape[-1] % QK != 0:
            raise ValueError(f"REFUSE: width {t_arr.shape[-1]} is not a multiple of {QK}")
        t2 = t_arr.reshape(-1, QK)
        s1 = np.asarray(s, dtype="<f2").reshape(-1)
        if t2.shape[0] != s1.shape[0]:
            raise ValueError(f"REFUSE: scale count {s1.shape[0]} != 128-block count {t2.shape[0]}")
        blocks.append(encode_ptq1_0(t2, s1))
    return (blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)).tobytes()


def unpack_ptq1_0(raw: np.ndarray | bytes) -> tuple[np.ndarray, np.ndarray]:
    """Unpack TS_PTQ1_0 blocks -> (trits int8 [nb, 128], scales fp16 [nb])."""
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8)
    if buf.size % 28 != 0:
        raise ValueError(f"TS_PTQ1_0 byte size {buf.size} not divisible by 28")
    blocks = buf.reshape(-1, 28)
    nb = blocks.shape[0]
    qs0 = blocks[:, 0:16]
    qs1 = blocks[:, 16:24]
    qh = blocks[:, 24:26]
    d = np.ascontiguousarray(blocks[:, 26:28]).view("<f2").reshape(nb)

    q0 = (qs0[:, None, :] * _POW3_DEC[:5].reshape(1, 5, 1)).astype(np.uint8).reshape(nb, 80)
    q1 = (qs1[:, None, :] * _POW3_DEC[:5].reshape(1, 5, 1)).astype(np.uint8).reshape(nb, 40)
    q2 = (qh[:, None, :] * _POW3_DEC[:4].reshape(1, 4, 1)).astype(np.uint8).reshape(nb, 8)
    q = np.concatenate([q0, q1, q2], axis=1)
    trits = ((q.astype(np.uint16) * np.uint16(3)) >> np.uint16(8)).astype(np.int8) - np.int8(1)
    return trits, d


def dequant_ptq1_0(raw: np.ndarray | bytes) -> np.ndarray:
    """Dequantize TS_PTQ1_0 bytes -> float32 [nb, 128], bit-identical to ggml_ts_dequant_ptq1_0_block."""
    trits, d = unpack_ptq1_0(raw)
    return trits.astype(np.float32) * d.astype(np.float32)[:, None]


def dequant_ptq2_0(raw: np.ndarray | bytes) -> np.ndarray:
    """Dequantize TS_PTQ2_0 bytes -> float32 [nb, 128], p1 written then p2 accumulated in float32."""
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8)
    if buf.size % 56 != 0:
        raise ValueError(f"TS_PTQ2_0 byte size {buf.size} not divisible by 56")
    blocks = buf.reshape(-1, 56)
    p1 = dequant_ptq1_0(blocks[:, 0:28])
    p2 = dequant_ptq1_0(blocks[:, 28:56])
    return p1 + p2


def dequant_from_planes(planes: Sequence[np.ndarray], scales: Sequence[np.ndarray]) -> np.ndarray:
    """Expected float32 decode from (planes, fp16 scales) matching ggml's p1-then-p2 float32 accumulation."""
    out: np.ndarray | None = None
    for t, s in zip(planes, scales):
        t_arr = np.asarray(t, dtype=np.int8)
        s_f32 = np.asarray(s, dtype="<f2").astype(np.float32)
        v = (t_arr.astype(np.float32).reshape(*t_arr.shape[:-1], -1, QK) * s_f32[..., None]).reshape(t_arr.shape)
        out = v if out is None else (out + v)
    assert out is not None
    return out


# ---------------------------------------------------------------------------
# Readers for ternary source formats (Q2_0, TQ1_0, TQ2_0, Prism PQ2_0/PTQ1_0)
# ---------------------------------------------------------------------------

@dataclass
class TernaryDecodeResult:
    ok: bool
    reason: str = ""
    trits: np.ndarray | None = None       # int8 [*shape] in {-1, 0, 1}
    scales_f16: np.ndarray | None = None  # <f2 [*shape[:-1], shape[-1] // 128]
    relabel_bytes: bytes | None = None    # set when raw bytes are already valid TS_PTQ1_0
    needs_scale_rounding: bool = False
    max_rel_err: float = 0.0


def decode_q2_0(raw: np.ndarray, shape: tuple[int, ...]) -> TernaryDecodeResult:
    """Decode stock Q2_0 (group 64, 18 B/block) into 128-grouped trits + fp16 scales if exact."""
    width = shape[-1]
    if width % 64 != 0:
        return TernaryDecodeResult(ok=False, reason=f"Q2_0 row width {width} not a multiple of 64")
    if width % QK != 0:
        return TernaryDecodeResult(ok=False, reason=f"row width {width} not a multiple of 128")
    blocks = np.asarray(raw, dtype=np.uint8).reshape(-1, 18)
    d_raw = np.ascontiguousarray(blocks[:, 0:2]).view("<f2").reshape(*shape[:-1], width // 64)
    qs = blocks[:, 2:18]
    codes = ((qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & np.uint8(3)).reshape(*shape)
    if np.any(codes == 3):
        return TernaryDecodeResult(ok=False, reason="Q2_0 contains non-ternary code 3 (+2)")

    # Check every pair of 64-scales forming a 128-group
    d_pairs = d_raw.reshape(*shape[:-1], width // QK, 2)
    d0_f32 = d_pairs[..., 0].astype(np.float32)
    d1_f32 = d_pairs[..., 1].astype(np.float32)
    if not np.all(np.isfinite(d0_f32)) or not np.all(np.isfinite(d1_f32)):
        return TernaryDecodeResult(ok=False, reason="Q2_0 contains non-finite scale")
    if not np.all(d0_f32 == d1_f32):
        n_diff = int(np.count_nonzero(d0_f32 != d1_f32))
        return TernaryDecodeResult(ok=False, reason=f"Q2_0 finer-than-128 scales differ in {n_diff} 128-group pairs")

    trits = codes.astype(np.int8) - np.int8(1)
    scales_128 = np.ascontiguousarray(d_pairs[..., 0], dtype="<f2")
    return TernaryDecodeResult(ok=True, trits=trits, scales_f16=scales_128)


def dequant_q2_0(raw: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reference float32 dequantization of stock Q2_0."""
    blocks = np.asarray(raw, dtype=np.uint8).reshape(-1, 18)
    d = np.ascontiguousarray(blocks[:, 0:2]).view("<f2").astype(np.float32)
    qs = blocks[:, 2:18]
    vals = (((qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & np.uint8(3)).astype(np.int8) - np.int8(1)).reshape(-1, 64)
    return (vals.astype(np.float32) * d).reshape(shape)


def decode_tq1_0(raw: np.ndarray, shape: tuple[int, ...]) -> TernaryDecodeResult:
    """Decode stock TQ1_0 (group 256, 54 B/block) into 128-grouped trits + repeated fp16 scales."""
    width = shape[-1]
    if width % 256 != 0:
        return TernaryDecodeResult(ok=False, reason=f"TQ1_0 row width {width} not a multiple of 256")
    blocks = np.asarray(raw, dtype=np.uint8).reshape(-1, 54)
    nb = blocks.shape[0]
    qs0 = blocks[:, 0:32]
    qs1 = blocks[:, 32:48]
    qh = blocks[:, 48:52]
    d = np.ascontiguousarray(blocks[:, 52:54]).view("<f2").reshape(*shape[:-1], width // 256)
    if not np.all(np.isfinite(d.astype(np.float32))):
        return TernaryDecodeResult(ok=False, reason="TQ1_0 contains non-finite scale")

    q0 = (qs0[:, None, :] * _POW3_DEC[:5].reshape(1, 5, 1)).astype(np.uint8).reshape(nb, 160)
    q1 = (qs1[:, None, :] * _POW3_DEC[:5].reshape(1, 5, 1)).astype(np.uint8).reshape(nb, 80)
    q2 = (qh[:, None, :] * _POW3_DEC[:4].reshape(1, 4, 1)).astype(np.uint8).reshape(nb, 16)
    q = np.concatenate([q0, q1, q2], axis=1)
    trits = (((q.astype(np.uint16) * np.uint16(3)) >> np.uint16(8)).astype(np.int8) - np.int8(1)).reshape(shape)
    scales_128 = np.ascontiguousarray(np.repeat(d, 2, axis=-1), dtype="<f2")
    return TernaryDecodeResult(ok=True, trits=trits, scales_f16=scales_128)


def dequant_tq1_0(raw: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reference float32 dequantization of stock TQ1_0."""
    res = decode_tq1_0(raw, shape)
    assert res.ok and res.trits is not None and res.scales_f16 is not None
    return dequant_from_planes([res.trits], [res.scales_f16])


def decode_tq2_0(raw: np.ndarray, shape: tuple[int, ...]) -> TernaryDecodeResult:
    """Decode stock TQ2_0 (group 256, 66 B/block) into 128-grouped trits + repeated fp16 scales."""
    width = shape[-1]
    if width % 256 != 0:
        return TernaryDecodeResult(ok=False, reason=f"TQ2_0 row width {width} not a multiple of 256")
    blocks = np.asarray(raw, dtype=np.uint8).reshape(-1, 66)
    nb = blocks.shape[0]
    qs = blocks[:, 0:64]
    d = np.ascontiguousarray(blocks[:, 64:66]).view("<f2").reshape(*shape[:-1], width // 256)
    if not np.all(np.isfinite(d.astype(np.float32))):
        return TernaryDecodeResult(ok=False, reason="TQ2_0 contains non-finite scale")

    # Matching gguf/quants.py TQ2_0 & ggml-quants.c dequantize_row_tq2_0:
    # 2 halves of 32 bytes; each 32-byte half unpacks 4 groups of 32 elements (bit shifts 0, 2, 4, 6)
    codes = (qs.reshape(nb, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(3)
    codes = codes.reshape(shape)
    if np.any(codes == 3):
        return TernaryDecodeResult(ok=False, reason="TQ2_0 contains non-ternary code 3 (+2)")
    trits = codes.astype(np.int8) - np.int8(1)
    scales_128 = np.ascontiguousarray(np.repeat(d, 2, axis=-1), dtype="<f2")
    return TernaryDecodeResult(ok=True, trits=trits, scales_f16=scales_128)


def dequant_tq2_0(raw: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reference float32 dequantization of stock TQ2_0."""
    blocks = np.asarray(raw, dtype=np.uint8).reshape(-1, 66)
    nb = blocks.shape[0]
    qs = blocks[:, 0:64]
    d = np.ascontiguousarray(blocks[:, 64:66]).view("<f2").astype(np.float32)
    codes = (qs.reshape(nb, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(3)
    vals = codes.reshape(nb, 256).astype(np.int8) - np.int8(1)
    return (vals.astype(np.float32) * d).reshape(shape)


def decode_prism_pq2_0(raw: np.ndarray, shape: tuple[int, ...]) -> TernaryDecodeResult:
    """Decode PrismML PQ2_0 (id 142, group 128, 34 B/block: fp16 d + uint8 qs[32])."""
    width = shape[-1]
    if width % QK != 0:
        return TernaryDecodeResult(ok=False, reason=f"PQ2_0 row width {width} not a multiple of 128")
    blocks = np.asarray(raw, dtype=np.uint8).reshape(-1, 34)
    d = np.ascontiguousarray(blocks[:, 0:2]).view("<f2").reshape(*shape[:-1], width // QK)
    if not np.all(np.isfinite(d.astype(np.float32))):
        return TernaryDecodeResult(ok=False, reason="PQ2_0 contains non-finite scale")
    qs = blocks[:, 2:34]
    codes = ((qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & np.uint8(3)).reshape(shape)
    if np.any(codes == 3):
        return TernaryDecodeResult(ok=False, reason="PQ2_0 contains non-ternary code 3 (+2)")
    trits = codes.astype(np.int8) - np.int8(1)
    return TernaryDecodeResult(ok=True, trits=trits, scales_f16=d)


def dequant_prism_pq2_0(raw: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reference float32 dequantization of PrismML PQ2_0."""
    blocks = np.asarray(raw, dtype=np.uint8).reshape(-1, 34)
    d = np.ascontiguousarray(blocks[:, 0:2]).view("<f2").astype(np.float32)
    qs = blocks[:, 2:34]
    vals = (((qs[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & np.uint8(3)).astype(np.int8) - np.int8(1)).reshape(-1, QK)
    return (vals.astype(np.float32) * d).reshape(shape)


def dequant_prism_ptq1_0_independent(raw: np.ndarray | bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Independent decoder following PrismML af30f919's dequantize_row_ptq1_0 stage loop {32, 16, 8} + qh[2].

    Used to verify the spec §2 finding that Prism PTQ1_0 (143) has the exact same byte layout as TS_PTQ1_0 (203).
    """
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8)
    blocks = buf.reshape(-1, 28)
    nb = blocks.shape[0]
    qs = blocks[:, 0:24]
    qh = blocks[:, 24:26]
    d = np.ascontiguousarray(blocks[:, 26:28]).view("<f2").astype(np.float32).reshape(nb)
    out = np.empty((nb, 128), dtype=np.float32)
    pow3 = (1, 3, 9, 27, 81)
    # Stages {32, 16, 8} over sizeof(qs) == 24: stage 32 skipped; stage 16 covers j=0..15; stage 8 covers j=16..23
    pos = 0
    j = 0
    for c in (32, 16, 8):
        while j + c <= 24:
            for n in range(5):
                q = (qs[:, j:j + c].astype(np.uint16) * pow3[n]) & 0xFF
                xi = ((q * 3) >> 8).astype(np.int16) - 1
                out[:, pos:pos + c] = xi.astype(np.float32) * d[:, None]
                pos += c
            j += c
    for n in range(4):
        q = (qh.astype(np.uint16) * pow3[n]) & 0xFF
        xi = ((q * 3) >> 8).astype(np.int16) - 1
        out[:, pos:pos + 2] = xi.astype(np.float32) * d[:, None]
        pos += 2
    assert pos == 128
    return out.reshape(shape)


def decode_prism_ptq1_0(raw: np.ndarray, shape: tuple[int, ...]) -> TernaryDecodeResult:
    """Decode PrismML PTQ1_0 (id 143, group 128, 28 B/block) -> exact relabel to TS_PTQ1_0 (id 203)."""
    width = shape[-1]
    if width % QK != 0:
        return TernaryDecodeResult(ok=False, reason=f"PTQ1_0 row width {width} not a multiple of 128")
    raw_u8 = np.ascontiguousarray(raw, dtype=np.uint8)
    trits_nb, scales_nb = unpack_ptq1_0(raw_u8)
    if not np.all(np.isfinite(scales_nb.astype(np.float32))):
        return TernaryDecodeResult(ok=False, reason="PTQ1_0 contains non-finite scale")
    trits = trits_nb.reshape(shape)
    scales_128 = scales_nb.reshape(*shape[:-1], width // QK)
    return TernaryDecodeResult(
        ok=True,
        trits=trits,
        scales_f16=scales_128,
        relabel_bytes=raw_u8.tobytes(),
    )


def bf16_to_f32(raw_u8: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Convert raw BF16 bytes to float32 array of `shape`."""
    u16 = np.ascontiguousarray(raw_u8, dtype=np.uint8).view("<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def f32_to_bf16_u8(arr_f32: np.ndarray) -> np.ndarray:
    """Convert float32 array to BF16 raw uint8 bytes (round-to-nearest-even)."""
    u32 = np.ascontiguousarray(arr_f32, dtype="<f4").view("<u4")
    # Round-to-nearest-even for finite numbers, preserve NaN
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    u16 = np.where(nan_mask, (u32 >> np.uint32(16)) | np.uint32(0x0040), rounded >> np.uint32(16)).astype("<u2")
    return u16.view(np.uint8).reshape(*arr_f32.shape[:-1], arr_f32.shape[-1] * 2)


# ---------------------------------------------------------------------------
# Float ternary detection (Input Kind 1, spec §3.1 & §3.2)
# ---------------------------------------------------------------------------

def detect_ternary_float(arr_f32: np.ndarray) -> TernaryDecodeResult:
    """Check whether a float tensor is exact balanced ternary in 128-groups: every w in {-s, 0, +s}.

    Automatically handles group-128, group-256, per-row (BitNet per-channel), and per-tensor scales.
    Does NOT silently round scales to fp16: sets `needs_scale_rounding=True` and `max_rel_err` if any
    scale does not lie exactly on the fp16 grid (caller refuses unless `--allow-scale-rounding`).
    """
    if arr_f32.ndim < 2:
        return TernaryDecodeResult(ok=False, reason="1D tensor (not a matrix weight)")
    width = arr_f32.shape[-1]
    if width % QK != 0:
        return TernaryDecodeResult(ok=False, reason=f"row width {width} not a multiple of 128")
    if not np.all(np.isfinite(arr_f32)):
        return TernaryDecodeResult(ok=False, reason="tensor contains non-finite values")

    g = arr_f32.reshape(*arr_f32.shape[:-1], width // QK, QK)
    s = np.max(np.abs(g), axis=-1)  # float32 [*shape[:-1], width // 128]

    # Exact {-s, 0, +s} check per 128-group
    s_exp = s[..., None]
    is_valid = (g == 0.0) | (g == s_exp) | (g == -s_exp)
    if not np.all(is_valid):
        return TernaryDecodeResult(ok=False, reason="not ternary: group contains values outside {-s, 0, +s}")

    # Check fp16 scale representability
    with np.errstate(over="ignore", under="ignore"):
        s_f16 = s.astype("<f2")
    s_back = s_f16.astype(np.float32)

    if not np.all(np.isfinite(s_back)):
        return TernaryDecodeResult(
            ok=False,
            reason=f"scale overflow: max scale {float(s.max()):.6g} exceeds fp16 range (65504)",
            needs_scale_rounding=True,
            max_rel_err=math.inf,
        )

    exact_fp16 = bool(np.all(s_back == s))
    max_rel_err = 0.0
    if not exact_fp16:
        nz = s > 0.0
        if np.any(nz):
            max_rel_err = float(np.max(np.abs(s_back[nz] - s[nz]) / s[nz]))

    trits = np.where(g > 0.0, 1, np.where(g < 0.0, -1, 0)).astype(np.int8).reshape(arr_f32.shape)
    return TernaryDecodeResult(
        ok=True,
        trits=trits,
        scales_f16=np.ascontiguousarray(s_f16, dtype="<f2"),
        needs_scale_rounding=not exact_fp16,
        max_rel_err=max_rel_err,
    )


# ---------------------------------------------------------------------------
# Sylvester-Hadamard helpers (shared across tests and reference generation)
# ---------------------------------------------------------------------------

def sylvester_hadamard_matrix(n: int) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard matrix H_n / sqrt(n) in float64."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a power of 2, got {n}")
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def apply_hadamard_last_axis(arr: np.ndarray, block_size: int, signs: np.ndarray | None = None) -> np.ndarray:
    """Apply blockwise x -> H_n (signs * x) / sqrt(n) on the last axis (float64)."""
    arr64 = np.asarray(arr, dtype=np.float64)
    width = arr64.shape[-1]
    if width % block_size != 0:
        raise ValueError(f"width {width} not divisible by Hadamard block_size {block_size}")
    if signs is not None:
        s = np.asarray(signs, dtype=np.float64)
        if s.size == block_size:
            x = arr64.reshape(*arr64.shape[:-1], width // block_size, block_size) * s
        elif s.size == width:
            x = (arr64 * s).reshape(*arr64.shape[:-1], width // block_size, block_size)
        else:
            raise ValueError(f"signs length {s.size} matches neither block_size {block_size} nor width {width}")
    else:
        x = arr64.reshape(*arr64.shape[:-1], width // block_size, block_size)
    h = sylvester_hadamard_matrix(block_size)
    return (x @ h.T).reshape(arr64.shape)
