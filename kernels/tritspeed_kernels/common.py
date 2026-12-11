"""Shared constants, GGUF type IDs, R128 rotation, CRC32C, and native library loader."""
from __future__ import annotations

import hashlib
import math
import os
import struct
from enum import IntEnum
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# TritSpeed v2 Frozen GGUF / GGML Type IDs (200..215, GGML_TYPE_COUNT = 216)
# ---------------------------------------------------------------------------
GGML_TYPE_TQ1_0 = 34       # Mainline stock reuse: QK=256,  54 B = 1.6875 bpw
GGML_TYPE_TS_LM9 = 200     # QK=256, 106 B = 3.3125 bpw (base-9 + 16 nibbles + raw fp16 d)
GGML_TYPE_TS_LM16 = 201    # QK=256, 130 B = 4.0625 bpw (split-half nibbles + raw fp16 d)
GGML_TYPE_TS_TP2_0 = 202   # Legacy compat: QK=128, 68 B = 4.2500 bpw
GGML_TYPE_TS_PTQ1_0 = 203  # 128-wide 1-plane ternary (PLE & 0.5B): QK=128, 28 B = 1.7500 bpw
GGML_TYPE_TS_PTQ2_0 = 204  # 128-wide 2-plane ternary (PLE / MoE):  QK=128, 56 B = 3.5000 bpw
GGML_TYPE_TS_V5_PLE = 205  # Variable-rate Table v5.4 ternary PLE marker
GGML_TYPE_COUNT = 216

# Legacy aliases pointing to safe v2 IDs
GGML_TYPE_TP2_0 = GGML_TYPE_TS_TP2_0
GGML_TYPE_PTQ1_0 = GGML_TYPE_TS_PTQ1_0
GGML_TYPE_PTQ2_0 = GGML_TYPE_TS_PTQ2_0

QK_TQ1_0 = 256
QK_TS_LM9 = 256
QK_TS_LM16 = 256
QK_TP2_0 = 128
QK_PTQ1_0 = 128
QK_PTQ2_0 = 128

BLOCK_TQ1_0_BYTES = 54
BLOCK_TS_LM9_BYTES = 106
BLOCK_TS_LM16_BYTES = 130
BLOCK_TP2_0_BYTES = 68
BLOCK_PTQ1_0_BYTES = 28
BLOCK_PTQ2_0_BYTES = 56

SSD_ALIGN = 16384
SSD_STORE_MAGIC = 0x3253455354524954  # "TRITSES2" LE
SSD_BLOCK_MAGIC = 0x42455354          # "TSEB" LE
SSD_FORMAT_VER = 2
MAX_PLANES = 3

LM9_CB_F32 = np.array(
    [-2.2515, -1.4738, -0.9171, -0.4424, 0.0, 0.4424, 0.9171, 1.4738, 2.2515],
    dtype=np.float32,
)
LM16_CB_F32 = np.array(
    [
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
         0.1284,  0.3881,  0.6568,  0.9424,  1.2562,  1.6180,  2.0690,  2.7326,
    ],
    dtype=np.float32,
)

# Exact stock R128 sign vector: np.random.RandomState(2).choice([-1, 1], 128)
R128_SIGNS_I8 = np.array([
    -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1,  1,  1,  1,
     1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1,  1, -1,
    -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1,  1, -1,
    -1, -1, -1, -1, -1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,
    -1,  1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1,
    -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  1,
    -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1,  1, -1,
], dtype=np.int8)

R128_SIGNS_SHA256 = hashlib.sha256(R128_SIGNS_I8.tobytes()).hexdigest()
assert R128_SIGNS_SHA256.startswith("9131a05cc39c8ea0"), f"Bad R128 signs digest: {R128_SIGNS_SHA256}"


class Packing(IntEnum):
    TWO_BIT = 0
    PTQ1_0 = 1
    TQ1_0 = 2
    TS_LM9 = 3
    TS_LM16 = 4
    PTQ2_0 = 5
    V5_PLE = 6


class Rotation(IntEnum):
    NONE = 0
    SIGNED_R128 = 1        # R = diag(signs) @ H128 / sqrt(128)
    PLAIN_H128 = 2         # R = H128 / sqrt(128)
    SIGNED_H2048_S404 = 3  # R = diag(s404) @ H2048 / sqrt(2048)
    SIGNED_H256_S505 = 4   # R = diag(s505) @ H256 / sqrt(256)
    PLE_EIGEN128 = 5       # 128x128 FP32 Gram eigenbasis
    EXPLICIT_SIGNS = 6     # Explicit GGUF I8 sign tensor


def parse_rotation(rot: Rotation | str | int) -> Rotation:
    if isinstance(rot, Rotation):
        return rot
    if isinstance(rot, int):
        return Rotation(rot)
    s = str(rot).lower().strip()
    if s in ("none", "0", "false", ""):
        return Rotation.NONE
    if s in ("signed", "signed_r128", "r128", "1"):
        return Rotation.SIGNED_R128
    if s in ("plain", "plain_h128", "h128", "2"):
        return Rotation.PLAIN_H128
    raise ValueError(f"Unknown rotation mode: {rot!r}")


# ---------------------------------------------------------------------------
# Exact H128 / R128 rotation helpers (fp32 / fp64 / cached matrix & FWHT)
# ---------------------------------------------------------------------------
_H128_NP: np.ndarray | None = None
_ROT_MAT_CACHE: dict[tuple[int, torch.device, torch.dtype, bool], torch.Tensor] = {}


def get_sylvester_h128_np() -> np.ndarray:
    global _H128_NP
    if _H128_NP is None:
        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(7):
            h = np.block([[h, h], [h, -h]])
        _H128_NP = h / math.sqrt(128.0)
    return _H128_NP


def get_rotation_matrix(
    rotation: Rotation | str | int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    transpose: bool = False,
    signs: np.ndarray | torch.Tensor | None = None,
) -> torch.Tensor:
    """Return [128, 128] orthogonal R (or R^T) for SIGNED_R128 or PLAIN_H128."""
    rot = parse_rotation(rotation)
    dev = torch.device(device)
    if signs is None:
        key = (int(rot), dev, dtype, transpose)
        cached = _ROT_MAT_CACHE.get(key)
        if cached is not None:
            return cached

    h = get_sylvester_h128_np()
    if rot == Rotation.SIGNED_R128:
        if signs is None:
            s = R128_SIGNS_I8.astype(np.float64)
        elif isinstance(signs, torch.Tensor):
            s = signs.detach().cpu().numpy().astype(np.float64)
        else:
            s = np.asarray(signs, dtype=np.float64)
        r = s[:, None] * h
    elif rot == Rotation.PLAIN_H128:
        r = h
    else:
        r = np.eye(128, dtype=np.float64)

    if transpose:
        r = r.T
    t = torch.from_numpy(np.ascontiguousarray(r)).to(device=dev, dtype=dtype).contiguous()
    if signs is None:
        _ROT_MAT_CACHE[(int(rot), dev, dtype, transpose)] = t
    return t


def fwht_128_fp32(x: torch.Tensor) -> torch.Tensor:
    """Exact fp32 Walsh-Hadamard transform (additions only, normalized by 1/sqrt(128)) along last dim."""
    orig_shape = x.shape
    assert orig_shape[-1] % 128 == 0, f"Last dim {orig_shape[-1]} not divisible by 128"
    y = x.to(torch.float32).reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.view(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
        h <<= 1
    y = y * (1.0 / math.sqrt(128.0))
    return y.reshape(orig_shape)


def rotate_h128(
    x: torch.Tensor,
    rotation: Rotation | str | int = Rotation.SIGNED_R128,
    inverse: bool = False,
    signs: np.ndarray | torch.Tensor | None = None,
    use_fwht: bool = False,
) -> torch.Tensor:
    """Apply R128 (or R128^T when inverse=True) blockwise along last dim (in blocks of 128).

    Forward (inverse=False): x_rot = x @ R = (x * signs) @ (H128 / sqrt(128))
    Inverse (inverse=True):  x_unrot = x_rot @ R^T = (x_rot @ (H128 / sqrt(128))) * signs
    Note: Since H128 is symmetric orthogonal and R = diag(signs) @ H128 / sqrt(128),
          R^T = (H128 / sqrt(128)) @ diag(signs).
    """
    rot = parse_rotation(rotation)
    if rot == Rotation.NONE:
        return x
    orig_shape = x.shape
    assert orig_shape[-1] % 128 == 0, f"Last dim {orig_shape[-1]} must be divisible by 128"
    orig_dtype = x.dtype

    if use_fwht:
        xf = x.to(torch.float32)
        if rot == Rotation.SIGNED_R128:
            if signs is None:
                s = torch.from_numpy(R128_SIGNS_I8).to(device=x.device, dtype=torch.float32)
            elif isinstance(signs, torch.Tensor):
                s = signs.to(device=x.device, dtype=torch.float32)
            else:
                s = torch.from_numpy(np.asarray(signs, dtype=np.float32)).to(device=x.device)
            if not inverse:
                xf = (xf.reshape(-1, 128) * s).reshape(orig_shape)
                xf = fwht_128_fp32(xf)
            else:
                xf = fwht_128_fp32(xf)
                xf = (xf.reshape(-1, 128) * s).reshape(orig_shape)
        else:
            xf = fwht_128_fp32(xf)
        return xf.to(orig_dtype)

    # Exact fp32 matmul path (fast on both CPU BLAS and CUDA)
    mat = get_rotation_matrix(rot, device=x.device, dtype=torch.float32, transpose=inverse, signs=signs)
    out = torch.matmul(x.to(torch.float32).reshape(-1, 128), mat).reshape(orig_shape)
    return out.to(orig_dtype)


# ---------------------------------------------------------------------------
# Fast table-driven CRC32C (Castagnoli, poly 0x82F63B78) matching C ts_crc32c_sw
# ---------------------------------------------------------------------------
def _make_crc32c_table() -> list[int]:
    tbl = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ (0x82F63B78 if (c & 1) else 0)
        tbl.append(c)
    return tbl


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    crc = (~init) & 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    mv = memoryview(data)
    for b in mv:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def default_vectors_path() -> Path:
    env = os.environ.get("TRITSPEED_VECTORS")
    if env:
        return Path(env)
    return Path("/home/brewerm/chatgpt-localai/tritspeed-kernel-specs-2026-12-10/vectors/vectors.safetensors")


def kernels_root() -> Path:
    return Path(__file__).resolve().parent.parent
