#!/usr/bin/env python3
"""Comprehensive CPU-only CI test suite for tritspeed-pack (Part A, spec §3.6 & §3.8).

Tests synthetic tiny models built in-test with zero downloads, running Checks 1-4 on each:
  - Codec unit tests: TS_PTQ1_0 / TS_PTQ2_0 all 243 5-trit & 81 4-trit patterns, gguf-py GGUFReader round-trip
  - (a) Float GGUF with ternary groups (F32 & BF16), dense llama-arch, unrotated & Hadamard block-128 rotated
  - (b) Q2_0 with equal 64-scale pairs -> ts_ptq1_0, and unequal pair / code-3 -> keeps Q2_0
  - (c) TQ1_0 and TQ2_0 -> ts_ptq1_0 (256-group scale repeated to 128)
  - (d) Prism-layout PTQ1_0 (id 143) -> byte-for-byte relabel to ts_ptq1_0 (id 203), and Prism PQ2_0 (id 142) -> ts_ptq1_0
  - (e) Plane-file MoE (*.tsplanes.safetensors) with mixed 1p/2p experts:
        uniform (1p padded with zero p2, prism.hadamard) AND split-gear (ptq1_0 + ptq2_0, tritspeed.rot_* with
        different block_in=256 / block_mid=128) on tiny qwen4exp (plus split-gear on tiny minicpm5_moe)
  - (f) Every refusal path (non-fp16 scale, fp16 overflow, --strict, Prism PQ2_0 code-3, bad layout/arch,
        block_in != block_mid in uniform, existing output, bad alignment, invalid 2-bit code 3)
  - (§3.6) Rotated vs unrotated logit parity on bitnet (incl. tied_output v2), minicpm5_moe, and qwen4exp!

Usage:
  python3 -B tests/test_tritspeed_pack.py [--build-dir llama.cpp-tritspeed/build-x86-avx2]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ts_gguf.formats import (  # noqa: E402
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_TQ2_0,
    GGML_TYPE_TS_PTQ1_0,
    GGML_TYPE_TS_PTQ2_0,
    PRISM_TYPE_PQ2_0,
    PRISM_TYPE_PTQ1_0,
    QK,
    apply_hadamard_last_axis,
    dequant_prism_ptq1_0_independent,
    dequant_ptq1_0,
    dequant_ptq2_0,
    encode_ptq1_0,
    encode_ptq2_0,
    f32_to_bf16_u8,
    pack_trits_2bit,
)
from ts_gguf.gguf_io import (  # noqa: E402
    GGMLQuantizationType,
    GGUFValueType,
    GgufInput,
    GgufKV,
    OutputTensorSpec,
    gguf,
    write_gguf_via_gguf_py,
)
from ts_gguf.pack import (  # noqa: E402
    CHECK3_PROMPTS,
    _compute_kl_and_top1,
    find_tool_binary,
    pack_model,
    run_ts_gguf_check_hash,
    sha256_array_f32,
)
from ts_gguf.planes import (  # noqa: E402
    PlaneFile,
    PlaneFileHeader,
    RotationSpec,
    write_plane_file,
)


# ---------------------------------------------------------------------------
# Minimal tokenizer + synthetic tiny model builders (zero downloads)
# ---------------------------------------------------------------------------

def _add_minimal_vocab_kvs(kvs: list[GgufKV], n_vocab: int = 256) -> None:
    """Add a clean ASCII/byte-level GPT-2-style vocab so llama_tokenize works on all 4 public prompts."""
    tokens = ["<unk>", "<s>", "</s>"]
    for i in range(3, n_vocab):
        if 32 <= i < 127:
            tokens.append(chr(i))
        else:
            tokens.append(f"<0x{i:02X}>")
    scores = [0.0] * n_vocab
    token_types = [3, 3, 3] + [1] * (n_vocab - 3)
    kvs.extend([
        GgufKV("tokenizer.ggml.model", "llama", int(GGUFValueType.STRING)),
        GgufKV("tokenizer.ggml.tokens", tokens, int(GGUFValueType.ARRAY), int(GGUFValueType.STRING)),
        GgufKV("tokenizer.ggml.scores", scores, int(GGUFValueType.ARRAY), int(GGUFValueType.FLOAT32)),
        GgufKV("tokenizer.ggml.token_type", token_types, int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)),
        GgufKV("tokenizer.ggml.bos_token_id", 1, int(GGUFValueType.UINT32)),
        GgufKV("tokenizer.ggml.eos_token_id", 2, int(GGUFValueType.UINT32)),
        GgufKV("tokenizer.ggml.unknown_token_id", 0, int(GGUFValueType.UINT32)),
    ])


def _rand_ternary_f32(rng: np.random.Generator, shape: tuple[int, ...], group: int = 128, scale_val: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate exact ternary float32 weights (t * fp16_scale), returning (w_f32, trits_i8, scales_f16)."""
    width = shape[-1]
    assert width % group == 0
    trits = rng.integers(-1, 2, size=shape, dtype=np.int8)
    # Ensure every group has at least one nonzero so max|w| == scale
    trits_g = trits.reshape(*shape[:-1], width // group, group)
    trits_g[..., 0] = 1
    if scale_val is not None:
        scales_g = np.full((*shape[:-1], width // group), scale_val, dtype="<f2")
    else:
        scales_g = (rng.uniform(0.02, 0.08, size=(*shape[:-1], width // group))).astype("<f2")
    scales_128 = np.repeat(scales_g, group // 128, axis=-1) if group > 128 else scales_g
    w_f32 = (trits_g.astype(np.float32) * scales_g.astype(np.float32)[..., None]).reshape(shape)
    return w_f32, trits, np.ascontiguousarray(scales_128, dtype="<f2")


def _encode_q2_0_raw(trits: np.ndarray, scales_g64: np.ndarray, inject_code3: bool = False) -> bytes:
    """Encode trits [*shape] + scales_g64 [*shape[:-1], width//64] into stock Q2_0 bytes (18 B/64)."""
    t = trits.reshape(-1, 64)
    s = np.ascontiguousarray(scales_g64, dtype="<f2").reshape(-1)
    nb = t.shape[0]
    codes = (t.astype(np.int16) + 1).astype(np.uint8)
    if inject_code3:
        codes[0, 0] = 3
    c4 = codes.reshape(nb, 16, 4)
    qs = (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).astype(np.uint8)
    out = np.empty((nb, 18), dtype=np.uint8)
    out[:, 0:2] = s.view(np.uint8).reshape(nb, 2)
    out[:, 2:18] = qs
    return out.tobytes()


def _encode_prism_pq2_0_raw(trits: np.ndarray, scales_g128: np.ndarray, inject_code3: bool = False) -> bytes:
    """Encode trits [*shape] + scales_g128 into Prism PQ2_0 bytes (34 B/128: fp16 d + qs[32])."""
    t = trits.reshape(-1, 128)
    s = np.ascontiguousarray(scales_g128, dtype="<f2").reshape(-1)
    nb = t.shape[0]
    codes = (t.astype(np.int16) + 1).astype(np.uint8)
    if inject_code3:
        codes[0, 0] = 3
    c4 = codes.reshape(nb, 32, 4)
    qs = (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).astype(np.uint8)
    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, 0:2] = s.view(np.uint8).reshape(nb, 2)
    out[:, 2:34] = qs
    return out.tobytes()


def _write_raw_gguf_with_custom_types(
    out_path: Path,
    arch: str,
    kvs: list[GgufKV],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    """Write a GGUF v3 file allowing Prism-private type ids (142/143) for synthetic input fixtures."""
    all_kvs = [GgufKV("general.architecture", arch, int(GGUFValueType.STRING)),
               GgufKV("general.alignment", alignment, int(GGUFValueType.UINT32))]
    for kv in kvs:
        if kv.key not in ("general.architecture", "general.alignment"):
            all_kvs.append(kv)

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def pack_scalar(vt: int, v: Any) -> bytes:
        fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        return struct.pack(fmts[vt], v)

    hdr = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(tensors), len(all_kvs))
    for kv in all_kvs:
        hdr += pack_str(kv.key) + struct.pack("<I", kv.vtype)
        if kv.vtype == 8:
            hdr += pack_str(kv.value)
        elif kv.vtype == 9:
            assert kv.sub_type is not None
            hdr += struct.pack("<IQ", kv.sub_type, len(kv.value))
            if kv.sub_type == 8:
                for s in kv.value:
                    hdr += pack_str(s)
            else:
                for el in kv.value:
                    hdr += pack_scalar(kv.sub_type, el)
        else:
            hdr += pack_scalar(kv.vtype, kv.value)

    off = 0
    for name, shape_c, tid, raw in tensors:
        dims_gguf = tuple(reversed(shape_c))
        hdr += pack_str(name) + struct.pack("<I", len(dims_gguf))
        hdr += struct.pack(f"<{len(dims_gguf)}Q", *dims_gguf)
        hdr += struct.pack("<IQ", tid, off)
        off += (len(raw) + alignment - 1) // alignment * alignment

    hdr += b"\0" * ((-len(hdr)) % alignment)
    with open(out_path, "wb") as f:
        f.write(hdr)
        for _, _, _, raw in tensors:
            f.write(raw)
            f.write(b"\0" * ((-len(raw)) % alignment))


def _spec_f32(name: str, arr: np.ndarray) -> OutputTensorSpec:
    a = np.ascontiguousarray(arr, dtype="<f4")
    return OutputTensorSpec(name, a.shape, GGML_TYPE_F32, a.nbytes, lambda x=a: x.view(np.uint8).ravel())


def _spec_bf16(name: str, arr_f32: np.ndarray) -> OutputTensorSpec:
    b = f32_to_bf16_u8(arr_f32)
    return OutputTensorSpec(name, arr_f32.shape, GGML_TYPE_BF16, b.nbytes, lambda x=b: x.ravel())


def _spec_raw(name: str, shape_c: tuple[int, ...], tid: int, raw: bytes) -> OutputTensorSpec:
    return OutputTensorSpec(name, shape_c, tid, len(raw), lambda b=raw: np.frombuffer(b, dtype=np.uint8))


def build_tiny_llama_gguf(
    out_path: Path,
    seed: int = 11,
    *,
    D: int = 256,
    I: int = 256,
    V: int = 256,
    use_bf16: bool = False,
    rotated_block: int = 0,
    sign_mode: str = "identity",
    per_row_scale: bool = False,
    non_fp16_scale: bool = False,
    overflow_scale: bool = False,
    non_ternary_ffn_down: bool = False,
) -> None:
    """Build a valid tiny 1-layer dense llama GGUF with exact ternary matrix weights."""
    rng = np.random.default_rng(seed)
    kvs: list[GgufKV] = [
        GgufKV("llama.context_length", 512, int(GGUFValueType.UINT32)),
        GgufKV("llama.embedding_length", D, int(GGUFValueType.UINT32)),
        GgufKV("llama.block_count", 1, int(GGUFValueType.UINT32)),
        GgufKV("llama.feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("llama.attention.head_count", 4, int(GGUFValueType.UINT32)),
        GgufKV("llama.attention.head_count_kv", 4, int(GGUFValueType.UINT32)),
        GgufKV("llama.attention.layer_norm_rms_epsilon", 1e-5, int(GGUFValueType.FLOAT32)),
        GgufKV("llama.rope.dimension_count", D // 4, int(GGUFValueType.UINT32)),
    ]
    _add_minimal_vocab_kvs(kvs, V)

    tensors: list[OutputTensorSpec] = []
    # Embeddings & output & norms kept as non-ternary F32
    tensors.append(_spec_f32("token_embd.weight", rng.standard_normal((V, D)).astype(np.float32) * 0.15))
    tensors.append(_spec_f32("output_norm.weight", np.ones((D,), dtype=np.float32)))
    tensors.append(_spec_f32("output.weight", rng.standard_normal((V, D)).astype(np.float32) * 0.15))
    tensors.append(_spec_f32("blk.0.attn_norm.weight", np.ones((D,), dtype=np.float32)))
    tensors.append(_spec_f32("blk.0.ffn_norm.weight", np.ones((D,), dtype=np.float32)))

    weight_specs = [
        ("blk.0.attn_q.weight", (D, D)),
        ("blk.0.attn_k.weight", (D, D)),
        ("blk.0.attn_v.weight", (D, D)),
        ("blk.0.attn_output.weight", (D, D)),
        ("blk.0.ffn_gate.weight", (I, D)),
        ("blk.0.ffn_up.weight", (I, D)),
        ("blk.0.ffn_down.weight", (D, I)),
    ]
    folded_names = []
    for name, shp in weight_specs:
        grp = shp[-1] if per_row_scale else 128
        w, tr, _ = _rand_ternary_f32(rng, shp, group=grp)
        if name == "blk.0.ffn_down.weight" and non_ternary_ffn_down:
            w = rng.standard_normal(shp).astype(np.float32) * 0.05
        elif name == "blk.0.ffn_up.weight" and non_fp16_scale:
            # 1/3 is not exact in fp16
            w = tr.astype(np.float32) * np.float32(1.0 / 3.0)
        elif name == "blk.0.ffn_up.weight" and overflow_scale:
            w = tr.astype(np.float32) * np.float32(100000.0)
        if use_bf16:
            # Make scales exact in BOTH bf16 and fp16 (power-of-two multiples of 1/256)
            if not (non_fp16_scale or overflow_scale or (name == "blk.0.ffn_down.weight" and non_ternary_ffn_down)):
                w = tr.astype(np.float32) * np.float32(0.0625)
            tensors.append(_spec_bf16(name, w))
        else:
            tensors.append(_spec_f32(name, w))
        folded_names.append(name)

    if rotated_block > 0:
        kvs.extend([
            GgufKV("prism.hadamard.version", 1, int(GGUFValueType.UINT32)),
            GgufKV("prism.hadamard.block_size", rotated_block, int(GGUFValueType.UINT32)),
            GgufKV("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard", int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.axis", "input-last-dimension", int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.sign_mode", sign_mode, int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.weight_names", folded_names, int(GGUFValueType.ARRAY), int(GGUFValueType.STRING)),
        ])
        if sign_mode == "explicit":
            s_vec = rng.choice([-1, 1], size=D).astype(np.int32).tolist()
            kvs.append(GgufKV("prism.hadamard.sign_widths", [D], int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)))
            kvs.append(GgufKV("prism.hadamard.sign_values", s_vec, int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)))

    write_gguf_via_gguf_py(out_path, arch="llama", kvs=kvs, tensors=tensors, alignment=32)


def build_tiny_bitnet_pair(unrot_path: Path, rot_path: Path, seed: int = 21, tied_v2: bool = False) -> None:
    """Build an unrotated tiny bitnet GGUF and its mathematically identical Hadamard-folded twin."""
    rng = np.random.default_rng(seed)
    D, I, V, bsz = 256, 256, 256, 128
    kvs_base: list[GgufKV] = [
        GgufKV("bitnet.context_length", 512, int(GGUFValueType.UINT32)),
        GgufKV("bitnet.embedding_length", D, int(GGUFValueType.UINT32)),
        GgufKV("bitnet.block_count", 1, int(GGUFValueType.UINT32)),
        GgufKV("bitnet.feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("bitnet.attention.head_count", 4, int(GGUFValueType.UINT32)),
        GgufKV("bitnet.attention.head_count_kv", 4, int(GGUFValueType.UINT32)),
        GgufKV("bitnet.attention.layer_norm_rms_epsilon", 1e-5, int(GGUFValueType.FLOAT32)),
        GgufKV("bitnet.rope.dimension_count", D // 4, int(GGUFValueType.UINT32)),
    ]
    _add_minimal_vocab_kvs(kvs_base, V)

    signs = rng.choice([-1, 1], size=D).astype(np.int32)
    signs_f64 = signs.astype(np.float64)

    def fold(w: np.ndarray) -> np.ndarray:
        # W_f = W @ D @ H -> W_f @ (H @ (D @ x)) = W @ x (since H=H^T, H^2=I, D^2=I)
        return apply_hadamard_last_axis(w.astype(np.float64) * signs_f64, bsz).astype(np.float32)

    tok_embd = rng.standard_normal((V, D)).astype(np.float32) * 0.15
    norms = {
        "output_norm.weight": np.ones((D,), dtype=np.float32),
        "blk.0.attn_norm.weight": np.ones((D,), dtype=np.float32),
        "blk.0.attn_sub_norm.weight": np.ones((D,), dtype=np.float32),
        "blk.0.ffn_norm.weight": np.ones((D,), dtype=np.float32),
        "blk.0.ffn_sub_norm.weight": np.ones((I,), dtype=np.float32),
    }
    mats = {
        "blk.0.attn_q.weight": rng.standard_normal((D, D)).astype(np.float32) * 0.08,
        "blk.0.attn_k.weight": rng.standard_normal((D, D)).astype(np.float32) * 0.08,
        "blk.0.attn_v.weight": rng.standard_normal((D, D)).astype(np.float32) * 0.08,
        "blk.0.attn_output.weight": rng.standard_normal((D, D)).astype(np.float32) * 0.08,
        "blk.0.ffn_gate.weight": rng.standard_normal((I, D)).astype(np.float32) * 0.08,
        "blk.0.ffn_up.weight": rng.standard_normal((I, D)).astype(np.float32) * 0.08,
        "blk.0.ffn_down.weight": rng.standard_normal((D, I)).astype(np.float32) * 0.08,
    }

    t_unrot = [_spec_f32("token_embd.weight", tok_embd)] + [_spec_f32(k, v) for k, v in norms.items()] + [
        _spec_f32(k, v) for k, v in mats.items()
    ]
    write_gguf_via_gguf_py(unrot_path, arch="bitnet", kvs=kvs_base, tensors=t_unrot, alignment=32)

    tok_rot = fold(tok_embd) if tied_v2 else tok_embd
    t_rot = [_spec_f32("token_embd.weight", tok_rot)] + [_spec_f32(k, v) for k, v in norms.items()] + [
        _spec_f32(k, fold(v)) for k, v in mats.items()
    ]
    kvs_rot = list(kvs_base) + [
        GgufKV("prism.hadamard.version", 2 if tied_v2 else 1, int(GGUFValueType.UINT32)),
        GgufKV("prism.hadamard.block_size", bsz, int(GGUFValueType.UINT32)),
        GgufKV("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard", int(GGUFValueType.STRING)),
        GgufKV("prism.hadamard.axis", "input-last-dimension", int(GGUFValueType.STRING)),
        GgufKV("prism.hadamard.sign_mode", "explicit", int(GGUFValueType.STRING)),
        GgufKV("prism.hadamard.sign_widths", [D], int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)),
        GgufKV("prism.hadamard.sign_values", signs.tolist(), int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)),
        GgufKV("prism.hadamard.weight_names", list(mats.keys()), int(GGUFValueType.ARRAY), int(GGUFValueType.STRING)),
    ]
    if tied_v2:
        kvs_rot.append(GgufKV("prism.hadamard.tied_output", True, int(GGUFValueType.BOOL)))
        kvs_rot.append(
            GgufKV("prism.hadamard.inverse_weight_names", ["token_embd.weight"], int(GGUFValueType.ARRAY), int(GGUFValueType.STRING))
        )
    write_gguf_via_gguf_py(rot_path, arch="bitnet", kvs=kvs_rot, tensors=t_rot, alignment=32)


def build_tiny_minicpm5_moe_pair(unrot_path: Path, rot_path: Path, seed: int = 31) -> None:
    """Build unrotated & Hadamard-folded tiny 2-layer minicpm5_moe (L0 dense, L1 MoE)."""
    rng = np.random.default_rng(seed)
    D, I, E, K, V, bsz = 256, 256, 4, 2, 256, 128
    kvs_base: list[GgufKV] = [
        GgufKV("minicpm5_moe.context_length", 512, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.embedding_length", D, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.block_count", 2, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.leading_dense_block_count", 1, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_count", E, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_used_count", K, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_shared_count", 1, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_shared_feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_weights_scale", 1.0, int(GGUFValueType.FLOAT32)),
        GgufKV("minicpm5_moe.expert_weights_norm", True, int(GGUFValueType.BOOL)),
        GgufKV("minicpm5_moe.attention.head_count", 4, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.attention.head_count_kv", 4, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.attention.key_length", D // 4, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.attention.value_length", D // 4, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-5, int(GGUFValueType.FLOAT32)),
        GgufKV("minicpm5_moe.rope.dimension_count", D // 4, int(GGUFValueType.UINT32)),
    ]
    _add_minimal_vocab_kvs(kvs_base, V)

    fold = lambda w: apply_hadamard_last_axis(w.astype(np.float64), bsz).astype(np.float32)

    raw_tensors: dict[str, np.ndarray] = {
        "token_embd.weight": rng.standard_normal((V, D)).astype(np.float32) * 0.15,
        "output_norm.weight": np.ones((D,), dtype=np.float32),
        "output.weight": rng.standard_normal((V, D)).astype(np.float32) * 0.15,
    }
    foldable: list[str] = ["output.weight"]

    for il in range(2):
        raw_tensors[f"blk.{il}.attn_norm.weight"] = np.ones((D,), dtype=np.float32)
        raw_tensors[f"blk.{il}.ffn_norm.weight"] = np.ones((D,), dtype=np.float32)
        for nm, shp in (
            (f"blk.{il}.attn_q.weight", (D, D)),
            (f"blk.{il}.attn_k.weight", (D, D)),
            (f"blk.{il}.attn_v.weight", (D, D)),
            (f"blk.{il}.attn_gate.weight", (D, D)),
            (f"blk.{il}.attn_output.weight", (D, D)),
        ):
            raw_tensors[nm] = rng.standard_normal(shp).astype(np.float32) * 0.08
            foldable.append(nm)

    # Layer 0: dense
    for nm, shp in (("blk.0.ffn_gate.weight", (I, D)), ("blk.0.ffn_up.weight", (I, D)), ("blk.0.ffn_down.weight", (D, I))):
        raw_tensors[nm] = rng.standard_normal(shp).astype(np.float32) * 0.08
        foldable.append(nm)

    # Layer 1: MoE + shared expert
    raw_tensors["blk.1.ffn_gate_inp.weight"] = rng.standard_normal((E, D)).astype(np.float32) * 0.1
    raw_tensors["blk.1.exp_probs_b.bias"] = np.zeros((E,), dtype=np.float32)
    for nm, shp in (
        ("blk.1.ffn_gate_exps.weight", (E, I, D)),
        ("blk.1.ffn_up_exps.weight", (E, I, D)),
        ("blk.1.ffn_down_exps.weight", (E, D, I)),
        ("blk.1.ffn_gate_shexp.weight", (I, D)),
        ("blk.1.ffn_up_shexp.weight", (I, D)),
        ("blk.1.ffn_down_shexp.weight", (D, I)),
    ):
        raw_tensors[nm] = rng.standard_normal(shp).astype(np.float32) * 0.08
        foldable.append(nm)

    write_gguf_via_gguf_py(
        unrot_path, arch="minicpm5_moe", kvs=kvs_base,
        tensors=[_spec_f32(k, v) for k, v in raw_tensors.items()], alignment=32,
    )
    kvs_rot = list(kvs_base) + [
        GgufKV("prism.hadamard.version", 1, int(GGUFValueType.UINT32)),
        GgufKV("prism.hadamard.block_size", bsz, int(GGUFValueType.UINT32)),
        GgufKV("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard", int(GGUFValueType.STRING)),
        GgufKV("prism.hadamard.axis", "input-last-dimension", int(GGUFValueType.STRING)),
        GgufKV("prism.hadamard.sign_mode", "identity", int(GGUFValueType.STRING)),
        GgufKV("prism.hadamard.weight_names", foldable, int(GGUFValueType.ARRAY), int(GGUFValueType.STRING)),
    ]
    write_gguf_via_gguf_py(
        rot_path, arch="minicpm5_moe", kvs=kvs_rot,
        tensors=[_spec_f32(k, fold(v) if k in foldable else v) for k, v in raw_tensors.items()],
        alignment=32,
    )


def build_tiny_qwen4exp_body(
    out_path: Path,
    seed: int = 41,
    *,
    D: int = 256,
    I: int = 256,
    E: int = 4,
    K: int = 2,
    V: int = 256,
    fold_block: int = 0,
) -> dict[str, np.ndarray]:
    """Build a valid tiny 2-layer qwen4exp GGUF (L0: full attn QSA, L1: linear attn GDN; both MoE)."""
    rng = np.random.default_rng(seed)
    hc, hc_lr = 2, 16
    n_head, n_head_kv, hd = 4, 2, 64
    nk, nv, hk, hv = 2, 4, 64, 64
    conv_dim = 2 * nk * hk + nv * hv  # 512
    v_dim = nv * hv                   # 256
    idx_nh, idx_hd, idx_topk = 2, 32, 8

    kvs: list[GgufKV] = [
        GgufKV("qwen4exp.context_length", 512, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.embedding_length", D, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.block_count", 2, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.expert_count", E, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.expert_used_count", K, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.expert_feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.expert_shared_feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.head_count", n_head, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.head_count_kv", n_head_kv, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.key_length", hd, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.value_length", hd, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5, int(GGUFValueType.FLOAT32)),
        GgufKV("qwen4exp.rope.dimension_count", hd, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.rope.dimension_sections", [16, 16, 16, 16], int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)),
        GgufKV("qwen4exp.ssm.conv_kernel", 4, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.ssm.inner_size", v_dim, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.ssm.state_size", hv, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.ssm.time_step_rank", nv, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.ssm.group_count", nk, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.hyper_connection.count", hc, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.hyper_connection.low_rank", hc_lr, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.indexer.head_count", idx_nh, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.indexer.key_length", idx_hd, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.indexer.top_k", idx_topk, int(GGUFValueType.UINT32)),
        GgufKV("qwen4exp.attention.recurrent_layers", [False, True], int(GGUFValueType.ARRAY), int(GGUFValueType.BOOL)),
    ]
    _add_minimal_vocab_kvs(kvs, V)

    hc_dim = hc * D
    raw: dict[str, np.ndarray] = {
        "token_embd.weight": rng.standard_normal((V, D)).astype(np.float32) * 0.15,
        "output_hc_norm.weight": np.ones((hc, D), dtype=np.float32),
        "output_hc_down.weight": rng.standard_normal((hc_lr, hc_dim)).astype(np.float32) * 0.05,
        "output_hc_up.weight": rng.standard_normal((hc_dim, hc_lr)).astype(np.float32) * 0.05,
        "output.weight": rng.standard_normal((V, D)).astype(np.float32) * 0.15,
    }
    foldable = ["output.weight"]

    for il in range(2):
        for tag in ("hc_attn", "hc_ffn"):
            raw[f"blk.{il}.{tag}_norm.weight"] = np.ones((hc, D), dtype=np.float32)
            raw[f"blk.{il}.{tag}_down.weight"] = rng.standard_normal((hc_lr, hc_dim)).astype(np.float32) * 0.05
            raw[f"blk.{il}.{tag}_up.weight"] = rng.standard_normal((hc_dim, hc_lr)).astype(np.float32) * 0.05
            raw[f"blk.{il}.{tag}_inject.weight"] = rng.standard_normal((hc, hc_dim)).astype(np.float32) * 0.05

        if il == 0:
            raw[f"blk.{il}.attn_q.weight"] = rng.standard_normal((n_head * hd * 2, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.attn_k.weight"] = rng.standard_normal((n_head_kv * hd, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.attn_v.weight"] = rng.standard_normal((n_head_kv * hd, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.attn_output.weight"] = rng.standard_normal((D, n_head * hd)).astype(np.float32) * 0.06
            raw[f"blk.{il}.attn_q_norm.weight"] = np.ones((hd,), dtype=np.float32)
            raw[f"blk.{il}.attn_k_norm.weight"] = np.ones((hd,), dtype=np.float32)
            raw[f"blk.{il}.indexer.q_proj.weight"] = rng.standard_normal((idx_nh * idx_hd, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.indexer.k_proj.weight"] = rng.standard_normal((idx_hd, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.indexer.q_norm.weight"] = np.ones((idx_hd,), dtype=np.float32)
            raw[f"blk.{il}.indexer.k_norm.weight"] = np.ones((idx_hd,), dtype=np.float32)
            foldable.extend([f"blk.{il}.attn_q.weight", f"blk.{il}.attn_k.weight", f"blk.{il}.attn_v.weight", f"blk.{il}.attn_output.weight"])
        else:
            raw[f"blk.{il}.attn_qkv.weight"] = rng.standard_normal((conv_dim, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.attn_gate.weight"] = rng.standard_normal((v_dim, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.ssm_conv1d.weight"] = rng.standard_normal((conv_dim, 4)).astype(np.float32) * 0.06
            raw[f"blk.{il}.ssm_dt.bias"] = np.ones((nv,), dtype=np.float32) * 0.5
            raw[f"blk.{il}.ssm_a"] = -np.ones((nv,), dtype=np.float32) * 0.2
            raw[f"blk.{il}.ssm_beta.weight"] = rng.standard_normal((nv, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.ssm_alpha.weight"] = rng.standard_normal((nv, D)).astype(np.float32) * 0.06
            raw[f"blk.{il}.ssm_norm.weight"] = np.ones((hv,), dtype=np.float32)
            raw[f"blk.{il}.ssm_out.weight"] = rng.standard_normal((D, v_dim)).astype(np.float32) * 0.06
            foldable.extend([f"blk.{il}.attn_qkv.weight", f"blk.{il}.attn_gate.weight", f"blk.{il}.ssm_out.weight"])

        raw[f"blk.{il}.ffn_gate_inp.weight"] = rng.standard_normal((E, D)).astype(np.float32) * 0.1
        raw[f"blk.{il}.ffn_gate_up_exps.weight"] = rng.standard_normal((E, 2 * I, D)).astype(np.float32) * 0.06
        raw[f"blk.{il}.ffn_down_exps.weight"] = rng.standard_normal((E, D, I)).astype(np.float32) * 0.06
        raw[f"blk.{il}.ffn_gate_inp_shexp.weight"] = np.full((D,), 0.05, dtype=np.float32)
        raw[f"blk.{il}.ffn_gate_shexp.weight"] = rng.standard_normal((I, D)).astype(np.float32) * 0.06
        raw[f"blk.{il}.ffn_up_shexp.weight"] = rng.standard_normal((I, D)).astype(np.float32) * 0.06
        raw[f"blk.{il}.ffn_down_shexp.weight"] = rng.standard_normal((D, I)).astype(np.float32) * 0.06
        foldable.extend([
            f"blk.{il}.ffn_gate_up_exps.weight", f"blk.{il}.ffn_down_exps.weight",
            f"blk.{il}.ffn_gate_shexp.weight", f"blk.{il}.ffn_up_shexp.weight", f"blk.{il}.ffn_down_shexp.weight",
        ])

    if fold_block > 0:
        for nm in foldable:
            raw[nm] = apply_hadamard_last_axis(raw[nm].astype(np.float64), fold_block).astype(np.float32)
        kvs.extend([
            GgufKV("prism.hadamard.version", 1, int(GGUFValueType.UINT32)),
            GgufKV("prism.hadamard.block_size", fold_block, int(GGUFValueType.UINT32)),
            GgufKV("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard", int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.axis", "input-last-dimension", int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.sign_mode", "identity", int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.weight_names", foldable, int(GGUFValueType.ARRAY), int(GGUFValueType.STRING)),
        ])

    write_gguf_via_gguf_py(
        out_path, arch="qwen4exp", kvs=kvs,
        tensors=[_spec_f32(k, v) for k, v in raw.items()], alignment=32,
    )
    return raw


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_codecs_and_gguf_py(td: Path, check_bin: Path) -> None:
    """Exhaustive 5-trit (243) and 4-trit (81) codec test + Prism PTQ1_0 identity + gguf-py GGUFReader."""
    allt = np.array(np.meshgrid(*[[-1, 0, 1]] * 5, indexing="ij")).reshape(5, -1).T
    rng = np.random.default_rng(1)
    t1 = rng.integers(-1, 2, (243, 128), dtype=np.int8)
    for j in range(16):
        t1[:, [j + 16 * n for n in range(5)]] = allt
    for j in range(8):
        t1[:, [80 + j + 8 * n for n in range(5)]] = allt
    for j in range(2):
        t1[:, [120 + j + 2 * n for n in range(4)]] = allt[np.arange(243) % 81, 1:]
    s1 = rng.normal(size=(243, 1)).astype("<f2")
    t2 = rng.integers(-1, 2, (243, 128), dtype=np.int8)
    s2 = (rng.normal(size=(243, 1)) * 0.25).astype("<f2")

    b1 = encode_ptq1_0(t1, s1[:, 0])
    b2 = encode_ptq2_0(t1, s1[:, 0], t2, s2[:, 0])
    want1 = t1.astype(np.float32) * s1.astype(np.float32)
    want2 = want1 + t2.astype(np.float32) * s2.astype(np.float32)

    assert np.array_equal(dequant_ptq1_0(b1), want1)
    assert np.array_equal(dequant_ptq2_0(b2), want2)
    assert np.array_equal(dequant_prism_ptq1_0_independent(b1, (243, 128)), want1)

    # Write a GGUF with TS_PTQ1_0 and TS_PTQ2_0 and verify BOTH gguf.GGUFReader and C ts-gguf-check!
    gpath = td / "codec_check.gguf"
    kvs = [
        GgufKV("tritspeed.format_version", 2, int(GGUFValueType.UINT32)),
        GgufKV(
            "tritspeed.type_registry",
            '{"TS_PTQ1_0":{"id":203,"qk":128,"bytes":28},"TS_PTQ2_0":{"id":204,"qk":128,"bytes":56}}',
            int(GGUFValueType.STRING),
        ),
    ]
    write_gguf_via_gguf_py(
        gpath, arch="llama", kvs=kvs,
        tensors=[
            _spec_raw("w1", (243, 128), GGML_TYPE_TS_PTQ1_0, b1.tobytes()),
            _spec_raw("w2", (243, 128), GGML_TYPE_TS_PTQ2_0, b2.tobytes()),
        ],
        alignment=64,
    )
    reader = gguf.GGUFReader(str(gpath))
    by_name = {t.name: t for t in reader.tensors}
    assert by_name["w1"].tensor_type == GGMLQuantizationType.TS_PTQ1_0
    assert by_name["w2"].tensor_type == GGMLQuantizationType.TS_PTQ2_0
    assert np.array_equal(gguf.dequantize(by_name["w1"].data, GGMLQuantizationType.TS_PTQ1_0), want1)
    assert np.array_equal(gguf.dequantize(by_name["w2"].data, GGMLQuantizationType.TS_PTQ2_0), want2)

    c_hashes = run_ts_gguf_check_hash(check_bin, gpath)
    assert c_hashes["w1"][3] == sha256_array_f32(want1)
    assert c_hashes["w2"][3] == sha256_array_f32(want2)
    print("PASS [codecs]: TS_PTQ1_0/TS_PTQ2_0 all 243/81 patterns + Prism PTQ1_0 layout + gguf.GGUFReader + C to_float bit-exact")


def test_a_float_gguf(td: Path, check_bin: Path, eval_bin: Path) -> None:
    """(a) Float GGUF with ternary groups, dense llama-arch: unrotated, rotated block 128, BF16, per-row."""
    for tag, kw in (
        ("unrot_f32", dict()),
        ("rot128_id", dict(rotated_block=128, sign_mode="identity")),
        ("rot128_exp", dict(rotated_block=128, sign_mode="explicit")),
        ("bf16_perrow", dict(use_bf16=True, per_row_scale=True)),
    ):
        src = td / f"a_{tag}_in.gguf"
        out = td / f"a_{tag}_out.gguf"
        build_tiny_llama_gguf(src, seed=101, **kw)
        rep = pack_model(
            src, out, check_bin=check_bin, eval_bin=eval_bin,
            check3_tokens=32, log=lambda *_: None,
        )
        assert rep.input_kind == "float_gguf"
        assert rep.summary["n_packed"] == 7, f"{tag}: expected 7 packed weights, got {rep.summary['n_packed']}"
        assert rep.checks["readback"]["ok"] is True
        assert rep.checks["source_fidelity"]["bit_exact"] is True
        b0 = rep.checks["load_and_run"]["backends"][0]
        assert b0["loaded"] and not b0["has_nan"]
        assert b0["kl_step0_max"] < 1e-3, f"{tag}: high step-0 KL {b0['kl_step0_max']}"
        # Verify alignment == 16384 and GGUFReader readable
        r = gguf.GGUFReader(str(out))
        assert r.alignment == 16384
    print("PASS [(a) float GGUF]: dense llama unrotated, rotated(identity/explicit), BF16+per-row — Checks 1-4 OK")


def test_b_q2_0(td: Path, check_bin: Path, eval_bin: Path) -> None:
    """(b) Q2_0 with equal pairs -> ts_ptq1_0, and with one unequal pair or code 3 -> keeps Q2_0."""
    src_eq = td / "b_q2_eq.gguf"
    out_eq = td / "b_q2_eq_out.gguf"
    ref_eq = td / "b_q2_eq_ref.gguf"
    build_tiny_llama_gguf(src_eq, seed=202)
    # Rewrite the 7 matrix weights as Q2_0 (equal pairs), plus make a second file with 1 unequal pair + 1 code-3
    with GgufInput(src_eq) as gi:
        rng = np.random.default_rng(203)
        t_eq, t_mix = [], []
        for te in gi.tensors:
            if te.name.startswith("blk.0.") and te.name.endswith(".weight") and "norm" not in te.name:
                w, tr, s128 = _rand_ternary_f32(rng, te.shape_c, group=128)
                s64_eq = np.repeat(s128, 2, axis=-1)
                raw_eq = _encode_q2_0_raw(tr, s64_eq, inject_code3=False)
                t_eq.append(_spec_raw(te.name, te.shape_c, GGML_TYPE_Q2_0, raw_eq))

                if te.name == "blk.0.ffn_up.weight":
                    s64_bad = s64_eq.copy()
                    s64_bad[0, 1] = np.float16(float(s64_bad[0, 0]) * 1.5)
                    t_mix.append(_spec_raw(te.name, te.shape_c, GGML_TYPE_Q2_0, _encode_q2_0_raw(tr, s64_bad)))
                elif te.name == "blk.0.ffn_down.weight":
                    t_mix.append(_spec_raw(te.name, te.shape_c, GGML_TYPE_Q2_0, _encode_q2_0_raw(tr, s64_eq, inject_code3=True)))
                else:
                    t_mix.append(_spec_raw(te.name, te.shape_c, GGML_TYPE_Q2_0, raw_eq))
            else:
                b = gi.tensor_bytes(te.name)
                spec = _spec_raw(te.name, te.shape_c, te.ggml_type, b)
                t_eq.append(spec)
                t_mix.append(spec)
        kvs = list(gi.kvs)

    p_eq = td / "b_in_eq.gguf"
    p_mix = td / "b_in_mix.gguf"
    write_gguf_via_gguf_py(p_eq, arch="llama", kvs=kvs, tensors=t_eq, alignment=32)
    write_gguf_via_gguf_py(p_mix, arch="llama", kvs=kvs, tensors=t_mix, alignment=32)

    rep_eq = pack_model(p_eq, out_eq, reference_out=ref_eq, check_bin=check_bin, eval_bin=eval_bin, log=lambda *_: None)
    assert rep_eq.input_kind == "ternary_gguf"
    assert rep_eq.summary["n_packed"] == 7
    assert rep_eq.checks["source_fidelity"]["bit_exact"] is True
    assert rep_eq.checks["load_and_run"]["backends"][0]["kl_step0_max"] < 1e-3

    out_mix = td / "b_q2_mix_out.gguf"
    rep_mix = pack_model(p_mix, out_mix, check_bin=check_bin, eval_bin=eval_bin, log=lambda *_: None)
    assert rep_mix.summary["n_packed"] == 5
    by_nm = {t.name: t for t in rep_mix.tensors}
    assert by_nm["blk.0.ffn_up.weight"].status == "kept_as_source" and by_nm["blk.0.ffn_up.weight"].type_out == "Q2_0"
    assert "differ" in by_nm["blk.0.ffn_up.weight"].reason
    assert by_nm["blk.0.ffn_down.weight"].status == "kept_as_source" and by_nm["blk.0.ffn_down.weight"].type_out == "Q2_0"
    assert "code 3" in by_nm["blk.0.ffn_down.weight"].reason
    # Verify stock-loadable ternary GGUF automatically served as Check 3 logits reference by default
    assert rep_mix.checks["load_and_run"]["reference"] == str(p_mix)
    assert rep_mix.checks["load_and_run"]["backends"][0]["top1_agreement"] is not None
    assert rep_mix.checks["load_and_run"]["backends"][0]["kl_step0_max"] < 1e-3
    # Verify kept tensors are byte-for-byte identical to source
    with GgufInput(p_mix) as ga, GgufInput(out_mix) as gb:
        assert ga.tensor_bytes("blk.0.ffn_up.weight") == gb.tensor_bytes("blk.0.ffn_up.weight")
        assert ga.tensor_bytes("blk.0.ffn_down.weight") == gb.tensor_bytes("blk.0.ffn_down.weight")
    print("PASS [(b) Q2_0]: equal pairs -> TS_PTQ1_0, unequal pair & code-3 -> kept byte-for-byte as Q2_0")


def test_c_tq1_tq2(td: Path, check_bin: Path, eval_bin: Path) -> None:
    """(c) TQ1_0 and TQ2_0 -> ts_ptq1_0 (256-group scale repeated across 128-blocks)."""
    base = td / "c_base.gguf"
    build_tiny_llama_gguf(base, seed=303)
    with GgufInput(base) as gi:
        rng = np.random.default_rng(304)
        tensors = []
        idx = 0
        for te in gi.tensors:
            if te.name.startswith("blk.0.") and te.name.endswith(".weight") and "norm" not in te.name:
                w, _, _ = _rand_ternary_f32(rng, te.shape_c, group=256)
                qtype = GGMLQuantizationType.TQ1_0 if (idx % 2 == 0) else GGMLQuantizationType.TQ2_0
                raw = gguf.quants.quantize(w, qtype).tobytes()
                tensors.append(_spec_raw(te.name, te.shape_c, int(qtype), raw))
                idx += 1
            else:
                tensors.append(_spec_raw(te.name, te.shape_c, te.ggml_type, gi.tensor_bytes(te.name)))
        kvs = list(gi.kvs)
    src = td / "c_in.gguf"
    out = td / "c_out.gguf"
    ref = td / "c_ref.gguf"
    write_gguf_via_gguf_py(src, arch="llama", kvs=kvs, tensors=tensors, alignment=32)
    rep = pack_model(src, out, reference_out=ref, check_bin=check_bin, eval_bin=eval_bin, log=lambda *_: None)
    assert rep.input_kind == "ternary_gguf"
    assert rep.summary["n_packed"] == 7
    assert rep.checks["readback"]["ok"] is True
    assert rep.checks["source_fidelity"]["bit_exact"] is True
    assert rep.checks["load_and_run"]["backends"][0]["kl_step0_max"] < 1e-3
    print("PASS [(c) TQ1_0 & TQ2_0]: 256-group -> TS_PTQ1_0 bit-identical — Checks 1-4 OK")


def test_d_prism_ptq1_and_pq2(td: Path, check_bin: Path, eval_bin: Path) -> None:
    """(d) Prism PTQ1_0 (id 143) byte-for-byte relabel -> TS_PTQ1_0 (203), and Prism PQ2_0 (id 142) -> TS_PTQ1_0."""
    base = td / "d_base.gguf"
    build_tiny_llama_gguf(base, seed=404, rotated_block=128)
    with GgufInput(base) as gi:
        rng = np.random.default_rng(405)
        raw_t = []
        orig_ptq_bytes: dict[str, bytes] = {}
        idx = 0
        for te in gi.tensors:
            if te.name.startswith("blk.0.") and te.name.endswith(".weight") and "norm" not in te.name:
                _, tr, s128 = _rand_ternary_f32(rng, te.shape_c, group=128)
                if idx < 4:
                    # Prism PTQ1_0 (id 143)
                    raw = encode_ptq1_0(tr.reshape(-1, 128), s128.reshape(-1)).tobytes()
                    orig_ptq_bytes[te.name] = raw
                    raw_t.append((te.name, te.shape_c, PRISM_TYPE_PTQ1_0, raw))
                else:
                    # Prism PQ2_0 (id 142)
                    raw = _encode_prism_pq2_0_raw(tr, s128)
                    raw_t.append((te.name, te.shape_c, PRISM_TYPE_PQ2_0, raw))
                idx += 1
            else:
                raw_t.append((te.name, te.shape_c, te.ggml_type, gi.tensor_bytes(te.name)))
        kvs = list(gi.kvs) + [GgufKV("general.file_type", 129, int(GGUFValueType.UINT32))]

    src = td / "d_prism.gguf"
    out = td / "d_out.gguf"
    ref = td / "d_ref.gguf"
    _write_raw_gguf_with_custom_types(src, "llama", kvs, raw_t, alignment=32)

    rep = pack_model(src, out, reference_out=ref, check_bin=check_bin, eval_bin=eval_bin, log=lambda *_: None)
    assert rep.input_kind == "ternary_gguf"
    assert rep.summary["n_packed"] == 7
    assert rep.checks["readback"]["ok"] is True
    assert rep.checks["source_fidelity"]["bit_exact"] is True
    # Confirm Prism PTQ1_0 raw bytes were preserved byte-for-byte on relabel!
    with GgufInput(out) as go:
        for nm, want_bytes in orig_ptq_bytes.items():
            assert go.tensor_map[nm].ggml_type == GGML_TYPE_TS_PTQ1_0
            assert go.tensor_bytes(nm) == want_bytes, f"Prism PTQ1_0 bytes changed on {nm}"
        # Confirm prism.hadamard.* keys preserved
        assert go.kv_value("prism.hadamard.block_size") == 128
    print("PASS [(d) Prism PTQ1_0 & PQ2_0]: PTQ1_0 relabel byte-for-byte identical, PQ2_0 packed, prism.hadamard preserved")


def test_e_plane_file_moe(td: Path, check_bin: Path, eval_bin: Path) -> None:
    """(e) Plane-file MoE with mixed 1p/2p experts: uniform (padded) AND split-gear on tiny qwen4exp."""
    body = td / "e_qwen4_body.gguf"
    D, I, E = 256, 256, 4
    build_tiny_qwen4exp_body(body, seed=505, D=D, I=I, E=E)
    rng = np.random.default_rng(506)

    def make_planes(pf_path: Path, block_in: int, block_mid: int, explicit_signs: bool) -> None:
        weights: dict[str, dict[str, np.ndarray]] = {}
        for li in range(2):
            planes_arr = np.array([1, 2, 2, 1], dtype=np.uint8)
            for nm, shp in (
                (f"blk.{li}.ffn_gate_up_exps.weight", (E, 2 * I, D)),
                (f"blk.{li}.ffn_down_exps.weight", (E, D, I)),
            ):
                _, t1, s1 = _rand_ternary_f32(rng, shp, group=128)
                _, t2, s2 = _rand_ternary_f32(rng, shp, group=128)
                s2 = (s2.astype(np.float32) * 0.25).astype("<f2")
                weights[nm] = dict(t1=t1, s1=s1, t2=t2, s2=s2, planes=planes_arr)
        extra: dict[str, np.ndarray] = {}
        if explicit_signs:
            extra["rot.in_signs"] = rng.choice([-1, 1], size=block_in).astype(np.int8)
            extra["rot.mid_signs"] = rng.choice([-1, 1], size=block_mid).astype(np.int8)
            signs_spec: Any = {"in": "rot.in_signs", "mid": "rot.mid_signs"}
        else:
            signs_spec = "identity"
        hdr = PlaneFileHeader(
            source_model_id="synthetic/qwen4exp-tiny",
            source_revision="test-rev",
            rotation=RotationSpec(mode="hadamard", block_in=block_in, block_mid=block_mid, signs=signs_spec),
            recipe={"name": "twinplane_test", "one_plane_share": 0.5},
        )
        write_plane_file(pf_path, hdr, weights, extra_tensors=extra)

    # 1. Uniform layout (mixed 1p/2p padded to TS_PTQ2_0, prism.hadamard block=128 identity)
    pf_unif = td / "e_unif.tsplanes.safetensors"
    make_planes(pf_unif, block_in=128, block_mid=128, explicit_signs=False)
    out_unif = td / "e_qwen4_unif.gguf"
    ref_unif = td / "e_qwen4_unif_ref.gguf"
    rep_u = pack_model(
        body, out_unif, planes_path=pf_unif, layout="uniform", reference_out=ref_unif,
        check_bin=check_bin, eval_bin=eval_bin, log=lambda *_: None,
    )
    assert rep_u.input_kind == "body_plus_planes"
    assert rep_u.layout == "uniform"
    assert rep_u.summary["n_packed"] == 4
    assert rep_u.type_registry == {"TS_PTQ2_0": {"id": 204, "qk": 128, "bytes": 56}}
    assert rep_u.checks["load_and_run"]["backends"][0]["kl_step0_max"] < 1e-3

    # 2. Split-gear layout with DIFFERENT block_in=256 and block_mid=128 + explicit signs!
    pf_sg = td / "e_sg.tsplanes.safetensors"
    make_planes(pf_sg, block_in=256, block_mid=128, explicit_signs=True)
    out_sg = td / "e_qwen4_sg.gguf"
    ref_sg = td / "e_qwen4_sg_ref.gguf"
    rep_s = pack_model(
        body, out_sg, planes_path=pf_sg, layout="split-gear", reference_out=ref_sg,
        check_bin=check_bin, eval_bin=eval_bin, log=lambda *_: None,
    )
    assert rep_s.layout == "split_gear_fused"
    assert set(rep_s.type_registry.keys()) == {"TS_PTQ1_0", "TS_PTQ2_0"}
    assert abs(rep_s.summary["packed_bpw"] - 2.625) < 1e-6, f"expected 2.625 bpw (50% 1p + 50% 2p), got {rep_s.summary['packed_bpw']}"
    b0 = rep_s.checks["load_and_run"]["backends"][0]
    assert b0["loaded"] and not b0["has_nan"]
    assert b0["kl_step0_max"] < 1e-3, f"split-gear vs unrotated F32 ref step-0 KL={b0['kl_step0_max']}"

    # Cross-check safetensors interoperability if HF safetensors is installed
    try:
        from safetensors.numpy import load_file as st_load
        d_st = st_load(str(pf_sg))
        assert "blk.0.ffn_down_exps.weight.p1" in d_st
    except ImportError:
        pass
    print("PASS [(e) plane-file MoE qwen4exp]: uniform (padded TS_PTQ2_0 + prism.hadamard) AND split-gear (2.625 bpw, r256/r128 explicit) — Checks 1-4 OK")


def test_f_refusal_paths(td: Path, check_bin: Path, eval_bin: Path) -> None:
    """(f) Every refusal path must exit non-zero cleanly with a REFUSE message."""
    def expect_refuse(label: str, fn) -> None:
        try:
            fn()
        except (SystemExit, ValueError) as exc:
            msg = str(exc)
            assert "REFUSE" in msg, f"{label}: expected REFUSE in message, got {msg!r}"
        else:
            raise AssertionError(f"FAIL: refusal path {label!r} did not refuse!")

    # 1. Non-fp16 scale refused by default, allowed with --allow-scale-rounding
    f_round = td / "f_nonfp16.gguf"
    build_tiny_llama_gguf(f_round, seed=601, non_fp16_scale=True)
    expect_refuse("non-fp16 scale", lambda: pack_model(
        f_round, td / "f_nonfp16_out.gguf", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None
    ))
    rep_ok = pack_model(
        f_round, td / "f_nonfp16_allowed.gguf", allow_scale_rounding=True,
        check_bin=check_bin, eval_bin=eval_bin, log=lambda *_: None,
    )
    assert rep_ok.summary["max_scale_rel_err"] > 0.0
    assert rep_ok.checks["source_fidelity"]["bit_exact"] is False
    assert rep_ok.checks["source_fidelity"]["max_rel_err"] > 0.0

    # 2. Scale overflow (>65504) refused even with --allow-scale-rounding
    f_ovf = td / "f_overflow.gguf"
    build_tiny_llama_gguf(f_ovf, seed=602, overflow_scale=True)
    expect_refuse("scale overflow", lambda: pack_model(
        f_ovf, td / "f_ovf_out.gguf", allow_scale_rounding=True,
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    ))

    # 3. --strict on non-ternary float weight
    f_nontern = td / "f_nontern.gguf"
    build_tiny_llama_gguf(f_nontern, seed=603, non_ternary_ffn_down=True)
    expect_refuse("--strict non-ternary float", lambda: pack_model(
        f_nontern, td / "f_nontern_out.gguf", strict=True,
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    ))

    # 4 & 5. --strict on Q2_0 unequal pair and Q2_0 code 3
    p_mix = td / "b_in_mix.gguf"
    expect_refuse("--strict Q2_0 unequal/code3", lambda: pack_model(
        p_mix, td / "f_q2_strict.gguf", strict=True,
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    ))

    # 6. Prism PQ2_0 with code 3 refused (cannot keep Prism-private type 142)
    base = td / "f_pq2_base.gguf"
    build_tiny_llama_gguf(base, seed=604)
    with GgufInput(base) as gi:
        rng = np.random.default_rng(605)
        raw_t = []
        for te in gi.tensors:
            if te.name == "blk.0.ffn_down.weight":
                _, tr, s128 = _rand_ternary_f32(rng, te.shape_c, group=128)
                raw_t.append((te.name, te.shape_c, PRISM_TYPE_PQ2_0, _encode_prism_pq2_0_raw(tr, s128, inject_code3=True)))
            else:
                raw_t.append((te.name, te.shape_c, te.ggml_type, gi.tensor_bytes(te.name)))
        kvs = list(gi.kvs)
    p_pq2_bad = td / "f_pq2_bad.gguf"
    _write_raw_gguf_with_custom_types(p_pq2_bad, "llama", kvs, raw_t, alignment=32)
    expect_refuse("Prism PQ2_0 code 3", lambda: pack_model(
        p_pq2_bad, td / "f_pq2_bad_out.gguf", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    ))

    # 7. --layout split-gear on unsupported arch (llama)
    pf_sg = td / "e_sg.tsplanes.safetensors"
    expect_refuse("split-gear on llama", lambda: pack_model(
        base, td / "f_sg_llama.gguf", planes_path=pf_sg, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    ))

    # 8. --layout uniform on plane file with block_in != block_mid
    body_q4 = td / "e_qwen4_body.gguf"
    expect_refuse("uniform with block_in != block_mid", lambda: pack_model(
        body_q4, td / "f_unif_diffrot.gguf", planes_path=pf_sg, layout="uniform",
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    ))

    # 9. Existing output without --overwrite
    existing = td / "f_nonfp16_allowed.gguf"
    expect_refuse("existing output without --overwrite", lambda: pack_model(
        f_round, existing, allow_scale_rounding=True,
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    ))

    # 10. Invalid alignment (non power of 2)
    expect_refuse("non-pow2 alignment", lambda: pack_model(
        base, td / "f_bad_align.gguf", alignment=100,
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    ))

    # 11. Plane file containing invalid 2-bit code 3
    bad_pf = td / "f_bad_code3.tsplanes.safetensors"
    p_bad = np.full((128, 32), 0xFF, dtype=np.uint8)  # code 3 everywhere
    s_ok = np.ones((128, 1), dtype="<f2")
    write_plane_file(bad_pf, PlaneFileHeader(), {"blk.0.ffn_down.weight": {"p1": p_bad, "s1": s_ok}})
    expect_refuse("plane file code 3", lambda: PlaneFile(bad_pf).load_weight("blk.0.ffn_down.weight"))

    print("PASS [(f) refusal paths]: all 11 refusal cases cleanly rejected")


def test_hadamard_allowlist_parity(td: Path, eval_bin: Path) -> None:
    """(§3.6) Verify rotated and unrotated tiny models give identical logits on bitnet, minicpm5_moe, and qwen4exp."""
    prompt_file = td / "hadamard_prompts.nul"
    prompt_file.write_bytes(("\0".join(CHECK3_PROMPTS) + "\0").encode("utf-8"))

    def run_pair(label: str, p_unrot: Path, p_rot: Path) -> None:
        b1, b2 = td / f"{label}_u.bin", td / f"{label}_r.bin"
        r1 = subprocess.run(
            [str(eval_bin), "run", "-m", str(p_unrot), "-f", str(prompt_file), "-n", "16", "-ngl", "0", "-o", str(b1)],
            capture_output=True, text=True, check=True,
        )
        r2 = subprocess.run(
            [str(eval_bin), "run", "-m", str(p_rot), "-f", str(prompt_file), "-n", "16", "-ngl", "0", "-o", str(b2)],
            capture_output=True, text=True, check=True,
        )
        m1, m2 = json.loads(r1.stdout), json.loads(r2.stdout)
        assert not m1["has_nan"] and not m2["has_nan"]
        l1 = np.fromfile(b1, dtype="<f4").reshape(-1, m1["n_vocab"])
        l2 = np.fromfile(b2, dtype="<f4").reshape(-1, m2["n_vocab"])
        max_diff = float(np.max(np.abs(l1 - l2)))
        top1, kl_mean, kl_max = _compute_kl_and_top1(l1, l2)
        assert max_diff < 2e-3, f"{label}: rotated vs unrotated max_diff={max_diff:.3e}"
        assert top1 == 1.0, f"{label}: rotated vs unrotated top1={top1}"
        assert kl_max < 1e-5, f"{label}: rotated vs unrotated kl_max={kl_max:.3e}"
        print(f"PASS [§3.6 prism.hadamard {label}]: max|Δlogit|={max_diff:.2e}, top1={top1:.4f}, KL_max={kl_max:.2e}")

    # 1. bitnet (explicit signs, v1)
    bu, br = td / "bitnet_u.gguf", td / "bitnet_r.gguf"
    build_tiny_bitnet_pair(bu, br, seed=701, tied_v2=False)
    run_pair("bitnet_v1", bu, br)

    # 2. bitnet (explicit signs, v2 tied_output=true)
    bu2, br2 = td / "bitnet_u2.gguf", td / "bitnet_r2.gguf"
    build_tiny_bitnet_pair(bu2, br2, seed=702, tied_v2=True)
    run_pair("bitnet_v2_tied", bu2, br2)

    # 3. minicpm5_moe (dense + MoE + shared expert)
    mu, mr = td / "mcpm5_u.gguf", td / "mcpm5_r.gguf"
    build_tiny_minicpm5_moe_pair(mu, mr, seed=703)
    run_pair("minicpm5_moe", mu, mr)

    # 4. qwen4exp (full attn + linear attn GDN + MoE + shared expert + output)
    qu, qr = td / "q4_u.gguf", td / "q4_r.gguf"
    build_tiny_qwen4exp_body(qu, seed=704, fold_block=0)
    build_tiny_qwen4exp_body(qr, seed=704, fold_block=128)
    run_pair("qwen4exp", qu, qr)


def test_review_regressions(td: Path, check_bin: Path, eval_bin: Path) -> None:
    """PR 56 review regressions: -0.0 float sources, <out>.partial cleanup on failure, TS_V5_PLE (205) copy."""
    # 1. Float sources (F32 & BF16) containing explicit -0.0 entries (as seen in BitNet bf16 rounding)
    for label, use_bf16 in (("f32_negzero", False), ("bf16_negzero", True)):
        base = td / f"reg_{label}_base.gguf"
        src = td / f"reg_{label}_in.gguf"
        out = td / f"reg_{label}_out.gguf"
        build_tiny_llama_gguf(base, seed=801 + int(use_bf16), use_bf16=use_bf16)
        with GgufInput(base) as gi:
            specs = []
            for te in gi.tensors:
                if te.name == "blk.0.ffn_gate.weight":
                    raw = gi.tensor_u8_view(te.name)
                    if use_bf16:
                        u16 = np.array(raw.view("<u2").reshape(te.shape_c), copy=True)
                        # Set all +0.0 BF16 entries (0x0000) to -0.0 BF16 (0x8000)
                        u16[u16 == 0x0000] = 0x8000
                        assert np.any(u16 == 0x8000), "expected zero entries to flip to -0.0"
                        specs.append(_spec_raw(te.name, te.shape_c, GGML_TYPE_BF16, u16.tobytes()))
                    else:
                        f32 = np.array(raw.view("<f4").reshape(te.shape_c), copy=True)
                        u32 = f32.view(np.uint32)
                        u32[u32 == 0x00000000] = 0x80000000
                        assert np.any(u32 == 0x80000000), "expected zero entries to flip to -0.0"
                        specs.append(_spec_raw(te.name, te.shape_c, GGML_TYPE_F32, f32.tobytes()))
                else:
                    specs.append(_spec_raw(te.name, te.shape_c, te.ggml_type, gi.tensor_bytes(te.name)))
            write_gguf_via_gguf_py(src, arch="llama", kvs=list(gi.kvs), tensors=specs, alignment=32)
        rep = pack_model(src, out, check_bin=check_bin, eval_bin=eval_bin, log=lambda *_: None)
        assert rep.summary["n_packed"] == 7
        assert rep.checks["readback"]["ok"] is True
        assert rep.checks["source_fidelity"]["ok"] is True
        assert rep.checks["source_fidelity"]["bit_exact"] is True
        assert rep.checks["load_and_run"]["backends"][0]["top1_agreement"] == 1.0

    # 2. Atomic <out>.partial cleanup when Check 3 fails: neither <out> nor <out>.partial remains
    fail_out = td / "reg_fail_atomic.gguf"
    fail_partial = Path(str(fail_out) + ".partial")
    bad_eval = td / "bad_eval.sh"
    bad_eval.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    os.chmod(bad_eval, 0o755)
    failed = False
    try:
        pack_model(td / "reg_f32_negzero_in.gguf", fail_out, check_bin=check_bin, eval_bin=bad_eval, log=lambda *_: None)
    except SystemExit as exc:
        assert "CHECK 3 FAILED" in str(exc)
        failed = True
    assert failed, "expected Check 3 failure"
    assert not fail_out.exists(), "<out> must not exist when Check 3 fails"
    assert not fail_partial.exists(), "<out>.partial must be deleted when Check 3 fails"

    # 3. Body GGUF containing a TS_V5_PLE (type 205, type_size=0) tensor:
    #    Verify GGUFWriter, GgufInput, _plan_from_gguf, and GGUFReader all handle size-0 type 205
    #    without ZeroDivisionError and preserve its exact metadata/shape.
    from ts_gguf.pack import _plan_from_gguf
    ple_src = td / "reg_ple205_in.gguf"
    ple_out = td / "reg_ple205_out.gguf"
    with GgufInput(td / "reg_f32_negzero_in.gguf") as gi:
        specs = [_spec_raw(te.name, te.shape_c, te.ggml_type, gi.tensor_bytes(te.name)) for te in gi.tensors]
        specs.append(_spec_raw("blk.0.ts_ple_meta", (4, 128), int(GGMLQuantizationType.TS_V5_PLE), b""))
        write_gguf_via_gguf_py(ple_src, arch="llama", kvs=list(gi.kvs), tensors=specs, alignment=32)
    with GgufInput(ple_src) as gi_ple:
        plan_ple = _plan_from_gguf(gi_ple, "float_gguf", 32, False, False, None)
        write_gguf_via_gguf_py(
            ple_out, arch=plan_ple.arch, kvs=plan_ple.kvs, tensors=[pt.spec for pt in plan_ple.tensors], alignment=32
        )
    by_nm = {pt.report.name: pt.report for pt in plan_ple.tensors}
    assert by_nm["blk.0.ts_ple_meta"].type_out == "TS_V5_PLE"
    assert by_nm["blk.0.ts_ple_meta"].status == "kept_as_source"
    reader = gguf.GGUFReader(str(ple_out))
    ple_found = [t for t in reader.tensors if t.name == "blk.0.ts_ple_meta"]
    assert len(ple_found) == 1 and ple_found[0].tensor_type == GGMLQuantizationType.TS_V5_PLE
    assert tuple(int(x) for x in ple_found[0].shape) == (128, 4)
    assert ple_found[0].n_bytes == 0
    print("PASS [PR 56 review regressions]: -0.0 (F32 & BF16), <out>.partial cleanup, TS_V5_PLE (205) copy + GGUFReader")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", default="", help="llama.cpp build dir containing tritspeed/ts-gguf-check and ts-pack-eval")
    a = ap.parse_args()

    if a.build_dir:
        bd = Path(a.build_dir)
        check_bin = bd / "tritspeed" / "ts-gguf-check"
        eval_bin = bd / "tritspeed" / "ts-pack-eval"
    else:
        check_bin = find_tool_binary(None, "ts-gguf-check")
        eval_bin = find_tool_binary(None, "ts-pack-eval")
    if not check_bin or not check_bin.is_file():
        raise SystemExit(f"ts-gguf-check not found ({check_bin}); run tools/build-tools.sh first")
    if not eval_bin or not eval_bin.is_file():
        raise SystemExit(f"ts-pack-eval not found ({eval_bin}); run tools/build-tools.sh first")

    with tempfile.TemporaryDirectory(prefix="ts-pack-ci-") as tmp:
        td = Path(tmp)
        test_codecs_and_gguf_py(td, check_bin)
        test_a_float_gguf(td, check_bin, eval_bin)
        test_b_q2_0(td, check_bin, eval_bin)
        test_c_tq1_tq2(td, check_bin, eval_bin)
        test_d_prism_ptq1_and_pq2(td, check_bin, eval_bin)
        test_e_plane_file_moe(td, check_bin, eval_bin)
        test_f_refusal_paths(td, check_bin, eval_bin)
        test_hadamard_allowlist_parity(td, eval_bin)
        test_review_regressions(td, check_bin, eval_bin)

    print("ALL TRITSPEED-PACK PART A TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
