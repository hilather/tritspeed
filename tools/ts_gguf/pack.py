#!/usr/bin/env python3
"""tritspeed-pack: pack ternary models into TritSpeed v2 GGUFs (spec §3, MIT)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Sequence

import numpy as np

from . import __version__
from .formats import (
    FLOAT_SOURCE_TYPES,
    GEAR_BLOCK_BYTES,
    GEAR_GGML_TYPE,
    GEAR_ID,
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_I8,
    GGML_TYPE_I16,
    GGML_TYPE_Q2_0,
    GGML_TYPE_TQ1_0,
    GGML_TYPE_TQ2_0,
    GGML_TYPE_TS_PTQ1_0,
    GGML_TYPE_TS_PTQ2_0,
    PRISM_TYPE_PQ2_0,
    PRISM_TYPE_PTQ1_0,
    QK,
    TERNARY_SOURCE_TYPES,
    apply_hadamard_last_axis,
    bf16_to_f32,
    build_type_registry_json,
    decode_prism_pq2_0,
    decode_prism_ptq1_0,
    decode_q2_0,
    decode_tq1_0,
    decode_tq2_0,
    dequant_from_planes,
    dequant_prism_pq2_0,
    dequant_prism_ptq1_0_independent,
    dequant_ptq1_0,
    dequant_ptq2_0,
    dequant_q2_0,
    dequant_tq1_0,
    dequant_tq2_0,
    detect_ternary_float,
    rows_to_blocks,
)
from .gguf_io import (
    GGUFValueType,
    GgufInput,
    GgufKV,
    OutputTensorSpec,
    tensor_nbytes,
    type_name,
    write_gguf_via_gguf_py,
)
from .planes import PlaneFile
from .report import BackendRunResult, PackReport, TensorReportEntry

SPLIT_GEAR_ARCHS = frozenset({"qwen4exp", "minicpm5_moe", "glm5next"})

EXPERT_TENSOR_RE = re.compile(
    r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps(\.weight|\.[a-z0-9_]+)?$|^blk\.(\d+)\.ffn_exp_map$"
)

# 4 fixed public prompts for Check 3 (load-and-run, 32 greedy tokens each)
CHECK3_PROMPTS: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog.",
    "In mathematics, the Pythagorean theorem states that",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n",
    "Once upon a time, in a quiet coastal village,",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array_f32(arr: np.ndarray) -> str:
    """SHA-256 of canonicalized little-endian IEEE-754 float32 bytes (-0.0 -> +0.0), chunked to avoid copies."""
    h = hashlib.sha256()
    flat = arr.reshape(-1)
    chunk_elems = 1 << 20  # 4 MiB per chunk
    for off in range(0, flat.size, chunk_elems):
        sub = flat[off:off + chunk_elems]
        c = np.ascontiguousarray(sub, dtype="<f4")
        u = c.view(np.uint32)
        if np.any(u == 0x80000000):
            c = c.copy()
            cu = c.view(np.uint32)
            cu[cu == 0x80000000] = 0
        h.update(c.tobytes())
    return h.hexdigest()


def get_git_sha() -> str:
    try:
        repo = Path(__file__).resolve().parents[2]
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def find_tool_binary(explicit: str | None, name: str) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"REFUSE: {name} binary not found at {p}")
        return p
    env_key = f"TRITSPEED_{name.upper().replace('-', '_')}"
    if os.environ.get(env_key):
        p = Path(os.environ[env_key])
        if p.is_file():
            return p
    repo = Path(__file__).resolve().parents[2]
    candidates = sorted(repo.glob(f"llama.cpp-tritspeed/build-*/tritspeed/{name}"))
    candidates += sorted(repo.glob(f"build-*/tritspeed/{name}"))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    for d in os.environ.get("PATH", "").split(os.pathsep):
        c = Path(d) / name
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def detect_input_kind(gguf_in: GgufInput, planes_path: str | None) -> str:
    if planes_path:
        return "body_plus_planes"
    if any(t.ggml_type in TERNARY_SOURCE_TYPES for t in gguf_in.tensors):
        return "ternary_gguf"
    return "float_gguf"


def _compute_kl_and_top1(ref_logits: np.ndarray, test_logits: np.ndarray) -> tuple[float, float, float]:
    """Compute top-1 agreement and KL(p_ref || p_test) mean/max over [N_steps, V] float32 arrays."""
    assert ref_logits.shape == test_logits.shape
    ref_top1 = np.argmax(ref_logits, axis=-1)
    test_top1 = np.argmax(test_logits, axis=-1)
    top1_agree = float(np.mean(ref_top1 == test_top1))

    r64 = ref_logits.astype(np.float64)
    t64 = test_logits.astype(np.float64)
    r_lse = np.max(r64, axis=-1, keepdims=True)
    r_logp = (r64 - r_lse) - np.log(np.sum(np.exp(r64 - r_lse), axis=-1, keepdims=True))
    t_lse = np.max(t64, axis=-1, keepdims=True)
    t_logp = (t64 - t_lse) - np.log(np.sum(np.exp(t64 - t_lse), axis=-1, keepdims=True))
    p_ref = np.exp(r_logp)
    kl = np.sum(p_ref * (r_logp - t_logp), axis=-1)
    kl = np.maximum(kl, 0.0)
    return top1_agree, float(np.mean(kl)), float(np.max(kl))


# ---------------------------------------------------------------------------
# PackPlan: clean intermediate representation (extensible for Part C transforms)
# ---------------------------------------------------------------------------

@dataclass
class PlannedTensor:
    spec: OutputTensorSpec
    report: TensorReportEntry
    expected_f32_sha256: str | None = None    # Check 1 (bit-identical read-back)
    source_f32_sha256: str | None = None      # Check 2 (source fidelity when exact)
    check_readback: bool = False              # verify via ts-gguf-check
    needs_scale_rounding: bool = False
    reference_f32_fn: Callable[[], np.ndarray] | None = None  # for --reference-out


@dataclass
class PackPlan:
    arch: str
    input_kind: str
    layout: str
    alignment: int
    kvs: list[GgufKV] = field(default_factory=list)
    tensors: list[PlannedTensor] = field(default_factory=list)
    rotation_summary: dict[str, Any] = field(default_factory=dict)
    # Reference-out overrides (used by split-gear to emit uniform unrotated F32 experts)
    ref_kvs: list[GgufKV] | None = None
    ref_tensors: list[OutputTensorSpec] | None = None


def _upsert_kvs(base_kvs: Sequence[GgufKV], updates: Sequence[GgufKV], drop_keys: set[str] | None = None) -> list[GgufKV]:
    drop = set(drop_keys or ()) | {kv.key for kv in updates}
    out = [kv for kv in base_kvs if kv.key not in drop]
    out.extend(updates)
    return out


def _float_tensor_to_f32(gguf_in: GgufInput, name: str, ggml_type: int, shape_c: tuple[int, ...]) -> np.ndarray:
    raw = gguf_in.tensor_u8_view(name)
    if ggml_type == GGML_TYPE_F32:
        # Zero-copy view into mmap (avoids full-tensor float copy)
        return raw.view("<f4").reshape(shape_c)
    if ggml_type == GGML_TYPE_F16:
        return raw.view("<f2").reshape(shape_c).astype(np.float32, copy=False)
    if ggml_type == GGML_TYPE_BF16:
        return bf16_to_f32(raw, shape_c)
    raise ValueError(f"unsupported float type {ggml_type} for {name}")


def _extract_rotation_summary_from_kvs(kvs: Sequence[GgufKV]) -> dict[str, Any]:
    km = {kv.key: kv.value for kv in kvs}
    if "prism.hadamard.version" in km:
        return {
            "mechanism": "prism.hadamard",
            "version": km.get("prism.hadamard.version"),
            "block_size": km.get("prism.hadamard.block_size"),
            "sign_mode": km.get("prism.hadamard.sign_mode"),
            "n_weights": len(km.get("prism.hadamard.weight_names") or []),
            "gdn_v_grouped": bool(km.get("prism.hadamard.gdn_v_grouped", False)),
        }
    if "tritspeed.rot_mode" in km:
        return {
            "mechanism": "tritspeed.rot",
            "rot_mode": km.get("tritspeed.rot_mode"),
            "rot_in_dim": km.get("tritspeed.rot_in_dim"),
            "rot_mid_dim": km.get("tritspeed.rot_mid_dim"),
        }
    return {"mechanism": "none"}


# ---------------------------------------------------------------------------
# Planning: Input Kind 1 (float GGUF) and Input Kind 2 (ternary GGUF)
# ---------------------------------------------------------------------------

def _plan_from_gguf(
    gguf_in: GgufInput,
    input_kind: str,
    alignment: int,
    allow_scale_rounding: bool,
    strict: bool,
    keep_regex: re.Pattern[str] | None,
) -> PackPlan:
    arch = str(gguf_in.kv_value("general.architecture") or "")
    if not arch:
        raise SystemExit("REFUSE: input GGUF is missing general.architecture")

    plan = PackPlan(arch=arch, input_kind=input_kind, layout="uniform", alignment=alignment)
    drop_kv: set[str] = set()
    # Prism-only general.file_type (128/129) is unknown to stock llama.cpp; drop it when repacking
    ftype = gguf_in.kv_value("general.file_type")
    if isinstance(ftype, int) and ftype in (128, 129):
        drop_kv.add("general.file_type")

    for t in gguf_in.tensors:
        n_elems = int(math.prod(t.shape_c))
        t_in_name = type_name(t.ggml_type)

        # Explicitly excluded tensors keep source type
        if keep_regex is not None and keep_regex.search(t.name):
            raw_copy_spec = OutputTensorSpec(
                name=t.name,
                shape_c=t.shape_c,
                ggml_type=t.ggml_type,
                nbytes=t.nbytes,
                data_fn=lambda nm=t.name: gguf_in.tensor_u8_view(nm),
            )
            rep = TensorReportEntry(
                name=t.name, shape=list(t.shape_c), type_in=t_in_name, type_out=t_in_name,
                status="kept_as_source", n_elems=n_elems, bytes_out=t.nbytes,
                bpw=8.0 * t.nbytes / n_elems if n_elems else 0.0, reason="excluded by --keep-regex",
            )
            plan.tensors.append(PlannedTensor(spec=raw_copy_spec, report=rep))
            continue

        # Decide whether this tensor is a conversion candidate
        if input_kind == "float_gguf":
            is_candidate = t.ggml_type in FLOAT_SOURCE_TYPES
        else:
            is_candidate = t.ggml_type in TERNARY_SOURCE_TYPES

        if not is_candidate:
            raw_copy_spec = OutputTensorSpec(
                name=t.name,
                shape_c=t.shape_c,
                ggml_type=t.ggml_type,
                nbytes=t.nbytes,
                data_fn=lambda nm=t.name: gguf_in.tensor_u8_view(nm),
            )
            rep = TensorReportEntry(
                name=t.name, shape=list(t.shape_c), type_in=t_in_name, type_out=t_in_name,
                status="kept_as_source", n_elems=n_elems, bytes_out=t.nbytes,
                bpw=8.0 * t.nbytes / n_elems if n_elems else 0.0,
                reason="non-candidate source type",
            )
            plan.tensors.append(PlannedTensor(spec=raw_copy_spec, report=rep))
            continue

        # Attempt decode / ternary detection
        src_f32_sha: str | None = None
        if input_kind == "float_gguf":
            arr_f32 = _float_tensor_to_f32(gguf_in, t.name, t.ggml_type, t.shape_c)
            res = detect_ternary_float(arr_f32)
            if res.ok and res.needs_scale_rounding and not allow_scale_rounding:
                raise SystemExit(
                    f"REFUSE: {t.name} has non-fp16 scale(s) (max_rel_err={res.max_rel_err:.3e}); "
                    f"pass --allow-scale-rounding to permit fp16 scale rounding"
                )
            if not res.ok and res.needs_scale_rounding and math.isinf(res.max_rel_err):
                raise SystemExit(f"REFUSE: {t.name}: {res.reason}")
            if res.ok:
                src_f32_sha = sha256_array_f32(arr_f32)
        else:
            raw = gguf_in.tensor_u8_view(t.name)
            if t.ggml_type == GGML_TYPE_Q2_0:
                res = decode_q2_0(raw, t.shape_c)
                if res.ok:
                    src_f32_sha = sha256_array_f32(dequant_q2_0(raw, t.shape_c))
            elif t.ggml_type == GGML_TYPE_TQ1_0:
                res = decode_tq1_0(raw, t.shape_c)
                if res.ok:
                    src_f32_sha = sha256_array_f32(dequant_tq1_0(raw, t.shape_c))
            elif t.ggml_type == GGML_TYPE_TQ2_0:
                res = decode_tq2_0(raw, t.shape_c)
                if res.ok:
                    src_f32_sha = sha256_array_f32(dequant_tq2_0(raw, t.shape_c))
            elif t.ggml_type == PRISM_TYPE_PQ2_0:
                res = decode_prism_pq2_0(raw, t.shape_c)
                if res.ok:
                    src_f32_sha = sha256_array_f32(dequant_prism_pq2_0(raw, t.shape_c))
            elif t.ggml_type == PRISM_TYPE_PTQ1_0:
                res = decode_prism_ptq1_0(raw, t.shape_c)
                if res.ok:
                    src_f32_sha = sha256_array_f32(dequant_prism_ptq1_0_independent(raw, t.shape_c))
            else:
                raise AssertionError(f"unexpected type {t.ggml_type}")

        if not res.ok:
            # Prism-private types (142/143) cannot be kept as source in a stock/TritSpeed GGUF
            if t.ggml_type in (PRISM_TYPE_PQ2_0, PRISM_TYPE_PTQ1_0):
                raise SystemExit(
                    f"REFUSE: {t.name} ({t_in_name}) cannot be packed ({res.reason}) "
                    f"and Prism-private type {t.ggml_type} cannot be kept in TritSpeed GGUF"
                )
            # Under --strict, refuse any 2D+ float candidate or ternary-typed tensor that fails to pack
            if strict and (input_kind == "ternary_gguf" or len(t.shape_c) >= 2):
                raise SystemExit(f"REFUSE (--strict): {t.name} ({t_in_name}): {res.reason}")
            raw_copy_spec = OutputTensorSpec(
                name=t.name,
                shape_c=t.shape_c,
                ggml_type=t.ggml_type,
                nbytes=t.nbytes,
                data_fn=lambda nm=t.name: gguf_in.tensor_u8_view(nm),
            )
            rep = TensorReportEntry(
                name=t.name, shape=list(t.shape_c), type_in=t_in_name, type_out=t_in_name,
                status="kept_as_source", n_elems=n_elems, bytes_out=t.nbytes,
                bpw=8.0 * t.nbytes / n_elems if n_elems else 0.0,
                reason=res.reason,
            )
            plan.tensors.append(PlannedTensor(spec=raw_copy_spec, report=rep))
            continue

        # Pack to TS_PTQ1_0 (or zero-copy relabel for Prism PTQ1_0) lazily at write time
        assert res.trits is not None and res.scales_f16 is not None
        out_nbytes = tensor_nbytes(GGML_TYPE_TS_PTQ1_0, t.shape_c)
        expected_f32 = dequant_from_planes([res.trits], [res.scales_f16])
        expected_sha = sha256_array_f32(expected_f32)
        del expected_f32
        max_rel_err = res.max_rel_err
        needs_sr = res.needs_scale_rounding

        if res.relabel_bytes is not None:
            status = "relabelled"
            # Sanity-check our claim that relabelled bytes decode identically
            if sha256_array_f32(dequant_ptq1_0(res.relabel_bytes).reshape(t.shape_c)) != expected_sha:
                raise SystemExit(f"REFUSE: Prism PTQ1_0 relabel mismatch on {t.name}")
            # Zero-copy stream straight from input mmap at write time
            data_fn: Callable[[], np.ndarray] = lambda nm=t.name: gguf_in.tensor_u8_view(nm)
            ref_fn: Callable[[], np.ndarray] = (
                lambda nm=t.name, shp=t.shape_c: dequant_ptq1_0(gguf_in.tensor_u8_view(nm)).reshape(shp)
            )
        else:
            status = "packed"
            # Stream encoding lazily at write time instead of holding whole output bytes in closures
            def _make_gguf_stream_fn(
                nm: str, tid: int, shp: tuple[int, ...], kind: str
            ) -> tuple[Callable[[], np.ndarray], Callable[[], np.ndarray]]:
                def _decode_one() -> tuple[np.ndarray, np.ndarray]:
                    if kind == "float_gguf":
                        r = detect_ternary_float(_float_tensor_to_f32(gguf_in, nm, tid, shp))
                    else:
                        rw = gguf_in.tensor_u8_view(nm)
                        if tid == GGML_TYPE_Q2_0:
                            r = decode_q2_0(rw, shp)
                        elif tid == GGML_TYPE_TQ1_0:
                            r = decode_tq1_0(rw, shp)
                        elif tid == GGML_TYPE_TQ2_0:
                            r = decode_tq2_0(rw, shp)
                        elif tid == PRISM_TYPE_PQ2_0:
                            r = decode_prism_pq2_0(rw, shp)
                        else:
                            raise AssertionError(f"unexpected type {tid}")
                    assert r.ok and r.trits is not None and r.scales_f16 is not None
                    return r.trits, r.scales_f16

                def _encode() -> np.ndarray:
                    tr, sc = _decode_one()
                    return np.frombuffer(rows_to_blocks([tr], [sc]), dtype=np.uint8)

                def _ref() -> np.ndarray:
                    tr, sc = _decode_one()
                    return dequant_from_planes([tr], [sc])

                return _encode, _ref

            data_fn, ref_fn = _make_gguf_stream_fn(t.name, t.ggml_type, t.shape_c, input_kind)

        del res

        out_spec = OutputTensorSpec(
            name=t.name,
            shape_c=t.shape_c,
            ggml_type=GGML_TYPE_TS_PTQ1_0,
            nbytes=out_nbytes,
            data_fn=data_fn,
        )
        rep = TensorReportEntry(
            name=t.name,
            shape=list(t.shape_c),
            type_in=t_in_name,
            type_out="TS_PTQ1_0",
            status=status,
            n_elems=n_elems,
            bytes_out=out_nbytes,
            bpw=8.0 * out_nbytes / n_elems if n_elems else 0.0,
            max_rel_err=max_rel_err,
            source_max_rel_err=max_rel_err,
        )
        plan.tensors.append(
            PlannedTensor(
                spec=out_spec,
                report=rep,
                expected_f32_sha256=expected_sha,
                source_f32_sha256=src_f32_sha,
                check_readback=True,
                needs_scale_rounding=needs_sr,
                reference_f32_fn=ref_fn,
            )
        )

    plan.kvs = _upsert_kvs(gguf_in.kvs, [], drop_keys=drop_kv)
    plan.rotation_summary = _extract_rotation_summary_from_kvs(plan.kvs)
    return plan


# ---------------------------------------------------------------------------
# Planning: Input Kind 3 (body GGUF + plane file), uniform & split-gear
# ---------------------------------------------------------------------------

def _resolve_plane_sign_vector(pf: PlaneFile, which: str, dim: int) -> np.ndarray:
    """Resolve sign vector of length `dim` (int8 in {-1, +1}) from plane file RotationSpec."""
    rot = pf.header.rotation
    if rot.signs == "identity":
        return np.ones(dim, dtype=np.int8)
    if isinstance(rot.signs, str):
        tname = rot.signs
    elif isinstance(rot.signs, dict):
        tname = rot.signs.get(which, "identity")
        if tname == "identity":
            return np.ones(dim, dtype=np.int8)
    else:
        raise SystemExit(f"REFUSE: invalid rotation.signs specification: {rot.signs!r}")
    vec = pf.get_sign_tensor(tname)
    if vec.size == dim:
        return vec
    raise SystemExit(f"REFUSE: rotation sign tensor {tname!r} has length {vec.size}, want {dim}")


def _build_prism_hadamard_kvs(pf: PlaneFile, folded_weights: list[tuple[str, int]]) -> list[GgufKV]:
    """Build prism.hadamard.* KV entries for uniform layout."""
    rot = pf.header.rotation
    if rot.mode == "none":
        return []
    if rot.block_in != rot.block_mid:
        raise SystemExit(
            f"REFUSE: uniform layout (prism.hadamard) requires block_in == block_mid, "
            f"got block_in={rot.block_in}, block_mid={rot.block_mid}; use --layout split-gear"
        )
    bsz = rot.block_in
    names = [nm for nm, _ in folded_weights]
    kvs = [
        GgufKV("prism.hadamard.version", 1, int(GGUFValueType.UINT32)),
        GgufKV("prism.hadamard.block_size", bsz, int(GGUFValueType.UINT32)),
        GgufKV("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard", int(GGUFValueType.STRING)),
        GgufKV("prism.hadamard.axis", "input-last-dimension", int(GGUFValueType.STRING)),
        GgufKV("prism.hadamard.weight_names", names, int(GGUFValueType.ARRAY), int(GGUFValueType.STRING)),
    ]
    if rot.gdn_v_grouped:
        kvs.append(GgufKV("prism.hadamard.gdn_v_grouped", True, int(GGUFValueType.BOOL)))

    if rot.signs == "identity":
        kvs.append(GgufKV("prism.hadamard.sign_mode", "identity", int(GGUFValueType.STRING)))
    else:
        kvs.append(GgufKV("prism.hadamard.sign_mode", "explicit", int(GGUFValueType.STRING)))
        # Collect unique input widths and build explicit sign vectors per width
        widths = sorted({w for _, w in folded_weights})
        sign_widths: list[int] = []
        sign_values: list[int] = []
        for w in widths:
            if w % bsz != 0:
                raise SystemExit(f"REFUSE: folded weight width {w} not divisible by block_size {bsz}")
            # Resolve sign tensor for this width (either exact width or tiled from block_size)
            if isinstance(rot.signs, str):
                raw_s = pf.get_sign_tensor(rot.signs)
            elif isinstance(rot.signs, dict):
                # Prefer exact matching tensor length, else block_size
                raw_s = None
                for tnm in rot.signs.values():
                    if tnm != "identity":
                        cand = pf.get_sign_tensor(tnm)
                        if cand.size == w:
                            raw_s = cand
                            break
                if raw_s is None:
                    first_tnm = next(v for v in rot.signs.values() if v != "identity")
                    raw_s = pf.get_sign_tensor(first_tnm)
            else:
                raise SystemExit(f"REFUSE: invalid rotation.signs: {rot.signs!r}")
            if raw_s.size == w:
                vec = raw_s
            elif raw_s.size == bsz:
                vec = np.tile(raw_s, w // bsz)
            else:
                raise SystemExit(
                    f"REFUSE: sign tensor length {raw_s.size} matches neither width {w} nor block_size {bsz}"
                )
            sign_widths.append(int(w))
            sign_values.extend(int(x) for x in vec.tolist())
        kvs.append(GgufKV("prism.hadamard.sign_widths", sign_widths, int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)))
        kvs.append(GgufKV("prism.hadamard.sign_values", sign_values, int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)))
    return kvs


def _plan_from_planes_uniform(
    body: GgufInput,
    pf: PlaneFile,
    alignment: int,
) -> PackPlan:
    arch = str(body.kv_value("general.architecture") or "")
    if not arch:
        raise SystemExit("REFUSE: body GGUF is missing general.architecture")
    plan = PackPlan(arch=arch, input_kind="body_plus_planes", layout="uniform", alignment=alignment)

    # Check if body has fused ffn_gate_up_exps while plane file provides separate gate/up
    body_names = set(body.tensor_map.keys())
    pf_names = set(pf.weights.keys())
    fused_from_separate: dict[str, tuple[str, str]] = {}
    consumed_separate: set[str] = set()
    for nm in sorted(body_names):
        if nm.endswith(".ffn_gate_up_exps.weight") and nm not in pf_names:
            prefix = nm[:-len("ffn_gate_up_exps.weight")]
            g_nm = prefix + "ffn_gate_exps.weight"
            u_nm = prefix + "ffn_up_exps.weight"
            if g_nm in pf_names and u_nm in pf_names:
                fused_from_separate[nm] = (g_nm, u_nm)
                consumed_separate.add(g_nm)
                consumed_separate.add(u_nm)

    # Refuse plane-file weights that don't match any tensor in the body GGUF
    unmatched = sorted(n for n in pf_names if n not in body_names and n not in consumed_separate)
    if unmatched:
        raise SystemExit(f"REFUSE: plane file contains weights absent from body GGUF: {unmatched[:5]}")

    folded_weights: list[tuple[str, int]] = []
    ref_tensors: list[OutputTensorSpec] = []

    for t in body.tensors:
        n_elems = int(math.prod(t.shape_c))
        t_in_name = type_name(t.ggml_type)

        if t.name not in pf_names and t.name not in fused_from_separate:
            spec = OutputTensorSpec(
                name=t.name, shape_c=t.shape_c, ggml_type=t.ggml_type, nbytes=t.nbytes,
                data_fn=lambda nm=t.name: body.tensor_u8_view(nm),
            )
            rep = TensorReportEntry(
                name=t.name, shape=list(t.shape_c), type_in=t_in_name, type_out=t_in_name,
                status="kept_as_source", n_elems=n_elems, bytes_out=t.nbytes,
                bpw=8.0 * t.nbytes / n_elems if n_elems else 0.0, reason="body tensor",
            )
            plan.tensors.append(PlannedTensor(spec=spec, report=rep))
            ref_tensors.append(spec)
            continue

        # Inspect metadata & small .planes map only during planning; stream packing in data_fn at write time
        def _read_planes_meta(nm: str) -> tuple[tuple[int, ...], bool, np.ndarray | None]:
            ent = pf.weights[nm]
            pl_arr: np.ndarray | None = None
            if ent.has_planes_map:
                pl_arr = np.array(pf.get_raw_tensor(f"{nm}.planes"), dtype=np.uint8, copy=True)
                if not np.all((pl_arr == 1) | (pl_arr == 2)):
                    raise SystemExit(f"REFUSE: {nm}.planes contains values outside {{1, 2}}")
                if np.any(pl_arr == 2) and not ent.has_p2:
                    raise SystemExit(f"REFUSE: {nm}.planes requests 2 planes, but .p2/.s2 are absent")
            return ent.logical_shape, ent.has_p2, pl_arr

        if t.name in fused_from_separate:
            g_nm, u_nm = fused_from_separate[t.name]
            g_sh, g_has2, gpl = _read_planes_meta(g_nm)
            u_sh, u_has2, upl = _read_planes_meta(u_nm)
            if g_sh != u_sh or len(g_sh) != 3:
                raise SystemExit(f"REFUSE: mismatched separate gate/up shapes {g_sh} vs {u_sh}")
            if g_has2 != u_has2:
                raise SystemExit(f"REFUSE: mismatched plane count between {g_nm} and {u_nm}")
            if gpl is not None and upl is not None and not np.array_equal(gpl, upl):
                raise SystemExit(f"REFUSE: mismatched .planes between {g_nm} and {u_nm}")
            w_shape = (g_sh[0], g_sh[1] + u_sh[1], g_sh[2])
            has_p2 = g_has2
            planes_arr = gpl if gpl is not None else upl
            src_pair: tuple[str, str] | None = (g_nm, u_nm)
        else:
            w_shape, has_p2, planes_arr = _read_planes_meta(t.name)
            src_pair = None

        if w_shape != t.shape_c:
            raise SystemExit(f"REFUSE: plane weight {t.name} shape {w_shape} != body shape {t.shape_c}")

        # Determine uniform output type: 1-plane -> TS_PTQ1_0; 2-plane or mixed 1p/2p -> TS_PTQ2_0 (1p padded with zero p2)
        use_1p_only = (not has_p2) or (planes_arr is not None and bool(np.all(planes_arr == 1)))
        out_type = GGML_TYPE_TS_PTQ1_0 if use_1p_only else GGML_TYPE_TS_PTQ2_0
        out_nbytes = tensor_nbytes(out_type, t.shape_c)

        rep = TensorReportEntry(
            name=t.name,
            shape=list(t.shape_c),
            type_in=f"planes({t_in_name})",
            type_out=type_name(out_type),
            status="packed",
            n_elems=n_elems,
            bytes_out=out_nbytes,
            bpw=8.0 * out_nbytes / n_elems if n_elems else 0.0,
        )

        pt_slot: list[PlannedTensor] = []

        def _make_uniform_plane_fns(
            nm: str, pair: tuple[str, str] | None, only_1p: bool, slot_ref: list[PlannedTensor]
        ) -> tuple[Callable[[], np.ndarray], Callable[[], np.ndarray]]:
            def _load_eff() -> tuple[list[np.ndarray], list[np.ndarray]]:
                if pair is not None:
                    gt1, gs1, gt2, gs2, gpl2 = pf.load_weight(pair[0])
                    ut1, us1, ut2, us2, upl2 = pf.load_weight(pair[1])
                    t1 = np.concatenate([gt1, ut1], axis=1)
                    s1 = np.concatenate([gs1, us1], axis=1)
                    t2 = np.concatenate([gt2, ut2], axis=1) if gt2 is not None and ut2 is not None else None
                    s2 = np.concatenate([gs2, us2], axis=1) if gs2 is not None and us2 is not None else None
                    pl = gpl2 if gpl2 is not None else upl2
                else:
                    t1, s1, t2, s2, pl = pf.load_weight(nm)
                if only_1p or t2 is None or s2 is None:
                    return [t1], [s1]
                if pl is not None:
                    mask1 = pl == 1
                    if np.any(mask1):
                        t2 = t2.copy()
                        s2 = s2.copy()
                        t2[mask1] = 0
                        s2[mask1] = np.float16(0.0)
                return [t1, t2], [s1, s2]

            def _encode() -> np.ndarray:
                tr_list, sc_list = _load_eff()
                exp_sha = sha256_array_f32(dequant_from_planes(tr_list, sc_list))
                slot_ref[0].expected_f32_sha256 = exp_sha
                slot_ref[0].source_f32_sha256 = exp_sha
                return np.frombuffer(rows_to_blocks(tr_list, sc_list), dtype=np.uint8)

            def _ref() -> np.ndarray:
                tr_list, sc_list = _load_eff()
                return np.ascontiguousarray(dequant_from_planes(tr_list, sc_list), dtype="<f4").view(np.uint8).ravel()

            return _encode, _ref

        encode_fn, ref_u8_fn = _make_uniform_plane_fns(t.name, src_pair, use_1p_only, pt_slot)
        spec = OutputTensorSpec(
            name=t.name,
            shape_c=t.shape_c,
            ggml_type=out_type,
            nbytes=out_nbytes,
            data_fn=encode_fn,
        )
        pt = PlannedTensor(
            spec=spec,
            report=rep,
            expected_f32_sha256=None,
            source_f32_sha256=None,
            check_readback=True,
        )
        pt_slot.append(pt)
        plan.tensors.append(pt)
        ref_tensors.append(
            OutputTensorSpec(
                name=t.name,
                shape_c=t.shape_c,
                ggml_type=GGML_TYPE_F32,
                nbytes=n_elems * 4,
                data_fn=ref_u8_fn,
            )
        )
        folded_weights.append((t.name, t.shape_c[-1]))

    hadamard_kvs = _build_prism_hadamard_kvs(pf, folded_weights)
    drop_kv = {kv.key for kv in body.kvs if kv.key.startswith("prism.hadamard.")} if hadamard_kvs else set()
    plan.kvs = _upsert_kvs(body.kvs, hadamard_kvs, drop_keys=drop_kv)
    plan.ref_kvs = list(plan.kvs)
    plan.ref_tensors = ref_tensors
    plan.rotation_summary = _extract_rotation_summary_from_kvs(plan.kvs)
    return plan


def _plan_from_planes_split_gear(
    body: GgufInput,
    pf: PlaneFile,
    alignment: int,
) -> PackPlan:
    arch = str(body.kv_value("general.architecture") or "")
    if arch not in SPLIT_GEAR_ARCHS:
        raise SystemExit(
            f"REFUSE: --layout split-gear is only supported for {sorted(SPLIT_GEAR_ARCHS)}, got arch={arch!r}"
        )
    if body.kv_value("tritspeed.layout") not in (None, "split_gear_fused"):
        raise SystemExit(f"REFUSE: body GGUF already has incompatible tritspeed.layout={body.kv_value('tritspeed.layout')!r}")

    plan = PackPlan(arch=arch, input_kind="body_plus_planes", layout="split_gear_fused", alignment=alignment)

    # Group plane-file expert weights by layer
    layer_pf: dict[int, dict[str, str]] = {}
    non_expert_pf: list[str] = []
    for nm in sorted(pf.weights.keys()):
        m = EXPERT_TENSOR_RE.match(nm)
        if m and m.group(1) is not None:
            li = int(m.group(1))
            kind = m.group(2)
            layer_pf.setdefault(li, {})[kind] = nm
        else:
            non_expert_pf.append(nm)
    if non_expert_pf:
        raise SystemExit(
            f"REFUSE: --layout split-gear only handles routed expert tensors from plane file; "
            f"got non-expert plane weights: {non_expert_pf[:5]}"
        )
    if not layer_pf:
        raise SystemExit("REFUSE: plane file contains no routed expert tensors for split-gear layout")

    # Identify body expert tensors per layer
    body_exp_by_layer: dict[int, list[str]] = {}
    for t in body.tensors:
        m = EXPERT_TENSOR_RE.match(t.name)
        if m:
            li = int(m.group(1) or m.group(4))
            body_exp_by_layer.setdefault(li, []).append(t.name)

    todo_layers = sorted(layer_pf.keys())
    for li in todo_layers:
        if li not in body_exp_by_layer:
            raise SystemExit(f"REFUSE: body GGUF has no expert tensors for layer {li}")
    drop_tensors = {nm for li in todo_layers for nm in body_exp_by_layer[li]}
    drop_tensors |= {t.name for t in body.tensors if t.name.startswith("tritspeed.rot_")}

    ref_tensors: list[OutputTensorSpec] = []

    # Copy all non-dropped body tensors
    for t in body.tensors:
        if t.name in drop_tensors:
            continue
        n_elems = int(math.prod(t.shape_c))
        t_in_name = type_name(t.ggml_type)
        spec = OutputTensorSpec(
            name=t.name, shape_c=t.shape_c, ggml_type=t.ggml_type, nbytes=t.nbytes,
            data_fn=lambda nm=t.name: body.tensor_u8_view(nm),
        )
        rep = TensorReportEntry(
            name=t.name, shape=list(t.shape_c), type_in=t_in_name, type_out=t_in_name,
            status="kept_as_source", n_elems=n_elems, bytes_out=t.nbytes,
            bpw=8.0 * t.nbytes / n_elems if n_elems else 0.0, reason="body tensor",
        )
        plan.tensors.append(PlannedTensor(spec=spec, report=rep))
        ref_tensors.append(spec)

    # Resolve rotation signs for split-gear (also needed to un-rotate --reference-out F32 experts)
    rot = pf.header.rotation
    s_in: np.ndarray | None = None
    s_mid: np.ndarray | None = None
    rot_kvs: list[GgufKV] = []
    if rot.mode == "hadamard":
        s_in = _resolve_plane_sign_vector(pf, "in", rot.block_in)
        s_mid = _resolve_plane_sign_vector(pf, "mid", rot.block_mid)
        s_in_bytes = np.ascontiguousarray(s_in, dtype=np.int8).tobytes()
        s_mid_bytes = np.ascontiguousarray(s_mid, dtype=np.int8).tobytes()
        in_sha = hashlib.sha256(s_in_bytes).hexdigest()
        mid_sha = hashlib.sha256(s_mid_bytes).hexdigest()
        rot_kvs = [
            GgufKV("tritspeed.rot_mode", "signed_hadamard", int(GGUFValueType.STRING)),
            GgufKV("tritspeed.rot_apply", "blockwise", int(GGUFValueType.STRING)),
            GgufKV("tritspeed.rot_in_dim", rot.block_in, int(GGUFValueType.UINT32)),
            GgufKV("tritspeed.rot_mid_dim", rot.block_mid, int(GGUFValueType.UINT32)),
            GgufKV("tritspeed.rot_in_sha256", in_sha, int(GGUFValueType.STRING)),
            GgufKV("tritspeed.rot_mid_sha256", mid_sha, int(GGUFValueType.STRING)),
        ]

    used_gears: set[str] = set()
    # Emit split-gear tensors per layer (streaming: read metadata + tiny .planes now, pack lazily in data_fn)
    def _sg_planes_meta(nm: str) -> tuple[tuple[int, ...], bool, np.ndarray | None]:
        ent = pf.weights[nm]
        pl_arr: np.ndarray | None = None
        if ent.has_planes_map:
            pl_arr = np.array(pf.get_raw_tensor(f"{nm}.planes"), dtype=np.uint8, copy=True)
            if not np.all((pl_arr == 1) | (pl_arr == 2)):
                raise SystemExit(f"REFUSE: {nm}.planes contains values outside {{1, 2}}")
            if np.any(pl_arr == 2) and not ent.has_p2:
                raise SystemExit(f"REFUSE: {nm}.planes requests 2 planes, but .p2/.s2 are absent")
        return ent.logical_shape, ent.has_p2, pl_arr

    for li in todo_layers:
        entry_map = layer_pf[li]
        if "down" not in entry_map:
            raise SystemExit(f"REFUSE: layer {li} missing ffn_down_exps in plane file")
        if "gate_up" in entry_map:
            gu_shape, gu_has2, gu_pl = _sg_planes_meta(entry_map["gate_up"])
        elif "gate" in entry_map and "up" in entry_map:
            g_sh, g_has2, gpl = _sg_planes_meta(entry_map["gate"])
            u_sh, u_has2, upl = _sg_planes_meta(entry_map["up"])
            if g_sh != u_sh or len(g_sh) != 3:
                raise SystemExit(f"REFUSE: layer {li} mismatched gate/up shapes {g_sh} vs {u_sh}")
            if g_has2 != u_has2:
                raise SystemExit(f"REFUSE: layer {li} mismatched plane count between gate and up")
            if gpl is not None and upl is not None and not np.array_equal(gpl, upl):
                raise SystemExit(f"REFUSE: layer {li} mismatched .planes between gate and up")
            gu_shape = (g_sh[0], g_sh[1] + u_sh[1], g_sh[2])
            gu_has2 = g_has2
            gu_pl = gpl if gpl is not None else upl
        else:
            raise SystemExit(f"REFUSE: layer {li} needs gate_up or both gate and up in plane file")

        dn_shape, dn_has2, dn_pl = _sg_planes_meta(entry_map["down"])

        E, two_I, D = gu_shape
        if dn_shape[0] != E or dn_shape[1] != D or dn_shape[2] * 2 != two_I:
            raise SystemExit(
                f"REFUSE: layer {li} shape mismatch gate_up={gu_shape} vs down={dn_shape}"
            )
        I = dn_shape[2]
        if (I % QK) != 0 or (D % QK) != 0:
            raise SystemExit(f"REFUSE: layer {li} widths D={D}, I={I} not multiples of 128")

        # Determine per-expert plane counts (1 or 2)
        if gu_pl is not None and dn_pl is not None and not np.array_equal(gu_pl, dn_pl):
            raise SystemExit(f"REFUSE: layer {li} mismatched .planes between gate_up and down")
        pl = gu_pl if gu_pl is not None else dn_pl
        if pl is None:
            has2 = gu_has2 and dn_has2
            pl = np.full((E,), 2 if has2 else 1, dtype=np.uint8)

        gears_for_e = ["ptq1_0" if int(pl[e]) == 1 else "ptq2_0" for e in range(E)]
        emap = np.zeros((2, E), dtype="<i2")

        def _load_layer_proj(emap_l: dict[str, str], is_down: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
            if is_down:
                t1, s1, t2, s2, _ = pf.load_weight(emap_l["down"])
                return t1, s1, t2, s2
            if "gate_up" in emap_l:
                t1, s1, t2, s2, _ = pf.load_weight(emap_l["gate_up"])
                return t1, s1, t2, s2
            gt1, gs1, gt2, gs2, _ = pf.load_weight(emap_l["gate"])
            ut1, us1, ut2, us2, _ = pf.load_weight(emap_l["up"])
            t1 = np.concatenate([gt1, ut1], axis=1)
            s1 = np.concatenate([gs1, us1], axis=1)
            t2 = np.concatenate([gt2, ut2], axis=1) if gt2 is not None and ut2 is not None else None
            s2 = np.concatenate([gs2, us2], axis=1) if gs2 is not None and us2 is not None else None
            return t1, s1, t2, s2

        for gear in ("ptq2_0", "ptq1_0"):
            mem = [e for e in range(E) if gears_for_e[e] == gear]
            if not mem:
                continue
            used_gears.add(gear)
            if len(mem) > 4096:
                raise SystemExit(f"REFUSE: layer {li} has {len(mem)} experts in gear {gear} (> 4096)")
            for slot, e in enumerate(mem):
                emap[0, e] = emap[1, e] = (GEAR_ID[gear] << 12) | slot

            g_type = GEAR_GGML_TYPE[gear]
            for proj_nm, shp, is_down in (
                (f"blk.{li}.ffn_gate_up_exps.{gear}", (len(mem), two_I, D), False),
                (f"blk.{li}.ffn_down_exps.{gear}", (len(mem), D, I), True),
            ):
                n_el = int(math.prod(shp))
                nb = tensor_nbytes(g_type, shp)
                rep = TensorReportEntry(
                    name=proj_nm, shape=list(shp), type_in="planes", type_out=type_name(g_type),
                    status="packed", n_elems=n_el, bytes_out=nb,
                    bpw=8.0 * nb / n_el if n_el else 0.0,
                )
                pt_slot: list[PlannedTensor] = []

                def _make_sg_encode(
                    emap_l: dict[str, str], is_dn: bool, mem_idx: list[int], g_name: str, slot_ref: list[PlannedTensor]
                ) -> Callable[[], np.ndarray]:
                    def _encode() -> np.ndarray:
                        t1, s1, t2, s2 = _load_layer_proj(emap_l, is_dn)
                        if g_name == "ptq1_0":
                            tr_l, sc_l = [t1[mem_idx]], [s1[mem_idx]]
                        else:
                            assert t2 is not None and s2 is not None
                            tr_l, sc_l = [t1[mem_idx], t2[mem_idx]], [s1[mem_idx], s2[mem_idx]]
                        sha_exp = sha256_array_f32(dequant_from_planes(tr_l, sc_l))
                        slot_ref[0].expected_f32_sha256 = sha_exp
                        slot_ref[0].source_f32_sha256 = sha_exp
                        return np.frombuffer(rows_to_blocks(tr_l, sc_l), dtype=np.uint8)
                    return _encode

                spec = OutputTensorSpec(
                    name=proj_nm, shape_c=shp, ggml_type=g_type, nbytes=nb,
                    data_fn=_make_sg_encode(entry_map, is_down, mem, gear, pt_slot),
                )
                pt = PlannedTensor(
                    spec=spec, report=rep,
                    expected_f32_sha256=None, source_f32_sha256=None,
                    check_readback=True,
                )
                pt_slot.append(pt)
                plan.tensors.append(pt)

        emap_bytes = np.ascontiguousarray(emap, dtype="<i2").tobytes()
        emap_spec = OutputTensorSpec(
            name=f"blk.{li}.ffn_exp_map", shape_c=(2, E), ggml_type=GGML_TYPE_I16, nbytes=len(emap_bytes),
            data_fn=lambda b=emap_bytes: np.frombuffer(b, dtype=np.uint8),
        )
        emap_rep = TensorReportEntry(
            name=f"blk.{li}.ffn_exp_map", shape=[2, E], type_in="generated", type_out="I16",
            status="added", n_elems=2 * E, bytes_out=len(emap_bytes), bpw=16.0,
        )
        plan.tensors.append(
            PlannedTensor(
                spec=emap_spec, report=emap_rep,
                expected_f32_sha256=sha256_array_f32(emap.astype(np.float32)),
                check_readback=True,
            )
        )

        # Lazy un-rotated F32 reference expert tensors (only evaluated if --reference-out is requested)
        def _make_sg_ref(
            emap_l: dict[str, str], pl_l: np.ndarray, is_dn: bool, slice_part: str = "full"
        ) -> Callable[[], np.ndarray]:
            def _ref() -> np.ndarray:
                t1, s1, t2, s2 = _load_layer_proj(emap_l, is_dn)
                arr = dequant_from_planes([t1], [s1])
                if t2 is not None and s2 is not None:
                    m2 = pl_l == 2
                    if np.any(m2):
                        arr[m2] = arr[m2] + dequant_from_planes([t2[m2]], [s2[m2]])
                if rot.mode == "hadamard" and s_in is not None and s_mid is not None:
                    bsz_r = rot.block_mid if is_dn else rot.block_in
                    sv_r = s_mid if is_dn else s_in
                    w_r = arr.shape[-1]
                    arr = (apply_hadamard_last_axis(arr, bsz_r) * np.tile(sv_r, w_r // bsz_r)).astype("<f4")
                else:
                    arr = np.ascontiguousarray(arr, dtype="<f4")
                if slice_part == "gate":
                    arr = np.ascontiguousarray(arr[:, : arr.shape[1] // 2, :], dtype="<f4")
                elif slice_part == "up":
                    arr = np.ascontiguousarray(arr[:, arr.shape[1] // 2 :, :], dtype="<f4")
                return arr.view(np.uint8).ravel()
            return _ref

        if f"blk.{li}.ffn_gate_up_exps.weight" in body.tensor_map:
            ref_tensors.append(
                OutputTensorSpec(
                    name=f"blk.{li}.ffn_gate_up_exps.weight", shape_c=(E, two_I, D),
                    ggml_type=GGML_TYPE_F32, nbytes=E * two_I * D * 4,
                    data_fn=_make_sg_ref(entry_map, pl, False, "full"),
                )
            )
        else:
            ref_tensors.append(
                OutputTensorSpec(
                    name=f"blk.{li}.ffn_gate_exps.weight", shape_c=(E, I, D),
                    ggml_type=GGML_TYPE_F32, nbytes=E * I * D * 4,
                    data_fn=_make_sg_ref(entry_map, pl, False, "gate"),
                )
            )
            ref_tensors.append(
                OutputTensorSpec(
                    name=f"blk.{li}.ffn_up_exps.weight", shape_c=(E, I, D),
                    ggml_type=GGML_TYPE_F32, nbytes=E * I * D * 4,
                    data_fn=_make_sg_ref(entry_map, pl, False, "up"),
                )
            )
        ref_tensors.append(
            OutputTensorSpec(
                name=f"blk.{li}.ffn_down_exps.weight", shape_c=(E, D, I),
                ggml_type=GGML_TYPE_F32, nbytes=E * D * I * 4,
                data_fn=_make_sg_ref(entry_map, pl, True, "full"),
            )
        )

    if rot.mode == "hadamard" and s_in is not None and s_mid is not None:
        for tnm, arr in (("tritspeed.rot_in_signs", s_in), ("tritspeed.rot_mid_signs", s_mid)):
            b = np.ascontiguousarray(arr, dtype=np.int8).tobytes()
            spec = OutputTensorSpec(
                name=tnm, shape_c=(arr.size,), ggml_type=GGML_TYPE_I8, nbytes=len(b),
                data_fn=lambda bb=b: np.frombuffer(bb, dtype=np.uint8),
            )
            rep = TensorReportEntry(
                name=tnm, shape=[arr.size], type_in="planes", type_out="I8",
                status="added", n_elems=arr.size, bytes_out=len(b), bpw=8.0,
            )
            plan.tensors.append(
                PlannedTensor(
                    spec=spec, report=rep,
                    expected_f32_sha256=sha256_array_f32(arr.astype(np.float32)),
                    check_readback=True,
                )
            )

    gear_ids_obj = {g: GEAR_ID[g] for g in sorted(used_gears, key=lambda x: GEAR_ID[x])}
    sg_kvs = [
        GgufKV("tritspeed.layout", "split_gear_fused", int(GGUFValueType.STRING)),
        GgufKV("tritspeed.exp_map_gear_ids", json.dumps(gear_ids_obj, separators=(",", ":")), int(GGUFValueType.STRING)),
        *rot_kvs,
    ]
    drop_ref_kv = {kv.key for kv in body.kvs if kv.key.startswith("tritspeed.")}
    plan.kvs = _upsert_kvs(body.kvs, sg_kvs, drop_keys={kv.key for kv in body.kvs if kv.key.startswith("tritspeed.rot_")})
    plan.ref_kvs = _upsert_kvs(body.kvs, [], drop_keys=drop_ref_kv)
    plan.ref_tensors = ref_tensors
    plan.rotation_summary = _extract_rotation_summary_from_kvs(plan.kvs)
    return plan


# ---------------------------------------------------------------------------
# Verification Suite (Checks 1, 2, 3, 4 from spec §3.5)
# ---------------------------------------------------------------------------

def run_ts_gguf_check_hash(check_bin: Path, gguf_path: Path) -> dict[str, tuple[int, str, int, str]]:
    """Run `ts-gguf-check hash <gguf_path>` -> {name: (type_id, type_name, n_elems, sha256)}."""
    proc = subprocess.run([str(check_bin), "hash", str(gguf_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(
            f"CHECK 1 FAILED: ts-gguf-check failed on {gguf_path} (rc={proc.returncode}):\n{proc.stderr}"
        )
    out: dict[str, tuple[int, str, int, str]] = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 5:
            raise SystemExit(f"CHECK 1 FAILED: malformed ts-gguf-check line: {line!r}")
        out[parts[0]] = (int(parts[1]), parts[2], int(parts[3]), parts[4])
    return out


def run_ts_gguf_check_diff(check_bin: Path, src_path: Path, out_path: Path, tensors: Sequence[str]) -> dict[str, tuple[int, float, float]]:
    """Run `ts-gguf-check diff` -> {name: (bit_mismatches, max_abs, max_rel)}."""
    cmd = [str(check_bin), "diff", str(src_path), str(out_path)]
    for t in tensors:
        cmd.extend(["--tensor", t])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"CHECK 2 FAILED: ts-gguf-check diff failed (rc={proc.returncode}):\n{proc.stderr}")
    res: dict[str, tuple[int, float, float]] = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        nm, mm, ma, mr = line.split("\t")
        res[nm] = (int(mm), float(ma), float(mr))
    return res


def run_check3_load_and_run(
    eval_bin: Path,
    out_gguf: Path,
    ref_gguf: Path | None,
    n_tokens: int = 32,
    n_threads: int = 4,
) -> dict[str, Any]:
    """Run Check 3: load & greedy-decode 32 tokens on 4 fixed public prompts across CPU + GPU if present."""
    b_proc = subprocess.run([str(eval_bin), "backends"], capture_output=True, text=True, check=False)
    backends = ["CPU"]
    if b_proc.returncode == 0:
        found = [ln.strip() for ln in b_proc.stdout.splitlines() if ln.strip()]
        if found:
            backends = found

    with tempfile.TemporaryDirectory(prefix="ts-pack-check3-") as td:
        td_p = Path(td)
        prompt_file = td_p / "prompts.nul"
        prompt_file.write_bytes(("\0".join(CHECK3_PROMPTS) + "\0").encode("utf-8"))

        ref_logits: np.ndarray | None = None
        if ref_gguf is not None:
            ref_bin = td_p / "ref_logits.bin"
            r_proc = subprocess.run(
                [str(eval_bin), "run", "-m", str(ref_gguf), "-f", str(prompt_file),
                 "-n", str(n_tokens), "-ngl", "0", "-t", str(n_threads), "-o", str(ref_bin)],
                capture_output=True, text=True, check=False,
            )
            if r_proc.returncode != 0:
                raise SystemExit(
                    f"CHECK 3 FAILED: float reference {ref_gguf} failed to load/run:\n{r_proc.stderr}"
                )
            r_meta = json.loads(r_proc.stdout)
            n_vocab = int(r_meta["n_vocab"])
            ref_logits = np.fromfile(ref_bin, dtype="<f4").reshape(len(CHECK3_PROMPTS) * n_tokens, n_vocab)

        results: list[BackendRunResult] = []
        for idx, bname in enumerate(backends):
            ngl = 0 if bname == "CPU" else 999
            out_bin = td_p / f"out_{idx}.bin"
            proc = subprocess.run(
                [str(eval_bin), "run", "-m", str(out_gguf), "-f", str(prompt_file),
                 "-n", str(n_tokens), "-ngl", str(ngl), "-t", str(n_threads), "-o", str(out_bin)],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode == 2:
                raise SystemExit(f"CHECK 3 FAILED: NaN/Inf logits detected on backend {bname}!\n{proc.stderr}")
            if proc.returncode != 0:
                raise SystemExit(
                    f"CHECK 3 FAILED: load/run failed on backend {bname} (rc={proc.returncode}):\n{proc.stderr}"
                )
            meta = json.loads(proc.stdout)
            if meta.get("has_nan"):
                raise SystemExit(f"CHECK 3 FAILED: NaN/Inf logits detected on backend {bname}!")
            top1 = kl_mean = kl_max = kl_step0_max = None
            if ref_logits is not None:
                n_vocab = int(meta["n_vocab"])
                test_logits = np.fromfile(out_bin, dtype="<f4").reshape(len(CHECK3_PROMPTS) * n_tokens, n_vocab)
                top1, kl_mean, kl_max = _compute_kl_and_top1(ref_logits, test_logits)
                _, _, kl_step0_max = _compute_kl_and_top1(ref_logits[0::n_tokens], test_logits[0::n_tokens])
            results.append(
                BackendRunResult(
                    backend=bname,
                    loaded=True,
                    has_nan=False,
                    n_prompts=len(CHECK3_PROMPTS),
                    n_tokens_per_prompt=n_tokens,
                    top1_agreement=top1,
                    kl_mean=kl_mean,
                    kl_max=kl_max,
                    kl_step0_max=kl_step0_max,
                )
            )
    return {
        "ok": True,
        "reference": str(ref_gguf) if ref_gguf else None,
        "backends": [vars(r) for r in results],
    }


# ---------------------------------------------------------------------------
# Main packing orchestration
# ---------------------------------------------------------------------------

def pack_model(
    in_path: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    *,
    planes_path: str | os.PathLike[str] | None = None,
    layout: str = "uniform",
    alignment: int = 16384,
    allow_scale_rounding: bool = False,
    strict: bool = False,
    keep_regex: str | None = None,
    reference_out: str | os.PathLike[str] | None = None,
    check_bin: str | os.PathLike[str] | None = None,
    eval_bin: str | os.PathLike[str] | None = None,
    run_check3: bool = True,
    check3_tokens: int = 32,
    threads: int = 4,
    overwrite: bool = False,
    report_json: str | os.PathLike[str] | None = None,
    report_txt: str | os.PathLike[str] | None = None,
    transforms: Sequence[Callable[[PackPlan], None]] = (),
    log: Callable[[str], None] = print,
) -> PackReport:
    in_p = Path(in_path)
    out_p = Path(out_path)
    if out_p.exists() and not overwrite:
        raise SystemExit(f"REFUSE: output file {out_p} already exists (pass --overwrite to replace)")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0 or alignment < 32:
        raise SystemExit(f"REFUSE: alignment must be a power of 2 >= 32, got {alignment}")
    if layout not in ("uniform", "split-gear"):
        raise SystemExit(f"REFUSE: unknown layout {layout!r} (want 'uniform' or 'split-gear')")

    check_tool = find_tool_binary(str(check_bin) if check_bin else None, "ts-gguf-check")
    if check_tool is None:
        raise SystemExit(
            "REFUSE: ts-gguf-check binary not found (build via `tools/build-tools.sh <llama.cpp> <build-dir>` "
            "or pass --check-bin)"
        )
    eval_tool = find_tool_binary(str(eval_bin) if eval_bin else None, "ts-pack-eval") if run_check3 else None
    if run_check3 and eval_tool is None:
        raise SystemExit(
            "REFUSE: ts-pack-eval binary not found for Check 3 (build via `tools/build-tools.sh <llama.cpp> <build-dir>`, "
            "pass --eval-bin, or pass --no-check-run)"
        )

    keep_re = re.compile(keep_regex) if keep_regex else None
    git_sha = get_git_sha()
    sources = [{"path": str(in_p), "sha256": sha256_file(in_p)}]
    if planes_path:
        sources.append({"path": str(planes_path), "sha256": sha256_file(planes_path)})

    partial_p = Path(str(out_p) + ".partial")
    try:
        with GgufInput(in_p) as gguf_in:
            input_kind = detect_input_kind(gguf_in, str(planes_path) if planes_path else None)
            if layout == "split-gear" and input_kind != "body_plus_planes":
                raise SystemExit("REFUSE: --layout split-gear requires a plane file (--planes)")

            pf: PlaneFile | None = PlaneFile(planes_path) if planes_path else None
            try:
                if input_kind in ("float_gguf", "ternary_gguf"):
                    plan = _plan_from_gguf(
                        gguf_in, input_kind, alignment, allow_scale_rounding, strict, keep_re
                    )
                elif layout == "uniform":
                    assert pf is not None
                    plan = _plan_from_planes_uniform(gguf_in, pf, alignment)
                else:
                    assert pf is not None
                    plan = _plan_from_planes_split_gear(gguf_in, pf, alignment)

                # Pluggable Part C transform hooks (keep lists, replacement routers, corrections)
                for fn in transforms:
                    fn(plan)

                # Build tritspeed.format_version, tritspeed.type_registry (only used types), tritspeed.builder
                used_types = [pt.spec.ggml_type for pt in plan.tensors]
                reg_json = build_type_registry_json(used_types)
                builder_info = {
                    "tool": "tritspeed-pack",
                    "version": __version__,
                    "git_sha": git_sha,
                    "sources": sources,
                }
                meta_kvs = [
                    GgufKV("tritspeed.format_version", 2, int(GGUFValueType.UINT32)),
                    GgufKV("tritspeed.type_registry", reg_json, int(GGUFValueType.STRING)),
                    GgufKV("tritspeed.builder", json.dumps(builder_info, separators=(",", ":")), int(GGUFValueType.STRING)),
                ]
                final_kvs = _upsert_kvs(plan.kvs, meta_kvs)

                # Stream output GGUF to <out>.partial via stock gguf-py; rename to <out> only after Checks 1-3 pass
                write_gguf_via_gguf_py(
                    partial_p,
                    arch=plan.arch,
                    kvs=final_kvs,
                    tensors=[pt.spec for pt in plan.tensors],
                    alignment=alignment,
                    atomic=False,
                )

                # Determine stock-loadability of input for Check 2 & Check 3 default reference
                src_is_ggml_readable = (
                    input_kind == "float_gguf"
                    or (
                        input_kind == "ternary_gguf"
                        and all(
                            pt.report.type_in not in ("PRISM_PQ2_0", "PRISM_PTQ1_0")
                            for pt in plan.tensors
                        )
                    )
                )

                # Optionally emit --reference-out F32 GGUF
                ref_path: Path | None = None
                if reference_out:
                    ref_path = Path(reference_out)
                    if plan.ref_tensors is not None and plan.ref_kvs is not None:
                        r_tensors = plan.ref_tensors
                        r_kvs = plan.ref_kvs
                    else:
                        r_tensors = []
                        for pt in plan.tensors:
                            if pt.reference_f32_fn is not None:
                                r_tensors.append(
                                    OutputTensorSpec(
                                        name=pt.spec.name,
                                        shape_c=pt.spec.shape_c,
                                        ggml_type=GGML_TYPE_F32,
                                        nbytes=int(math.prod(pt.spec.shape_c)) * 4,
                                        data_fn=lambda fn=pt.reference_f32_fn: np.ascontiguousarray(
                                            fn(), dtype="<f4"
                                        ).view(np.uint8).ravel(),
                                    )
                                )
                            else:
                                r_tensors.append(pt.spec)
                        r_kvs = plan.kvs
                    write_gguf_via_gguf_py(ref_path, arch=plan.arch, kvs=r_kvs, tensors=r_tensors, alignment=32)
                elif src_is_ggml_readable:
                    # Stock-loadable float or ternary GGUF (Q2_0/TQ1_0/TQ2_0) is the Check 3 logits reference by default
                    ref_path = in_p
            finally:
                if pf is not None:
                    pf.close()

        # ---- Check 1: Bit-identical read-back via ts-gguf-check (ggml's own to_float) ----
        actual_hashes = run_ts_gguf_check_hash(check_tool, partial_p)
        n_checked = 0
        for pt in plan.tensors:
            if not pt.check_readback:
                continue
            if pt.spec.name not in actual_hashes:
                raise SystemExit(f"CHECK 1 FAILED: tensor {pt.spec.name!r} missing from ts-gguf-check output")
            tid, _tname, _nel, got_sha = actual_hashes[pt.spec.name]
            pt.report.readback_sha256 = got_sha
            if tid != pt.spec.ggml_type:
                raise SystemExit(
                    f"CHECK 1 FAILED: tensor {pt.spec.name!r} type mismatch (wrote {pt.spec.ggml_type}, read {tid})"
                )
            if pt.expected_f32_sha256 is not None and got_sha != pt.expected_f32_sha256:
                pt.report.readback_ok = False
                raise SystemExit(
                    f"CHECK 1 FAILED: bit-identical read-back mismatch on {pt.spec.name!r} "
                    f"(expected {pt.expected_f32_sha256}, ggml decoded {got_sha})"
                )
            pt.report.readback_ok = True
            n_checked += 1

        # ---- Check 2: Source fidelity ----
        any_rounding = any(pt.needs_scale_rounding for pt in plan.tensors)
        source_max_rel = 0.0
        bit_exact_all = True
        if src_is_ggml_readable and any_rounding:
            diff_names = [pt.spec.name for pt in plan.tensors if pt.check_readback and pt.needs_scale_rounding]
            diffs = run_ts_gguf_check_diff(check_tool, in_p, partial_p, diff_names)
            for pt in plan.tensors:
                if not pt.check_readback:
                    continue
                if pt.spec.name in diffs:
                    mm, _mabs, mrel = diffs[pt.spec.name]
                    pt.report.source_max_rel_err = mrel
                    pt.report.source_fidelity_ok = math.isfinite(mrel)
                    source_max_rel = max(source_max_rel, mrel)
                    if mm > 0:
                        bit_exact_all = False
                elif pt.source_f32_sha256 is not None:
                    ok = pt.report.readback_sha256 == pt.source_f32_sha256
                    pt.report.source_fidelity_ok = ok
                    if not ok:
                        raise SystemExit(f"CHECK 2 FAILED: unexpected source mismatch on {pt.spec.name!r}")
        else:
            src_ggml_hashes = run_ts_gguf_check_hash(check_tool, in_p) if src_is_ggml_readable else None
            for pt in plan.tensors:
                if not pt.check_readback:
                    continue
                expected_src_sha = (
                    src_ggml_hashes[pt.spec.name][3]
                    if (src_ggml_hashes is not None and pt.spec.name in src_ggml_hashes)
                    else pt.source_f32_sha256
                )
                if expected_src_sha is None:
                    continue
                if pt.report.readback_sha256 != expected_src_sha:
                    pt.report.source_fidelity_ok = False
                    raise SystemExit(
                        f"CHECK 2 FAILED: source fidelity mismatch on {pt.spec.name!r} "
                        f"(source {expected_src_sha} != output {pt.report.readback_sha256})"
                    )
                pt.report.source_fidelity_ok = True

        # ---- Check 3: Load and run ----
        check3_res: dict[str, Any] | None = None
        if run_check3 and eval_tool is not None:
            check3_res = run_check3_load_and_run(
                eval_tool, partial_p, ref_path, n_tokens=check3_tokens, n_threads=threads
            )

        # All checks passed: atomically publish <out>.partial -> <out>
        os.replace(partial_p, out_p)
    except BaseException:
        if partial_p.exists():
            try:
                partial_p.unlink()
            except OSError:
                pass
        raise

    # ---- Check 4: Report ----
    out_sha = sha256_file(out_p)
    report = PackReport(
        tool="tritspeed-pack",
        version=__version__,
        git_sha=git_sha,
        input_kind=input_kind,
        arch=plan.arch,
        layout=plan.layout,
        alignment=alignment,
        sources=sources,
        output_path=str(out_p),
        output_sha256=out_sha,
        rotation=plan.rotation_summary,
        type_registry=json.loads(reg_json),
        tensors=[pt.report for pt in plan.tensors],
        checks={
            "readback": {"ok": True, "n_checked": n_checked},
            "source_fidelity": {
                "ok": True,
                "bit_exact": bit_exact_all,
                "max_rel_err": source_max_rel,
            },
            **({"load_and_run": check3_res} if check3_res is not None else {}),
        },
    )
    report.finalize_summary()

    json_p = Path(report_json) if report_json else Path(str(out_p) + ".report.json")
    txt_p = Path(report_txt) if report_txt else None
    report.write(json_path=json_p, txt_path=txt_p)
    log(report.to_text())
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_pack_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--in", dest="in_path", required=True, help="Input GGUF (float, ternary, or body GGUF)")
    ap.add_argument("--planes", default="", help="Optional *.tsplanes.safetensors plane file (Input Kind 3)")
    ap.add_argument("--out", dest="out_path", required=True, help="Output TritSpeed GGUF path")
    ap.add_argument("--layout", choices=("uniform", "split-gear"), default="uniform", help="Output layout (default: uniform)")
    ap.add_argument("--alignment", type=int, default=16384, help="GGUF tensor alignment in bytes (default: 16384)")
    ap.add_argument("--allow-scale-rounding", action="store_true", help="Permit fp16 rounding of non-fp16 float scales")
    ap.add_argument("--strict", action="store_true", help="Refuse if any candidate tensor is not exact ternary")
    ap.add_argument("--keep-regex", default="", help="Optional regex of tensor names to always keep as source")
    ap.add_argument("--reference-out", default="", help="Optional path to write an F32 reference GGUF for Check 3")
    ap.add_argument("--check-bin", default="", help="Path to ts-gguf-check binary")
    ap.add_argument("--eval-bin", default="", help="Path to ts-pack-eval binary")
    ap.add_argument("--no-check-run", action="store_true", help="Skip Check 3 load-and-run (Checks 1 & 2 still run)")
    ap.add_argument("--check-tokens", type=int, default=32, help="Greedy tokens per prompt in Check 3 (default: 32)")
    ap.add_argument("-t", "--threads", type=int, default=4, help="CPU threads for Check 3 (default: 4)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output file")
    ap.add_argument("--report-json", default="", help="Path for JSON report (default: <out>.report.json)")
    ap.add_argument("--report-txt", default="", help="Optional path for text report")


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    # Support both `tritspeed-pack pack --in ...` and `tritspeed-pack --in ...`
    # so sibling subcommands (e.g. Part C `tritspeed-pack lora`) plug in cleanly.
    if args_list and args_list[0] == "pack":
        args_list = args_list[1:]
    ap = argparse.ArgumentParser(
        prog="tritspeed-pack",
        description="Pack ternary models (float GGUF, ternary GGUF, or body GGUF + plane file) into TritSpeed v2 GGUF.",
    )
    _add_pack_args(ap)
    ns = ap.parse_args(args_list)
    pack_model(
        in_path=ns.in_path,
        out_path=ns.out_path,
        planes_path=ns.planes or None,
        layout=ns.layout,
        alignment=ns.alignment,
        allow_scale_rounding=ns.allow_scale_rounding,
        strict=ns.strict,
        keep_regex=ns.keep_regex or None,
        reference_out=ns.reference_out or None,
        check_bin=ns.check_bin or None,
        eval_bin=ns.eval_bin or None,
        run_check3=not ns.no_check_run,
        check3_tokens=ns.check_tokens,
        threads=ns.threads,
        overwrite=ns.overwrite,
        report_json=ns.report_json or None,
        report_txt=ns.report_txt or None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
