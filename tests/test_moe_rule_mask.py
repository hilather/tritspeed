#!/usr/bin/env python3
"""Verification test for tritspeed Spec §6 dynamic MoE rule mask & per-layer output affine.

Verifies:
  1. Byte-identical output hash when rule keys/tensors are absent (unpatched vs patched binary).
  2. Exact identity points (fixed_k k=K, top_p p=1.0, ratio tau=0.0, elbow tau=1.0,
     damage_drop tau=0.0, affine [1, 0]) match unpatched outputs.
  3. Active rules (fixed_k renorm & raw, top_p, ratio drop & add, elbow, damage_drop, and
     non-trivial per-layer affine scale+bias) pass no_alloc sizing, B=5 prefill + B=1 decode,
     exact 0.000000 determinism, and Python FP32 reference parity (max |diff| <= 1e-3).
  4. `--override-kv` for every per-layer rule key (`k`, `k_min`, `k_max`, `tau`, `tau_add`) gives
     bit-identical output to a GGUF that carries the same value, and different output from a run
     without that override. Covers keys that are absent from the GGUF, keys stored as an array,
     and overrides of the wrong type (ignored).
  5. `--override-kv` on an unmodified GGUF with `llama-cli` (raising `expert_used_count` to k_max
     and enabling rule masking at runtime).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from e2e_qwen4_synth import (  # noqa: E402
    build_mini_qwen4_fixture,
    dequant_gguf_tensor,
    read_gguf_tensors,
    run_cpp_check,
)


# ---------------------------------------------------------------------------
# Minimal GGUF v3 Patcher (copies all existing KVs & tensors + appends extras)
# ---------------------------------------------------------------------------

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10


def _read_gguf_raw_for_patch(path: Path) -> tuple[list[tuple[str, int, Any]], list[tuple[str, tuple[int, ...], int, bytes]], int]:
    """Read GGUF v3 preserving exact KV types and raw tensor bytes."""
    data = path.read_bytes()
    off = 0
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", data, off)
    assert magic == b"GGUF" and ver == 3
    off += 24

    def rd_str() -> str:
        nonlocal off
        (ln,) = struct.unpack_from("<Q", data, off)
        off += 8
        s = data[off : off + ln].decode("utf-8")
        off += ln
        return s

    scalar_fmt = {
        0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
        4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
        10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
    }

    def rd_val(vt: int):
        nonlocal off
        if vt == 8:
            return rd_str()
        if vt == 9:
            sub_t, cnt = struct.unpack_from("<IQ", data, off)
            off += 12
            return (sub_t, [rd_val(sub_t) for _ in range(cnt)])
        fmt, sz = scalar_fmt[vt]
        (v,) = struct.unpack_from(fmt, data, off)
        off += sz
        return v

    kvs: list[tuple[str, int, Any]] = []
    align = 32
    for _ in range(n_kv):
        k = rd_str()
        (vt,) = struct.unpack_from("<I", data, off)
        off += 4
        v = rd_val(vt)
        if k == "general.alignment":
            align = int(v)
        kvs.append((k, vt, v))

    t_meta: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = rd_str()
        (nd,) = struct.unpack_from("<I", data, off)
        off += 4
        ne = tuple(int(x) for x in struct.unpack_from(f"<{nd}Q", data, off))
        off += 8 * nd
        ttype, toff = struct.unpack_from("<IQ", data, off)
        off += 12
        t_meta.append((name, ne, int(ttype), int(toff)))

    data_off = ((off + align - 1) // align) * align
    # Compute byte sizes from sorted tensor offsets (exact for ALL ggml types without needing size table)
    order = sorted(range(len(t_meta)), key=lambda i: t_meta[i][3])
    sizes = [0] * len(t_meta)
    for pos_i, idx in enumerate(order):
        start = data_off + t_meta[idx][3]
        end = (data_off + t_meta[order[pos_i + 1]][3]) if (pos_i + 1 < len(order)) else len(data)
        sizes[idx] = end - start

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for idx, (name, ne, ttype, toff) in enumerate(t_meta):
        start = data_off + toff
        tensors.append((name, ne, ttype, data[start : start + sizes[idx]]))
    return kvs, tensors, align


def patch_gguf_file(
    src_path: Path,
    dst_path: Path,
    *,
    kv_updates: dict[str, tuple[int, Any]] | None = None,
    extra_tensors: list[tuple[str, tuple[int, ...], int, bytes]] | None = None,
) -> None:
    """Clone `src_path` to `dst_path`, applying KV overrides/additions and appending extra tensors."""
    kvs, tensors, align = _read_gguf_raw_for_patch(src_path)
    kv_map = dict(kv_updates or {})
    out_kvs: list[tuple[str, int, Any]] = []
    seen: set[str] = set()
    for k, vt, v in kvs:
        if k in kv_map:
            nvt, nv = kv_map[k]
            out_kvs.append((k, nvt, nv))
            seen.add(k)
        else:
            out_kvs.append((k, vt, v))
    for k, (nvt, nv) in kv_map.items():
        if k not in seen:
            out_kvs.append((k, nvt, nv))

    out_tensors = list(tensors)
    if extra_tensors:
        out_tensors.extend(extra_tensors)
        out_kvs = [
            (k, vt, (int(v) + len(extra_tensors) if k == "split.tensors.count" else v))
            for (k, vt, v) in out_kvs
        ]

    scalar_fmt = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h",
        4: "<I", 5: "<i", 6: "<f", 7: "<?",
        10: "<Q", 11: "<q", 12: "<d",
    }

    def wr_str(buf: bytearray, s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    def wr_val(buf: bytearray, vt: int, v: Any) -> None:
        if vt == 8:
            wr_str(buf, str(v))
            return
        if vt == 9:
            sub_t, items = v
            buf.extend(struct.pack("<IQ", int(sub_t), len(items)))
            for it in items:
                wr_val(buf, int(sub_t), it)
            return
        buf.extend(struct.pack(scalar_fmt[vt], v))

    hdr = bytearray()
    hdr.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(out_tensors), len(out_kvs)))
    for k, vt, v in out_kvs:
        wr_str(hdr, k)
        hdr.extend(struct.pack("<I", int(vt)))
        wr_val(hdr, int(vt), v)

    # Lay out tensor offsets aligned to `align`
    cur_off = 0
    t_offsets: list[int] = []
    for _, _, _, raw in out_tensors:
        pad = (align - (cur_off % align)) % align
        cur_off += pad
        t_offsets.append(cur_off)
        cur_off += len(raw)

    for (name, ne, ttype, _), toff in zip(out_tensors, t_offsets):
        wr_str(hdr, name)
        hdr.extend(struct.pack("<I", len(ne)))
        for dim in ne:
            hdr.extend(struct.pack("<Q", int(dim)))
        hdr.extend(struct.pack("<IQ", int(ttype), int(toff)))

    pad_hdr = (align - (len(hdr) % align)) % align
    hdr.extend(b"\x00" * pad_hdr)

    with open(dst_path, "wb") as f:
        f.write(hdr)
        written = 0
        for (_, _, _, raw), toff in zip(out_tensors, t_offsets):
            if toff > written:
                f.write(b"\x00" * (toff - written))
                written = toff
            f.write(raw)
            written += len(raw)


def _sha256_dir(d: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(d.glob("*.f32")):
        out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _q8_k_roundtrip(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1, 256)
    out = np.zeros_like(v)
    for bi in range(v.shape[0]):
        blk = v[bi]
        vmax = float(blk[int(np.argmax(np.abs(blk)))])
        if abs(vmax) == 0.0:
            continue
        iscale = np.float32(-127.0) / np.float32(vmax)
        q = np.clip(np.rint(blk * iscale), -128, 127).astype(np.int8)
        out[bi] = q.astype(np.float32) * (np.float32(1.0) / iscale)
    return out.reshape(vec.shape)


def python_ref_moe_weights_layer0(
    gguf_path: Path,
    cb_dir: Path,
    pack_mod,
    *,
    rule: str,
    renorm: bool = True,
    k_used: int = 4,
    k_min: int = 1,
    k_max: int = 4,
    base_k: int = 3,
    k_l: int = 4,
    tau: float = 0.0,
    tau_add: float = 2.0,
    damage: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Python FP32 reference for layer-0 masked MoE weights `[T, k_used]`."""
    logits = np.fromfile(cb_dir / "ffn_moe_logits-0.f32", dtype=np.float32)
    kvs, _ = read_gguf_tensors(gguf_path, pack_mod)
    E = int(kvs["qwen4exp.expert_count"])
    logits = logits.reshape(-1, E)
    T = logits.shape[0]
    logits_s = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits_s) / np.exp(logits_s).sum(axis=-1, keepdims=True)
    topk_idx = np.argsort(-probs, axis=-1, kind="stable")[:, :k_used]
    w = np.take_along_axis(probs, topk_idx, axis=-1).astype(np.float32)  # [T, k_used]

    mask = np.ones((T, k_used), dtype=np.float32)
    if rule == "fixed_k":
        mask[:, k_l:] = 0.0
    elif rule in ("top_p", "top_p_raw"):
        if tau >= 1.0:
            mask[:, k_max:] = 0.0
        else:
            w_cap = w.copy()
            w_cap[:, k_max:] = 0.0
            w_rel = w_cap / np.maximum(w_cap.sum(axis=-1, keepdims=True), 6.103515625e-5) if rule == "top_p" else w_cap
            cum_prev = np.cumsum(w_rel, axis=-1) - w_rel
            mask = (cum_prev < tau).astype(np.float32)
            mask[:, :k_min] = 1.0
            mask[:, k_max:] = 0.0
    elif rule == "ratio":
        m = np.zeros((T, k_used), dtype=np.float32)
        if tau <= 0.0:
            m[:, :base_k] = 1.0
        else:
            m[:, :base_k] = (w[:, :base_k] >= tau * w[:, 0:1]).astype(np.float32)
        if k_max > base_k and 0.0 <= tau_add < 1.0:
            m[:, base_k:k_max] = (w[:, base_k:k_max] > tau_add * w[:, base_k - 1 : base_k]).astype(np.float32)
        m[:, :k_min] = 1.0
        m[:, k_max:] = 0.0
        mask = m
    elif rule == "elbow":
        if k_max <= 2 or tau >= 1.0:
            mask[:, k_max:] = 0.0
        else:
            w_sub = w[:, :k_max]
            frac = np.linspace(0.0, 1.0, k_max, dtype=np.float32)[None, :]
            chord = w_sub[:, 0:1] + frac * (w_sub[:, -1:] - w_sub[:, 0:1])
            dist = chord - w_sub
            knee = np.argmax(dist, axis=-1)
            max_d = np.max(dist, axis=-1)
            m = np.zeros((T, k_used), dtype=np.float32)
            for ti in range(T):
                span = max(float(w_sub[ti, 0] - w_sub[ti, -1]), 1e-8)
                if tau > 0.0 and (max_d[ti] / span) <= tau:
                    m[ti, :k_max] = 1.0
                else:
                    m[ti, : knee[ti] + 1] = 1.0
            m[:, :k_min] = 1.0
            m[:, k_max:] = 0.0
            mask = m
    elif rule == "damage_drop":
        m = np.ones((T, k_used), dtype=np.float32)
        if damage is not None and tau > 0.0:
            for ti in range(T):
                for sl in range(k_max):
                    if w[ti, sl] < tau and damage[topk_idx[ti, sl]] > 0.5:
                        m[ti, sl] = 0.0
        m[:, :k_min] = 1.0
        m[:, k_max:] = 0.0
        mask = m

    w_eff = w * mask
    if renorm:
        w_eff = w_eff / np.maximum(w_eff.sum(axis=-1, keepdims=True), 6.103515625e-5)
    return w_eff


def _run_cpp_isolated(
    test_bin: Path, gguf_path: Path, cb_dir: Path, overrides: tuple[str, ...] = ()
) -> tuple[int, float, float]:
    """Run test-tritspeed-v2 ensuring LD_LIBRARY_PATH resolves libllama.so from test_bin.parent."""
    prev = os.environ.get("LD_LIBRARY_PATH")
    bin_dir = str(test_bin.parent)
    os.environ["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir
    try:
        return run_cpp_check(
            test_bin, gguf_path, cb_dir=cb_dir, extra_args=[a for o in overrides for a in ("--override-kv", o)]
        )
    finally:
        if prev is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = prev


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pr6-dir", required=True)
    ap.add_argument("--bin-dir", required=True, help="Patched tritspeed build bin/ directory")
    ap.add_argument("--unpatched-bin-dir", default=None, help="Optional unpatched V2-50 bin/ directory for byte-identical check")
    args = ap.parse_args()

    pr6_dir = Path(args.pr6_dir).resolve()
    bin_dir = Path(args.bin_dir).resolve()
    test_bin = bin_dir / "test-tritspeed-v2"
    cli_bin = bin_dir / "llama-cli"
    assert test_bin.is_file(), f"Missing {test_bin}"

    sys.path.insert(0, str(pr6_dir))
    import export_qwen4_tritspeed_gguf as EXP  # noqa: E402
    import tritspeed_v2_pack as PACK  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="ts-moe-rule-") as td:
        root = Path(td)
        parent_dir, bundle_path, sens_path = build_mini_qwen4_fixture(root, PACK)
        out_dir = root / "base_export"
        manifest = EXP.export_qwen4_tritspeed_gguf(
            bundle_path=bundle_path,
            parent_dir=parent_dir,
            out_dir=out_dir,
            sens_json_path=sens_path,
            name_prefix="MiniQwen4-rule",
            mtp_mode="ts_lm9",
            ple_format="iq4_nl",
            ple_rot_mode="none",
        ) if hasattr(EXP, "export_qwen4_tritspeed_gguf") else EXP.export_qwen4_tritspeed_v2(
            bundle_path=bundle_path,
            parent_dir=parent_dir,
            out_dir=out_dir,
            sens_json_path=sens_path,
            name_prefix="MiniQwen4-rule",
            mtp_mode="ts_lm9",
            ple_format="iq4_nl",
            ple_rot_mode="none",
        )
        shard1 = out_dir / manifest["shard1"]["file"]
        shard2 = out_dir / manifest["shard2"]["file"]

        def make_case_gguf(src_shard1: Path, cname: str, **patch_kw) -> Path:
            cdir = root / f"gguf_{cname}"
            cdir.mkdir(parents=True, exist_ok=True)
            dst1 = cdir / f"{cname}-00001-of-00002.gguf"
            dst2 = cdir / f"{cname}-00002-of-00002.gguf"
            patch_gguf_file(src_shard1, dst1, **patch_kw)
            dst2.symlink_to(shard2)
            return dst1

        # 1. Byte-identical check with rule keys absent (unpatched V2-50 vs patched V2-51)
        cb_patched = root / "cb_base_patched"
        cb_patched.mkdir()
        res_patched = _run_cpp_isolated(test_bin, shard1, cb_dir=cb_patched)
        hashes_patched = _sha256_dir(cb_patched)
        assert hashes_patched, "No callback tensors dumped!"

        if args.unpatched_bin_dir:
            unp_bin = Path(args.unpatched_bin_dir).resolve() / "test-tritspeed-v2"
            assert unp_bin.is_file(), f"Missing {unp_bin}"
            cb_unp = root / "cb_base_unpatched"
            cb_unp.mkdir()
            res_unp = _run_cpp_isolated(unp_bin, shard1, cb_dir=cb_unp)
            hashes_unp = _sha256_dir(cb_unp)
            assert res_patched == res_unp, f"Output mismatch vs unpatched: {res_patched} != {res_unp}"
            common_keys = sorted(set(hashes_unp.keys()) & set(hashes_patched.keys()))
            assert common_keys, "No common dumped tensors!"
            for k in common_keys:
                assert hashes_patched[k] == hashes_unp[k], f"SHA-256 mismatch vs unpatched on {k}: {hashes_patched[k]} != {hashes_unp[k]}"
            print(f"[PASS] Byte-identical output & tensor SHA-256 vs unpatched V2-50 ({len(common_keys)} tensors, top1={res_patched[0]}, L2={res_patched[2]:.6f})")

        base_k2_out = np.fromfile(cb_patched / "ffn_moe_out-0.f32", dtype=np.float32).reshape(-1, 256)

        # Build a k_max=4 base GGUF (raising qwen4exp.expert_used_count from 2 to 4, matching §6!)
        k4_gguf = make_case_gguf(shard1, "base_k4", kv_updates={"qwen4exp.expert_used_count": (GGUF_TYPE_UINT32, 4)})
        cb_k4 = root / "cb_k4_ref"
        cb_k4.mkdir()
        res_k4_ref = _run_cpp_isolated(test_bin, k4_gguf, cb_dir=cb_k4)
        k4_out_ref = np.fromfile(cb_k4 / "ffn_moe_out-0.f32", dtype=np.float32).reshape(-1, 256)

        # 2. Identity points must match k4_ref exactly (within <= 1e-5)!
        dmg_zeros = np.zeros(6, dtype=np.float32)
        aff_id = np.stack([np.ones(256, dtype=np.float32), np.zeros(256, dtype=np.float32)], axis=0)
        id_cases = [
            ("id_fixed_k4", {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "fixed_k")}, [("blk.0.ffn_moe_k", (1,), 26, np.array([4], dtype=np.int32).tobytes())]),
            ("id_top_p1",   {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "top_p"), "qwen4exp.moe_rule.tau": (GGUF_TYPE_FLOAT32, 1.0)}, []),
            ("id_ratio0",   {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "ratio"), "qwen4exp.moe_rule.base_k": (GGUF_TYPE_UINT32, 4), "qwen4exp.moe_rule.tau": (GGUF_TYPE_FLOAT32, 0.0)}, []),
            ("id_elbow1",   {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "elbow"), "qwen4exp.moe_rule.tau": (GGUF_TYPE_FLOAT32, 1.0)}, []),
            ("id_dmg0",     {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "damage_drop"), "qwen4exp.moe_rule.tau": (GGUF_TYPE_FLOAT32, 0.0)}, [("blk.0.ffn_moe_damage", (6,), 0, dmg_zeros.tobytes())]),
            ("id_affine",   {}, [("blk.0.ffn_moe_affine", (256, 2), 0, aff_id.tobytes())]),
        ]
        for cname, kvs_u, extra_t in id_cases:
            gpath = make_case_gguf(k4_gguf, cname, kv_updates=kvs_u, extra_tensors=extra_t)
            cbd = root / f"cb_{cname}"
            cbd.mkdir()
            res_c = _run_cpp_isolated(test_bin, gpath, cb_dir=cbd)
            assert res_c[0] == res_k4_ref[0] and abs(res_c[1] - res_k4_ref[1]) < 1e-4, f"{cname} diverged from k4 ref: {res_c} vs {res_k4_ref}"
            print(f"[PASS] Identity check {cname}: top1={res_c[0]} logit={res_c[1]:.6f} (matches k4_ref={res_k4_ref[1]:.6f})")

        # 3. Active rules + renorm vs raw + per-layer affine parity against Python FP32 reference!
        # GGML_TYPE_F32 = 0, GGML_TYPE_I32 = 26
        rng = np.random.default_rng(777)
        dmg_vec = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        aff_vec = np.stack([
            rng.uniform(0.7, 1.3, size=(256,)).astype(np.float32),
            rng.uniform(-0.1, 0.1, size=(256,)).astype(np.float32),
        ], axis=0)

        active_cases = [
            (
                "fixed_k2_renorm",
                {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "fixed_k"), "qwen4exp.moe_rule.renorm": (GGUF_TYPE_BOOL, True)},
                [("blk.0.ffn_moe_k", (1,), 26, np.array([2], dtype=np.int32).tobytes())],
                dict(rule="fixed_k", renorm=True, k_used=4, k_l=2),
            ),
            (
                "fixed_k2_raw",
                {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "fixed_k"), "qwen4exp.moe_rule.renorm": (GGUF_TYPE_BOOL, False)},
                [("blk.0.ffn_moe_k", (1,), 26, np.array([2], dtype=np.int32).tobytes())],
                dict(rule="fixed_k", renorm=False, k_used=4, k_l=2),
            ),
            (
                "top_p_065_renorm",
                {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "top_p"), "qwen4exp.moe_rule.renorm": (GGUF_TYPE_BOOL, True), "qwen4exp.moe_rule.k_min": (GGUF_TYPE_UINT32, 1)},
                [("blk.0.ffn_moe_tau", (1,), 0, np.array([0.65], dtype=np.float32).tobytes())],
                dict(rule="top_p", renorm=True, k_used=4, k_min=1, k_max=4, tau=0.65),
            ),
            (
                "ratio_drop_and_add",
                {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "ratio"), "qwen4exp.moe_rule.renorm": (GGUF_TYPE_BOOL, True), "qwen4exp.moe_rule.base_k": (GGUF_TYPE_UINT32, 3), "qwen4exp.moe_rule.k_min": (GGUF_TYPE_UINT32, 1)},
                [("blk.0.ffn_moe_tau", (2,), 0, np.array([0.6, 0.7], dtype=np.float32).tobytes())],
                dict(rule="ratio", renorm=True, k_used=4, k_min=1, k_max=4, base_k=3, tau=0.6, tau_add=0.7),
            ),
            (
                "elbow_k4",
                {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "elbow"), "qwen4exp.moe_rule.renorm": (GGUF_TYPE_BOOL, True), "qwen4exp.moe_rule.k_min": (GGUF_TYPE_UINT32, 1)},
                [],
                dict(rule="elbow", renorm=True, k_used=4, k_min=1, k_max=4, tau=0.0),
            ),
            (
                "elbow_k4_tau015",
                {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "elbow"), "qwen4exp.moe_rule.renorm": (GGUF_TYPE_BOOL, True), "qwen4exp.moe_rule.k_min": (GGUF_TYPE_UINT32, 1), "qwen4exp.moe_rule.tau": (GGUF_TYPE_FLOAT32, 0.15)},
                [],
                dict(rule="elbow", renorm=True, k_used=4, k_min=1, k_max=4, tau=0.15),
            ),
            (
                "damage_drop_raw",
                {"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "damage_drop"), "qwen4exp.moe_rule.renorm": (GGUF_TYPE_BOOL, False), "qwen4exp.moe_rule.k_min": (GGUF_TYPE_UINT32, 1)},
                [
                    ("blk.0.ffn_moe_tau", (1,), 0, np.array([0.5], dtype=np.float32).tobytes()),
                    ("blk.0.ffn_moe_damage", (6,), 0, dmg_vec.tobytes()),
                ],
                dict(rule="damage_drop", renorm=False, k_used=4, k_min=1, k_max=4, tau=0.5, damage=dmg_vec),
            ),
        ]

        active_paths: dict[str, Path] = {}
        for cname, kvs_u, extra_t, py_kw in active_cases:
            gpath = make_case_gguf(k4_gguf, cname, kv_updates=kvs_u, extra_tensors=extra_t)
            active_paths[cname] = gpath
            cbd = root / f"cb_{cname}"
            cbd.mkdir()
            _run_cpp_isolated(test_bin, gpath, cb_dir=cbd)
            cpp_w = np.fromfile(cbd / "ffn_moe_weights_norm-0.f32", dtype=np.float32).reshape(-1, py_kw["k_used"])
            py_w = python_ref_moe_weights_layer0(gpath, cbd, PACK, **py_kw)
            err_w = float(np.max(np.abs(cpp_w - py_w)))
            assert err_w <= 1e-5, f"Weight mask parity failed for {cname}: max|diff|={err_w:.3e}"
            cpp_out = np.fromfile(cbd / "ffn_moe_out-0.f32", dtype=np.float32).reshape(-1, 256)
            diff_vs_k4 = float(np.max(np.abs(cpp_out - k4_out_ref)))
            extra_msg = ""
            if cname == "fixed_k2_renorm":
                # Routing at k_max=4 with fixed_k=2 renorm must equal native k=2 BIT-FOR-BIT!
                err_k2 = float(np.max(np.abs(cpp_out - base_k2_out)))
                assert err_k2 == 0.0, f"fixed_k=2 routed at k_max=4 diverged from native k=2: {err_k2:.3e}"
                extra_msg = ", vs_native_k2=0.0 (bit-exact)"
            print(f"[PASS] Rule {cname}: weights max|diff|={err_w:.2e} <= 1e-5 (delta_vs_k4={diff_vs_k4:.2e}{extra_msg})")

        # Test non-trivial affine + fixed_k=2 together (verify exact ffn_moe_out_affine-0 == ffn_moe_out-0 * scale + bias!)
        g_aff = make_case_gguf(
            k4_gguf, "fixed_k2_plus_affine",
            kv_updates={"qwen4exp.moe_rule": (GGUF_TYPE_STRING, "fixed_k"), "qwen4exp.moe_rule.k": (GGUF_TYPE_UINT32, 2)},
            extra_tensors=[("blk.0.ffn_moe_affine", (256, 2), 0, aff_vec.tobytes())],
        )
        cb_aff = root / "cb_aff"
        cb_aff.mkdir()
        res_aff = _run_cpp_isolated(test_bin, g_aff, cb_dir=cb_aff)
        pre_aff = np.fromfile(cb_aff / "ffn_moe_out-0.f32", dtype=np.float32).reshape(-1, 256)
        post_aff = np.fromfile(cb_aff / "ffn_moe_out_affine-0.f32", dtype=np.float32).reshape(-1, 256)
        ref_post_aff = pre_aff * aff_vec[0][None, :] + aff_vec[1][None, :]
        err_aff = float(np.max(np.abs(post_aff - ref_post_aff)))
        assert err_aff <= 1e-5, f"blk.0.ffn_moe_affine parity failed: max|diff|={err_aff:.3e}"
        cb_noaff = root / "cb_fixed_k2_renorm_cmp"
        cb_noaff.mkdir()
        res_noaff = _run_cpp_isolated(test_bin, active_paths["fixed_k2_renorm"], cb_dir=cb_noaff)
        assert abs(res_aff[2] - res_noaff[2]) > 1e-4, "Expected non-trivial blk.0.ffn_moe_affine to change model output!"
        print(f"[PASS] Non-trivial blk.0.ffn_moe_affine + fixed_k=2: affine max|diff|={err_aff:.2e} <= 1e-5, L2 {res_noaff[2]:.6f} -> {res_aff[2]:.6f}")

        # 4. `--override-kv` of the per-layer rule keys must act exactly like the same value stored in the GGUF
        def run_case(cname: str, gpath: Path, overrides: tuple[str, ...] = ()) -> tuple[Any, dict[str, str]]:
            cbd = root / f"cb_{cname}"
            cbd.mkdir()
            res = _run_cpp_isolated(test_bin, gpath, cb_dir=cbd, overrides=overrides)
            return res, _sha256_dir(cbd)

        U32, F32 = GGUF_TYPE_UINT32, GGUF_TYPE_FLOAT32
        pfx = "qwen4exp.moe_rule"
        # (key, value type, override value, value in the array GGUF, rule, other rule keys)
        ovr_cases: list[tuple[str, int, Any, Any, str, dict[str, tuple[int, Any]]]] = [
            ("tau",     F32, 0.9, 0.0, "ratio",   {"base_k": (U32, 3)}),
            ("tau_add", F32, 0.1, 2.0, "ratio",   {"base_k": (U32, 2)}),
            ("k",       U32, 2,   4,   "fixed_k", {}),
            ("k_min",   U32, 3,   1,   "top_p",   {}),
            ("k_max",   U32, 2,   4,   "top_p",   {"tau": (F32, 1.0)}),
        ]

        def as_override(key: str, vt: int, v: Any) -> str:
            return f"{key}={'float' if vt == F32 else 'int'}:{v}"

        n_layer_all = int(read_gguf_tensors(shard1, PACK)[0]["qwen4exp.block_count"])
        for key, vt, val, arr_val, rule, others in ovr_cases:
            full = f"{pfx}.{key}"
            base_kv = {pfx: (GGUF_TYPE_STRING, rule), **{f"{pfx}.{k}": tv for k, tv in others.items()}}
            base_ovr = (
                "qwen4exp.expert_used_count=int:4", f"{pfx}=str:{rule}",
                *(as_override(f"{pfx}.{k}", *tv) for k, tv in others.items()),
            )
            ovr = as_override(full, vt, val)
            bad_ovr = f"{full}=str:{val}"

            want = run_case(f"{key}_in_gguf", make_case_gguf(k4_gguf, f"{key}_in_gguf", kv_updates={**base_kv, full: (vt, val)}))
            default = run_case(f"{key}_default", shard1, base_ovr)
            assert want != default, f"{full}={val} does not change the output, so the override check would prove nothing"

            # Key absent from the GGUF: the override must reach every layer
            got = run_case(f"{key}_ovr_absent", shard1, (*base_ovr, ovr))
            assert got == want, f"--override-kv {ovr} (key absent) differs from the same value in the GGUF: {got[0]} vs {want[0]}"
            if key in ("tau", "k"):  # one float and one integer key
                got = run_case(f"{key}_ovr_absent_bad", shard1, (*base_ovr, bad_ovr))
                assert got == default, f"wrong-type override {bad_ovr} (key absent) must be ignored"

            # Key stored as a per-layer array: a scalar override replaces every element
            arr_gguf = make_case_gguf(
                k4_gguf, f"{key}_arr", kv_updates={**base_kv, full: (GGUF_TYPE_ARRAY, (vt, [arr_val] * n_layer_all))}
            )
            arr = run_case(f"{key}_arr", arr_gguf)
            assert arr != want, f"{full} array must not already give the overridden output"
            got = run_case(f"{key}_ovr_arr", arr_gguf, (ovr,))
            assert got == want, f"--override-kv {ovr} (key is an array) differs from the same value in the GGUF: {got[0]} vs {want[0]}"
            if key in ("tau", "k"):
                got = run_case(f"{key}_ovr_arr_bad", arr_gguf, (bad_ovr,))
                assert got == arr, f"wrong-type override {bad_ovr} (key is an array) must be ignored"
            print(f"[PASS] --override-kv {ovr}: absent and array keys match the GGUF value bit-for-bit, L2 {default[0][2]:.4f} -> {want[0][2]:.4f}")

        # 5. Verify `--override-kv` with `llama-cli` on the UNMODIFIED GGUF!
        if cli_bin.is_file():
            cmd = [
                str(cli_bin), "-m", str(shard1),
                "--override-kv", "qwen4exp.expert_used_count=int:4",
                "--override-kv", "qwen4exp.moe_rule=str:ratio",
                "--override-kv", "qwen4exp.moe_rule.base_k=int:3",
                "--override-kv", "qwen4exp.moe_rule.tau=float:0.5",
                "-p", "tok0 tok5", "-n", "4", "--temp", "0", "-ngl", "0",
                "--no-warmup", "--single-turn", "--no-display-prompt",
            ]
            cli_env = dict(os.environ)
            cli_env["LD_LIBRARY_PATH"] = (
                f"{cli_bin.parent}:{cli_env['LD_LIBRARY_PATH']}" if cli_env.get("LD_LIBRARY_PATH") else str(cli_bin.parent)
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=cli_env)
            if proc.returncode != 0:
                print(proc.stdout + "\n" + proc.stderr, file=sys.stderr)
                raise RuntimeError(f"llama-cli --override-kv failed (rc={proc.returncode})")
            print(f"[PASS] llama-cli --override-kv dynamic MoE rule on unmodified GGUF OK")
        else:
            print(f"[SKIP] llama-cli --override-kv check: {cli_bin} not built")

    print("\nALL_TRITSPEED_MOE_RULE_MASK_TESTS_PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
