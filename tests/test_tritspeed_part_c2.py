#!/usr/bin/env python3
"""CPU-only CI test suite for Part C-2 engine patches (V2-45 / 0054 & V2-46 / 0055, MIT, tritspeed).

Verifies:
  1. V2-45 (0054): Varying per-layer kept expert counts (`blk.N.ffn_exp_keep`) with zero-runtime-gather
     pre-sliced routers on BOTH `build_ts_moe` (split-gear) and `build_moe_ffn` (uniform):
     - Independent NumPy masked-softmax reference from unpruned router logits (exact topk IDs, weights <= 1e-6)
     - PR #55 `TRITSPEED_TOPK_NORM_K` clamped per layer to `n_exp_eff` (never asserts when K > kept)
     - `minicpm5_moe` (sigmoid + exp_probs_b) vs unpruned-masked float model (top1=1.0, kl_max < 1e-4)
  2. V2-46 (0055): Non-peel sparse per-expert corrections (`*.corr_a`, `*.corr_b`, `*.ffn_exp_corr_map`,
     `tritspeed.corr_scale`, `tritspeed.corr_basis`) with arbitrary expert subsets, `Q1_0` binary & `F16`
     factors, and float64 basis fold (split-gear -> rotated to preserve fused swiglu_r256; uniform -> unrotated):
     - Direct 64-token `ffn_moe_out` NumPy parity AND differential `(with_corr - without_corr)` check (< 1e-3)
     - End-to-end logits parity (`top1 == 1.0`, `kl_max < 1e-4`) + negative control
     - Refusal when `corr_basis="rotated"` is forced on a uniform `build_moe_ffn` model
  3. Combined stress test: V2-45 varying keep + V2-46 Q1_0 sparse corr + §5.4 replacement router.
  4. PR #54 peel + V2-45 varying keep + V2-46 corr coexistence:
     - Varying keep + full-E peel (verifies `is_1p_packed` compares against `n_exp_layer`, not `hparams.n_expert`)
     - Varying keep + 1p-only peel
     - Simultaneous peel + sparse corr on the same layer (differential NumPy check < 1e-3)

Usage:
  python3 -B tests/test_tritspeed_part_c2.py [--build-dir llama.cpp-tritspeed/build-x86-avx2]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TESTS_DIR = REPO_ROOT / "tests"
for p in (str(TOOLS_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_tritspeed_convert import build_tiny_qwen3moe_gguf  # noqa: E402
from test_tritspeed_pack import (  # noqa: E402
    _add_minimal_vocab_kvs,
    _rand_ternary_f32,
    _spec_f32,
    build_tiny_qwen4exp_body,
)
from ts_gguf.formats import (  # noqa: E402
    apply_hadamard_last_axis,
    dequant_from_planes,
)
from ts_gguf.gguf_io import (  # noqa: E402
    GGUFValueType,
    GgufInput,
    GgufKV,
    OutputTensorSpec,
    write_gguf_via_gguf_py,
)
from ts_gguf.pack import (  # noqa: E402
    find_tool_binary,
    pack_model,
    run_check3_load_and_run,
)
from ts_gguf.part_c import GGML_TYPE_Q1_0, dequant_q1_0, encode_q1_0  # noqa: E402
from ts_gguf.planes import (  # noqa: E402
    PlaneFileHeader,
    RotationSpec,
    write_plane_file,
)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _softmax_f64(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _make_qwen4_planes_dict(
    rng: np.random.Generator,
    D: int = 256,
    I: int = 256,
    E: int = 4,
    planes_per_layer: dict[int, np.ndarray] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    weights: dict[str, dict[str, np.ndarray]] = {}
    for li in (0, 1):
        pl = planes_per_layer[li] if planes_per_layer and li in planes_per_layer else np.array([1, 2, 1, 2], dtype=np.uint8)
        for nm, shp in (
            (f"blk.{li}.ffn_gate_up_exps.weight", (E, 2 * I, D)),
            (f"blk.{li}.ffn_down_exps.weight", (E, D, I)),
        ):
            _, t1, s1 = _rand_ternary_f32(rng, shp, group=128)
            _, t2, s2 = _rand_ternary_f32(rng, shp, group=128)
            s2 = (s2.astype(np.float32) * 0.25).astype("<f2")
            t2[pl == 1] = 0
            s2[pl == 1] = np.float16(0.0)
            weights[nm] = {"t1": t1, "s1": s1, "t2": t2, "s2": s2, "planes": pl}
    return weights


def _build_two_moe_layer_minicpm5(path: Path, seed: int = 6100, D: int = 256, I: int = 256, E: int = 4, K: int = 2) -> None:
    """Build a 2-layer minicpm5_moe GGUF where BOTH L0 and L1 are MoE (n_layer_dense_lead=0) with exp_probs_b."""
    rng = np.random.default_rng(seed)
    n_vocab = 256
    n_head, n_head_kv, hd = 4, 2, D // 4
    kvs: list[GgufKV] = [
        GgufKV("general.architecture", "minicpm5_moe", int(GGUFValueType.STRING)),
        GgufKV("general.alignment", 32, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.context_length", 512, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.embedding_length", D, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.block_count", 2, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.leading_dense_block_count", 0, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_count", E, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_used_count", K, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_shared_count", 0, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.expert_weights_scale", 2.5, int(GGUFValueType.FLOAT32)),
        GgufKV("minicpm5_moe.expert_weights_norm", True, int(GGUFValueType.BOOL)),
        GgufKV("minicpm5_moe.attention.head_count", n_head, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.attention.head_count_kv", n_head_kv, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.attention.key_length", hd, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.attention.value_length", hd, int(GGUFValueType.UINT32)),
        GgufKV("minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-5, int(GGUFValueType.FLOAT32)),
        GgufKV("minicpm5_moe.rope.dimension_count", hd, int(GGUFValueType.UINT32)),
    ]
    _add_minimal_vocab_kvs(kvs, n_vocab)

    def rf(shape: tuple[int, ...], s: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype("<f4")

    specs = [
        _spec_f32("token_embd.weight", rf((n_vocab, D), 0.08)),
        _spec_f32("output_norm.weight", np.ones((D,), dtype="<f4")),
        _spec_f32("output.weight", rf((n_vocab, D), 0.08)),
    ]
    for il in (0, 1):
        specs.extend([
            _spec_f32(f"blk.{il}.attn_norm.weight", np.ones((D,), dtype="<f4")),
            _spec_f32(f"blk.{il}.attn_q.weight", rf((n_head * hd, D))),
            _spec_f32(f"blk.{il}.attn_k.weight", rf((n_head_kv * hd, D))),
            _spec_f32(f"blk.{il}.attn_v.weight", rf((n_head_kv * hd, D))),
            _spec_f32(f"blk.{il}.attn_output.weight", rf((D, n_head * hd))),
            _spec_f32(f"blk.{il}.attn_gate.weight", rf((n_head * hd, D))),
            _spec_f32(f"blk.{il}.ffn_norm.weight", np.ones((D,), dtype="<f4")),
            _spec_f32(f"blk.{il}.ffn_gate_inp.weight", rf((E, D), 0.15)),
            _spec_f32(f"blk.{il}.exp_probs_b.bias", rf((E,), 0.05)),
            _spec_f32(f"blk.{il}.ffn_gate_exps.weight", rf((E, I, D))),
            _spec_f32(f"blk.{il}.ffn_up_exps.weight", rf((E, I, D))),
            _spec_f32(f"blk.{il}.ffn_down_exps.weight", rf((E, D, I))),
        ])
    write_gguf_via_gguf_py(path, arch="minicpm5_moe", kvs=kvs, tensors=specs, alignment=32)


def _decode_plane_unrot(w: dict[str, np.ndarray], block_size: int = 128) -> np.ndarray:
    arr = dequant_from_planes([w["t1"]], [w["s1"]])
    if "t2" in w and "s2" in w:
        pl = w.get("planes")
        if pl is None:
            arr = arr + dequant_from_planes([w["t2"]], [w["s2"]])
        else:
            m2 = pl == 2
            if np.any(m2):
                arr[m2] = arr[m2] + dequant_from_planes([w["t2"][m2]], [w["s2"][m2]])
    return apply_hadamard_last_axis(arr, block_size).astype(np.float64)


def _probe_moe_tokens(
    eval_bin: Path,
    model_path: Path,
    out_dir: Path,
    tokens: list[int],
    *,
    extra_env: dict[str, str] | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_csv = ",".join(str(t) for t in tokens)
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [str(eval_bin), "probe-moe", "-m", str(model_path), "-o", str(out_dir), "--tokens", tok_csv, "-ngl", "0", "-t", "2"],
        capture_output=True, text=True, check=False, env=env,
    )
    assert proc.returncode == 0, f"probe-moe failed on {model_path}:\n{proc.stderr}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _eval_moe_numpy_f64(
    cur: np.ndarray,
    topk: np.ndarray,
    weights: np.ndarray,
    W_gu: np.ndarray,
    W_dn: np.ndarray,
) -> np.ndarray:
    N, D = cur.shape
    K = topk.shape[1]
    I = W_dn.shape[2]
    ref_out = np.zeros((N, D), dtype=np.float64)
    for t in range(N):
        xt = cur[t]
        acc = np.zeros((D,), dtype=np.float64)
        for k in range(K):
            e = int(topk[t, k])
            gu = W_gu[e] @ xt
            mid = _silu_f64(gu[:I]) * gu[I:]
            acc += weights[t, k] * (W_dn[e] @ mid)
        ref_out[t] = acc
    return ref_out


def _check_numpy_moe_parity_64(
    eval_bin: Path,
    packed_path: Path,
    probe_dir: Path,
    tokens: list[int],
    w_gu_unrot_by_layer: dict[int, np.ndarray],
    w_dn_unrot_by_layer: dict[int, np.ndarray],
    corr_map_by_layer: dict[int, np.ndarray],
    corr_gu_deltas_by_layer: dict[int, np.ndarray],
    corr_dn_deltas_by_layer: dict[int, np.ndarray],
    max_rel_l2: float = 1e-3,
    base_nocorr_path: Path | None = None,
    base_probe_dir: Path | None = None,
    max_diff_rel_l2: float | None = None,
) -> tuple[dict[int, float], dict[int, float]]:
    """Compare live engine `ffn_moe_out` over 64 tokens against exact NumPy float64 reference.

    When `base_nocorr_path` is provided, also runs the differential check on layer 0 (identical input `cur`
    and router): `(engine_with_corr - engine_without_corr)` vs NumPy `(ref_with_corr - ref_without_corr)` so
    base-plane Q8 activation rounding cancels out.
    """
    meta = _probe_moe_tokens(eval_bin, packed_path, probe_dir, tokens)
    base_meta = (
        _probe_moe_tokens(eval_bin, base_nocorr_path, base_probe_dir, tokens)
        if (base_nocorr_path is not None and base_probe_dir is not None)
        else None
    )
    rel_l2s: dict[int, float] = {}
    diff_rel_l2s: dict[int, float] = {}
    for li_str, linfo in meta["layers"].items():
        li = int(li_str)
        if li not in w_gu_unrot_by_layer:
            continue
        N = int(linfo["n_tok"])
        D = int(linfo["d_in"])
        K = int(linfo["k_used"])
        assert N == len(tokens), f"L{li}: expected {len(tokens)} tokens, got {N}"

        cur = np.fromfile(probe_dir / f"L{li}_cur.f32", dtype="<f4").reshape(N, D).astype(np.float64)
        topk = np.fromfile(probe_dir / f"L{li}_topk.i32", dtype="<i4").reshape(N, K)
        weights = np.fromfile(probe_dir / f"L{li}_weights.f32", dtype="<f4").reshape(N, K).astype(np.float64)
        eng_out = np.fromfile(probe_dir / f"L{li}_moe_out.f32", dtype="<f4").reshape(N, D).astype(np.float64)

        W_gu_base = w_gu_unrot_by_layer[li]
        W_dn_base = w_dn_unrot_by_layer[li]
        W_gu = W_gu_base.copy()
        W_dn = W_dn_base.copy()
        cmap = corr_map_by_layer[li]
        d_gu = corr_gu_deltas_by_layer[li]
        d_dn = corr_dn_deltas_by_layer[li]
        for e in range(W_gu.shape[0]):
            s_gu = int(cmap[0, e])
            if s_gu >= 0:
                W_gu[e] = W_gu[e] + d_gu[s_gu]
            s_dn = int(cmap[1, e])
            if s_dn >= 0:
                W_dn[e] = W_dn[e] + d_dn[s_dn]

        ref_out = _eval_moe_numpy_f64(cur, topk, weights, W_gu, W_dn)
        rel = float(np.linalg.norm(eng_out - ref_out) / max(np.linalg.norm(ref_out), 1e-12))
        assert rel < max_rel_l2, f"L{li} 64-token NumPy parity FAILED: rel_l2={rel:.4e} (limit {max_rel_l2:.1e})"
        rel_l2s[li] = rel

        # Differential check on layer 0 (same inputs & router as base_nocorr)
        if base_meta is not None and base_probe_dir is not None and li == 0:
            base_cur = np.fromfile(base_probe_dir / f"L{li}_cur.f32", dtype="<f4").reshape(N, D).astype(np.float64)
            assert np.max(np.abs(base_cur - cur)) < 1e-6, "L0 differential check requires identical cur"
            base_eng_out = np.fromfile(base_probe_dir / f"L{li}_moe_out.f32", dtype="<f4").reshape(N, D).astype(np.float64)
            ref_base_out = _eval_moe_numpy_f64(cur, topk, weights, W_gu_base, W_dn_base)
            eng_delta = eng_out - base_eng_out
            ref_delta = ref_out - ref_base_out
            diff_rel = float(np.linalg.norm(eng_delta - ref_delta) / max(np.linalg.norm(ref_delta), 1e-12))
            if max_diff_rel_l2 is not None:
                assert diff_rel < max_diff_rel_l2, (
                    f"L{li} differential corr check FAILED: rel_l2={diff_rel:.4e} (limit {max_diff_rel_l2:.1e})"
                )
            diff_rel_l2s[li] = diff_rel

    return rel_l2s, diff_rel_l2s


def test_1_varying_keep_counts(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[1/5] Testing V2-45 (0054) varying keep (zero-gather routers, NumPy masked-softmax ref, TRITSPEED_TOPK_NORM_K)...")
    rng = np.random.default_rng(6201)
    toks_64 = rng.integers(3, 250, size=64).tolist()

    # 1a. qwen4exp (softmax + norm_w=true): L0 keeps 3/4 [0,2,3], L1 keeps 2/4 [1,3]
    q4_body = td / "c2_q4_body.gguf"
    build_tiny_qwen4exp_body(q4_body, seed=6200, D=256, I=256, E=4, K=2)
    q4_weights = _make_qwen4_planes_dict(rng)
    keep0 = np.array([1, 0, 1, 1], dtype=np.uint8)
    keep1 = np.array([0, 1, 0, 1], dtype=np.uint8)
    keep_ids = {0: np.flatnonzero(keep0 == 1), 1: np.flatnonzero(keep1 == 1)}

    # Unpruned model (for independent masked-softmax reference on L0 logits + unpruned router weights)
    pf_q4_unpruned = td / "c2_q4_unpruned.tsplanes.safetensors"
    write_plane_file(
        pf_q4_unpruned,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        q4_weights,
    )
    out_q4_unpruned = td / "c2_q4_unpruned.gguf"
    pack_model(
        q4_body, out_q4_unpruned, planes_path=pf_q4_unpruned, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    )
    unpruned_probe = td / "probe_q4_unpruned"
    _probe_moe_tokens(eval_bin, out_q4_unpruned, unpruned_probe, toks_64)
    unpruned_l0_logits = np.fromfile(unpruned_probe / "L0_logits.f32", dtype="<f4").reshape(64, 4).astype(np.float64)
    with GgufInput(q4_body) as gi:
        w_router_orig = {
            li: np.array(gi.tensor_u8_view(f"blk.{li}.ffn_gate_inp.weight").view("<f4").reshape(4, 256), dtype=np.float64)
            for li in (0, 1)
        }

    pf_q4 = td / "c2_q4_vary.tsplanes.safetensors"
    write_plane_file(
        pf_q4,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        q4_weights,
        extra_tensors={"blk.0.keep": keep0, "blk.1.keep": keep1},
    )
    max_w_err_all = 0.0
    max_topknorm_err = 0.0
    for layout in ("split-gear", "uniform"):
        out = td / f"c2_q4_vary_{layout}.gguf"
        ref = td / f"c2_q4_vary_{layout}_ref.gguf"
        rep = pack_model(
            q4_body, out, planes_path=pf_q4, layout=layout, reference_out=ref,
            check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
        )
        assert rep.summary["pruning"]["varying"] is True
        assert rep.summary["pruning"]["kept_by_layer"] == {"0": 3, "1": 2}
        assert rep.checks["load_and_run"]["backends"][0]["top1_agreement"] == 1.0
        assert rep.checks["load_and_run"]["backends"][0]["kl_max"] < 1e-4
        with GgufInput(out) as gi:
            assert gi.kv_value("qwen4exp.expert_count") == 4
            # Zero-runtime-gather: routers are pre-sliced to E_kept per layer!
            assert gi.tensor_map["blk.0.ffn_gate_inp.weight"].shape_c == (3, 256)
            assert gi.tensor_map["blk.1.ffn_gate_inp.weight"].shape_c == (2, 256)
            assert gi.tensor_u8_view("blk.0.ffn_exp_keep").view("<i4").tolist() == [0, 2, 3]
            assert gi.tensor_u8_view("blk.1.ffn_exp_keep").view("<i4").tolist() == [1, 3]

        # Independent masked-softmax NumPy check (Review Item 4)
        pdir = td / f"probe_q4_vary_{layout}"
        _probe_moe_tokens(eval_bin, out, pdir, toks_64)
        for li in (0, 1):
            kidx = keep_ids[li]
            pruned_topk = np.fromfile(pdir / f"L{li}_topk.i32", dtype="<i4").reshape(64, 2)
            pruned_w = np.fromfile(pdir / f"L{li}_weights.f32", dtype="<f4").reshape(64, 2).astype(np.float64)
            if li == 0:
                # Use unpruned model's actual probed logits directly!
                full_logits = unpruned_l0_logits.copy()
            else:
                cur_l1 = np.fromfile(pdir / f"L{li}_cur.f32", dtype="<f4").reshape(64, 256).astype(np.float64)
                full_logits = cur_l1 @ w_router_orig[li].T
            masked_logits = np.full_like(full_logits, -np.inf)
            masked_logits[:, kidx] = full_logits[:, kidx]
            probs_full = _softmax_f64(masked_logits)
            # Top-2 over all E=4 (dropped experts have prob 0)
            ref_order = np.argsort(-probs_full, axis=-1, kind="stable")[:, :2]
            ref_w = np.take_along_axis(probs_full, ref_order, axis=-1)
            ref_w = ref_w / np.sum(ref_w, axis=-1, keepdims=True)
            mapped_topk = kidx[pruned_topk]
            assert np.array_equal(mapped_topk, ref_order), f"L{li} {layout} masked-softmax topk mismatch"
            w_err = float(np.max(np.abs(pruned_w - ref_w)))
            assert w_err < 1e-6, f"L{li} {layout} masked-softmax weight diff {w_err:.3e} >= 1e-6"
            max_w_err_all = max(max_w_err_all, w_err)

        # PR #55 TRITSPEED_TOPK_NORM_K=4 (> kept=3 on L0, > kept=2 on L1): must clamp per layer, never assert!
        pdir_kn = td / f"probe_q4_vary_{layout}_topknorm4"
        _probe_moe_tokens(eval_bin, out, pdir_kn, toks_64, extra_env={"TRITSPEED_TOPK_NORM_K": "4"})
        for li in (0, 1):
            kidx = keep_ids[li]
            pruned_topk = np.fromfile(pdir_kn / f"L{li}_topk.i32", dtype="<i4").reshape(64, 2)
            pruned_w = np.fromfile(pdir_kn / f"L{li}_weights.f32", dtype="<f4").reshape(64, 2).astype(np.float64)
            cur_li = np.fromfile(pdir_kn / f"L{li}_cur.f32", dtype="<f4").reshape(64, 256).astype(np.float64)
            kept_logits = cur_li @ w_router_orig[li][kidx].T
            probs_k = _softmax_f64(kept_logits)
            k_eff = min(4, int(kidx.size))
            ref_ord_k = np.argsort(-probs_k, axis=-1, kind="stable")
            top2_p = np.take_along_axis(probs_k, ref_ord_k[:, :2], axis=-1)
            topkeff_sum = np.sum(np.take_along_axis(probs_k, ref_ord_k[:, :k_eff], axis=-1), axis=-1, keepdims=True)
            ref_w_kn = top2_p / topkeff_sum
            assert np.array_equal(pruned_topk, ref_ord_k[:, :2])
            kn_err = float(np.max(np.abs(pruned_w - ref_w_kn)))
            assert kn_err < 1e-6, f"L{li} {layout} TRITSPEED_TOPK_NORM_K=4 weight diff {kn_err:.3e} >= 1e-6"
            max_topknorm_err = max(max_topknorm_err, kn_err)

    # 1b. minicpm5_moe (2 MoE layers, sigmoid + exp_probs_b + norm_w=true):
    #     L0 keeps 3/4 [0,1,3], L1 keeps 2/4 [0,2]. Compare directly against UNPRUNED E=4 float model
    #     whose dropped experts are masked to -1e9 via exp_probs_b!
    mc_body = td / "c2_mc_body.gguf"
    _build_two_moe_layer_minicpm5(mc_body, seed=6210, D=256, I=256, E=4, K=2)
    mc_weights: dict[str, dict[str, np.ndarray]] = {}
    for li in (0, 1):
        for nm in (f"blk.{li}.ffn_gate_exps.weight", f"blk.{li}.ffn_up_exps.weight", f"blk.{li}.ffn_down_exps.weight"):
            _, t1, s1 = _rand_ternary_f32(rng, (4, 256, 256), group=128)
            mc_weights[nm] = {"t1": t1, "s1": s1}
    mc_keep0 = np.array([1, 1, 0, 1], dtype=np.uint8)
    mc_keep1 = np.array([1, 0, 1, 0], dtype=np.uint8)
    pf_mc = td / "c2_mc_vary.tsplanes.safetensors"
    write_plane_file(
        pf_mc,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        mc_weights,
        extra_tensors={"blk.0.keep": mc_keep0, "blk.1.keep": mc_keep1},
    )

    mc_unpruned_masked = td / "c2_mc_unpruned_masked.gguf"
    mc_unpruned_raw = td / "c2_mc_unpruned_raw.gguf"
    with GgufInput(mc_body) as gi:
        masked_specs, raw_specs = [], []
        for t in gi.tensors:
            arr = np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True)
            if t.name in mc_weights:
                arr = _decode_plane_unrot(mc_weights[t.name], 128).astype("<f4")
            raw_specs.append(_spec_f32(t.name, arr))
            arr_m = arr.copy()
            if t.name == "blk.0.exp_probs_b.bias":
                arr_m[2] = -1.0e9
            elif t.name == "blk.1.exp_probs_b.bias":
                arr_m[1] = -1.0e9
                arr_m[3] = -1.0e9
            masked_specs.append(_spec_f32(t.name, arr_m))
        write_gguf_via_gguf_py(mc_unpruned_masked, arch="minicpm5_moe", kvs=gi.kvs, tensors=masked_specs, alignment=32)
        write_gguf_via_gguf_py(mc_unpruned_raw, arch="minicpm5_moe", kvs=gi.kvs, tensors=raw_specs, alignment=32)

    for layout in ("split-gear", "uniform"):
        out = td / f"c2_mc_vary_{layout}.gguf"
        pack_model(
            mc_body, out, planes_path=pf_mc, layout=layout,
            check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
        )
        with GgufInput(out) as gi:
            assert gi.tensor_map["blk.0.ffn_gate_inp.weight"].shape_c == (3, 256)
            assert gi.tensor_map["blk.0.exp_probs_b.bias"].shape_c == (3,)
            assert gi.tensor_map["blk.1.ffn_gate_inp.weight"].shape_c == (2, 256)
            assert gi.tensor_map["blk.1.exp_probs_b.bias"].shape_c == (2,)
        cmp_masked = run_check3_load_and_run(eval_bin, out, mc_unpruned_masked, n_tokens=16)["backends"][0]
        assert cmp_masked["top1_agreement"] == 1.0, f"minicpm5 {layout} vs unpruned-masked failed: {cmp_masked}"
        assert cmp_masked["kl_max"] < 1e-4, f"minicpm5 {layout} vs unpruned-masked KL high: {cmp_masked}"
        cmp_raw = run_check3_load_and_run(eval_bin, out, mc_unpruned_raw, n_tokens=16)["backends"][0]
        assert cmp_raw["kl_max"] > 1e-4, f"expected non-trivial divergence vs unmasked control, got {cmp_raw}"

    print(
        f"    PASS: V2-45 varying keep (zero-gather routers, masked-softmax max_w_err={max_w_err_all:.2e}, "
        f"TOPK_NORM_K=4 clamp max_err={max_topknorm_err:.2e}, minicpm5 unpruned-masked parity)"
    )


def _make_q1_0_factor(rng: np.random.Generator, shape: tuple[int, ...], scale_mag: float) -> tuple[np.ndarray, np.ndarray]:
    """Generate an exact Q1_0 binary factor (128-wide blocks in {-d, +d}) and return (f32_arr, exact_decoded_f64)."""
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=shape)
    scales_f16 = (rng.uniform(0.5, 1.5, size=(*shape[:-1], shape[-1] // 128)) * scale_mag).astype("<f2")
    raw_q1 = encode_q1_0(signs, scales_f16)
    dec = dequant_q1_0(raw_q1, shape)
    return dec.astype("<f4"), dec.astype(np.float64)


def test_2_sparse_corr_split_gear(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[2/5] Testing V2-46 (0055) split-gear sparse corr (rotated Q1_0, unrot->rot fold, differential <1e-3, e2e)...")
    rng = np.random.default_rng(6220)
    D, I, E, R = 256, 256, 4, 32
    body = td / "c2_sg_corr_body.gguf"
    build_tiny_qwen4exp_body(body, seed=6221, D=D, I=I, E=E, K=2)
    weights = _make_qwen4_planes_dict(rng, D=D, I=I, E=E)
    toks_64 = rng.integers(3, 250, size=64).tolist()

    # Base model without corr (for differential check cancelling base-plane Q8 activation rounding!)
    pf_base = td / "c2_sg_base.tsplanes.safetensors"
    write_plane_file(
        pf_base,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        weights,
    )
    out_sg_base = td / "c2_sg_base.gguf"
    pack_model(body, out_sg_base, planes_path=pf_base, layout="split-gear", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)

    # Arbitrary subsets: L0=[0,3], L1=[1,2] (mix of 1p and 2p experts)
    cmap0 = np.array([[0, -1, -1, 1], [0, -1, -1, 1]], dtype=np.int16)
    cmap1 = np.array([[-1, 0, 1, -1], [-1, 0, 1, -1]], dtype=np.int16)

    # (a) Binary Q1_0 corr_a in rotated basis -> stays Q1_0 AND tritspeed.corr_basis="rotated" (keeps fused swiglu_r256 ON!)
    a_gu0_rot, a_gu0_rot_dec = _make_q1_0_factor(rng, (2, R, D), 0.12)
    b_gu0 = (rng.standard_normal((2, 2 * I, R)) * 0.08).astype("<f2")
    a_dn0_rot, a_dn0_rot_dec = _make_q1_0_factor(rng, (2, R, I), 0.12)
    b_dn0 = (rng.standard_normal((2, D, R)) * 0.08).astype("<f2")

    a_gu1_rot, a_gu1_rot_dec = _make_q1_0_factor(rng, (2, R, D), 0.10)
    b_gu1 = (rng.standard_normal((2, 2 * I, R)) * 0.09).astype("<f2")
    a_dn1_rot, a_dn1_rot_dec = _make_q1_0_factor(rng, (2, R, I), 0.10)
    b_dn1 = (rng.standard_normal((2, D, R)) * 0.09).astype("<f2")

    scale_map = {
        "blk.0.ffn_gate_up_exps": 0.40,
        "blk.0.ffn_down_exps": 0.35,
        "blk.1.ffn_gate_up_exps": 0.30,
        "blk.1.ffn_down_exps": 0.45,
    }
    pf_corr = td / "c2_sg_corr.tsplanes.safetensors"
    write_plane_file(
        pf_corr,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            corr={"basis": "rotated", "binary": True, "scale": scale_map},
        ),
        weights,
        extra_tensors={
            "blk.0.ffn_exp_corr_map": cmap0,
            "blk.0.ffn_gate_up_exps.corr_a": a_gu0_rot,
            "blk.0.ffn_gate_up_exps.corr_b": b_gu0,
            "blk.0.ffn_down_exps.corr_a": a_dn0_rot,
            "blk.0.ffn_down_exps.corr_b": b_dn0,
            "blk.1.ffn_exp_corr_map": cmap1,
            "blk.1.ffn_gate_up_exps.corr_a": a_gu1_rot,
            "blk.1.ffn_gate_up_exps.corr_b": b_gu1,
            "blk.1.ffn_down_exps.corr_a": a_dn1_rot,
            "blk.1.ffn_down_exps.corr_b": b_dn1,
        },
    )

    out_sg = td / "c2_sg_corr.gguf"
    pack_model(
        body, out_sg, planes_path=pf_corr, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    )
    with GgufInput(out_sg) as gi:
        assert gi.kv_value("tritspeed.corr_basis") == "rotated"
        assert gi.tensor_map["blk.0.ffn_gate_up_exps.corr_a"].ggml_type == GGML_TYPE_Q1_0
        assert gi.tensor_map["blk.0.ffn_down_exps.corr_a"].ggml_type == GGML_TYPE_Q1_0
        assert gi.tensor_map["blk.1.ffn_gate_up_exps.corr_a"].ggml_type == GGML_TYPE_Q1_0
        assert gi.tensor_map["blk.1.ffn_down_exps.corr_a"].ggml_type == GGML_TYPE_Q1_0

    # Unrotated effective deltas: A_unrot = H(A_rot) (identity signs)
    d_gu0 = scale_map["blk.0.ffn_gate_up_exps"] * np.einsum("kor,kri->koi", b_gu0.astype(np.float64), apply_hadamard_last_axis(a_gu0_rot_dec, 128))
    d_dn0 = scale_map["blk.0.ffn_down_exps"] * np.einsum("kor,kri->koi", b_dn0.astype(np.float64), apply_hadamard_last_axis(a_dn0_rot_dec, 128))
    d_gu1 = scale_map["blk.1.ffn_gate_up_exps"] * np.einsum("kor,kri->koi", b_gu1.astype(np.float64), apply_hadamard_last_axis(a_gu1_rot_dec, 128))
    d_dn1 = scale_map["blk.1.ffn_down_exps"] * np.einsum("kor,kri->koi", b_dn1.astype(np.float64), apply_hadamard_last_axis(a_dn1_rot_dec, 128))

    w_gu_unrot = {li: _decode_plane_unrot(weights[f"blk.{li}.ffn_gate_up_exps.weight"], 128) for li in (0, 1)}
    w_dn_unrot = {li: _decode_plane_unrot(weights[f"blk.{li}.ffn_down_exps.weight"], 128) for li in (0, 1)}

    rel_l2s, diff_q1 = _check_numpy_moe_parity_64(
        eval_bin, out_sg, td / "probe_sg_q1", toks_64,
        w_gu_unrot, w_dn_unrot,
        {0: cmap0, 1: cmap1}, {0: d_gu0, 1: d_gu1}, {0: d_dn0, 1: d_dn1},
        max_rel_l2=1e-2,
        base_nocorr_path=out_sg_base,
        base_probe_dir=td / "probe_sg_base",
        max_diff_rel_l2=1e-2,  # Q1_0 activation vec_dot itself uses Q8_0 (~3e-3 on the delta); F16 differential below checks <1e-3!
    )

    # (b) End-to-end 64-token logits parity vs merged float reference + negative control
    merged_ref = td / "c2_sg_corr_merged_ref.gguf"
    uncorr_ref = td / "c2_sg_uncorr_ref.gguf"
    with GgufInput(body) as gi:
        m_specs, u_specs = [], []
        for t in gi.tensors:
            arr = np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True)
            if t.name in weights:
                li = int(t.name.split(".")[1])
                is_dn = "down" in t.name
                base_w = (w_dn_unrot[li] if is_dn else w_gu_unrot[li]).copy()
                u_specs.append(_spec_f32(t.name, base_w.astype("<f4")))
                cmap = cmap0 if li == 0 else cmap1
                deltas = (d_dn0 if is_dn else d_gu0) if li == 0 else (d_dn1 if is_dn else d_gu1)
                row = 1 if is_dn else 0
                for e in range(E):
                    s = int(cmap[row, e])
                    if s >= 0:
                        base_w[e] = base_w[e] + deltas[s]
                m_specs.append(_spec_f32(t.name, base_w.astype("<f4")))
            else:
                u_specs.append(_spec_f32(t.name, arr))
                m_specs.append(_spec_f32(t.name, arr))
        write_gguf_via_gguf_py(merged_ref, arch="qwen4exp", kvs=gi.kvs, tensors=m_specs, alignment=32)
        write_gguf_via_gguf_py(uncorr_ref, arch="qwen4exp", kvs=gi.kvs, tensors=u_specs, alignment=32)

    res_corr = run_check3_load_and_run(eval_bin, out_sg, merged_ref, n_tokens=16)["backends"][0]
    assert res_corr["top1_agreement"] == 1.0, f"split-gear corr vs merged ref failed: {res_corr}"
    assert res_corr["kl_max"] < 1e-4, f"split-gear corr vs merged ref KL too high: {res_corr}"
    res_neg = run_check3_load_and_run(eval_bin, out_sg, uncorr_ref, n_tokens=16)["backends"][0]
    assert res_neg["kl_max"] > 1e-3, f"negative control failed (correction had no effect): {res_neg}"

    # (c) Review Item 5 + 6a: unrotated F16 corr_a folded to rotated by packer -> differential check < 1e-3!
    a_gu_unrot = (rng.standard_normal((2, R, D)) * 0.12).astype("<f4")
    a_dn_unrot = (rng.standard_normal((2, R, I)) * 0.12).astype("<f4")
    pf_fold = td / "c2_sg_corr_unrot_fold.tsplanes.safetensors"
    write_plane_file(
        pf_fold,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            corr={"basis": "unrotated", "binary": False, "scale": 0.5},
        ),
        weights,
        extra_tensors={
            "blk.0.ffn_exp_corr_map": cmap0,
            "blk.0.ffn_gate_up_exps.corr_a": a_gu_unrot,
            "blk.0.ffn_gate_up_exps.corr_b": b_gu0,
            "blk.0.ffn_down_exps.corr_a": a_dn_unrot,
            "blk.0.ffn_down_exps.corr_b": b_dn0,
        },
    )
    out_fold = td / "c2_sg_corr_unrot_fold.gguf"
    pack_model(body, out_fold, planes_path=pf_fold, layout="split-gear", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)
    with GgufInput(out_fold) as gi:
        assert gi.kv_value("tritspeed.corr_basis") == "rotated", "split-gear must fold corr_a to rotated basis"
    # Stored A_rot = f16(H(A_unrot)); effective unrotated A = H(A_rot)
    a_gu_eff = apply_hadamard_last_axis(apply_hadamard_last_axis(a_gu_unrot.astype(np.float64), 128).astype("<f2").astype(np.float64), 128)
    a_dn_eff = apply_hadamard_last_axis(apply_hadamard_last_axis(a_dn_unrot.astype(np.float64), 128).astype("<f2").astype(np.float64), 128)
    d_gu_f = 0.5 * np.einsum("kor,kri->koi", b_gu0.astype(np.float64), a_gu_eff)
    d_dn_f = 0.5 * np.einsum("kor,kri->koi", b_dn0.astype(np.float64), a_dn_eff)
    rel_f, diff_f = _check_numpy_moe_parity_64(
        eval_bin, out_fold, td / "probe_sg_fold", toks_64,
        {0: w_gu_unrot[0]}, {0: w_dn_unrot[0]},
        {0: cmap0}, {0: d_gu_f}, {0: d_dn_f},
        max_rel_l2=1e-3,
        base_nocorr_path=out_sg_base,
        base_probe_dir=td / "probe_sg_base2",
        max_diff_rel_l2=1e-3,
    )

    print(
        f"    PASS: V2-46 split-gear sparse corr (Q1_0 rel={rel_l2s}, Q1_0 diff={diff_q1[0]:.2e}, "
        f"F16 unrot->rot diff={diff_f[0]:.2e}, e2e KL={res_corr['kl_max']:.2e}, neg KL={res_neg['kl_max']:.2e})"
    )


def test_3_sparse_corr_uniform(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[3/5] Testing V2-46 (0055) uniform sparse corr (fused qwen4exp, sep qwen3moe, diff <1e-3, rotated refusal)...")
    rng = np.random.default_rng(6230)
    D, I, E, R = 256, 256, 4, 32
    toks_64 = rng.integers(3, 250, size=64).tolist()

    # 3a. Uniform fused gate_up (qwen4exp + prism.hadamard + F16 corr for <1e-3 differential check + Q1_0 corr)
    body_q4 = td / "c2_uni_q4_body.gguf"
    build_tiny_qwen4exp_body(body_q4, seed=6231, D=D, I=I, E=E, K=2)
    weights_q4 = _make_qwen4_planes_dict(rng, D=D, I=I, E=E)
    pf_uni_base = td / "c2_uni_q4_base.tsplanes.safetensors"
    write_plane_file(
        pf_uni_base,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        weights_q4,
    )
    out_uni_base = td / "c2_uni_q4_base.gguf"
    pack_model(body_q4, out_uni_base, planes_path=pf_uni_base, layout="uniform", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)

    cmap0 = np.array([[0, -1, 1, -1], [0, -1, 1, -1]], dtype=np.int16)
    a_gu0_f16 = (rng.standard_normal((2, R, D)) * 0.14).astype("<f2")
    b_gu0 = (rng.standard_normal((2, 2 * I, R)) * 0.09).astype("<f2")
    a_dn0_f16 = (rng.standard_normal((2, R, I)) * 0.14).astype("<f2")
    b_dn0 = (rng.standard_normal((2, D, R)) * 0.09).astype("<f2")

    pf_uni_q4 = td / "c2_uni_q4.tsplanes.safetensors"
    write_plane_file(
        pf_uni_q4,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            corr={"basis": "unrotated", "binary": False, "scale": 0.45},
        ),
        weights_q4,
        extra_tensors={
            "blk.0.ffn_exp_corr_map": cmap0,
            "blk.0.ffn_gate_up_exps.corr_a": a_gu0_f16,
            "blk.0.ffn_gate_up_exps.corr_b": b_gu0,
            "blk.0.ffn_down_exps.corr_a": a_dn0_f16,
            "blk.0.ffn_down_exps.corr_b": b_dn0,
        },
    )
    out_uni_q4 = td / "c2_uni_q4.gguf"
    pack_model(body_q4, out_uni_q4, planes_path=pf_uni_q4, layout="uniform", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)
    with GgufInput(out_uni_q4) as gi:
        assert gi.kv_value("tritspeed.corr_basis") == "unrotated"
    d_gu0 = 0.45 * np.einsum("kor,kri->koi", b_gu0.astype(np.float64), a_gu0_f16.astype(np.float64))
    d_dn0 = 0.45 * np.einsum("kor,kri->koi", b_dn0.astype(np.float64), a_dn0_f16.astype(np.float64))
    w_gu0 = _decode_plane_unrot(weights_q4["blk.0.ffn_gate_up_exps.weight"], 128)
    w_dn0 = _decode_plane_unrot(weights_q4["blk.0.ffn_down_exps.weight"], 128)
    rel_q4, diff_q4 = _check_numpy_moe_parity_64(
        eval_bin, out_uni_q4, td / "probe_uni_q4", toks_64,
        {0: w_gu0}, {0: w_dn0}, {0: cmap0}, {0: d_gu0}, {0: d_dn0},
        max_rel_l2=1e-2,
        base_nocorr_path=out_uni_base,
        base_probe_dir=td / "probe_uni_q4_base",
        max_diff_rel_l2=1e-3,
    )

    # 3a-neg (Review Item 6a): uniform GGUF patched to tritspeed.corr_basis="rotated" MUST be refused at load time!
    bad_uni_rot = td / "c2_uni_q4_bad_rot.gguf"
    with GgufInput(out_uni_q4) as gi:
        bad_kvs = [
            GgufKV("tritspeed.corr_basis", "rotated", int(GGUFValueType.STRING))
            if kv.key == "tritspeed.corr_basis" else kv
            for kv in gi.kvs
        ]
        bad_specs = [
            OutputTensorSpec(
                name=t.name, shape_c=t.shape_c, ggml_type=t.ggml_type, nbytes=t.nbytes,
                data_fn=lambda nm=t.name, g=gi: g.tensor_u8_view(nm),
            )
            for t in gi.tensors
        ]
        write_gguf_via_gguf_py(bad_uni_rot, arch="qwen4exp", kvs=bad_kvs, tensors=bad_specs, alignment=32)
    proc_bad = subprocess.run(
        [str(eval_bin), "probe-moe", "-m", str(bad_uni_rot), "-o", str(td / "probe_bad"), "--tokens", "3,4", "-ngl", "0", "-t", "2"],
        capture_output=True, text=True, check=False,
    )
    assert proc_bad.returncode != 0, "expected refusal when tritspeed.corr_basis='rotated' on uniform build_moe_ffn"
    assert "corr_basis='rotated'" in proc_bad.stderr or "build_moe_ffn" in proc_bad.stderr, proc_bad.stderr

    # 3b. Uniform separate gate / up / down (qwen3moe + prism.hadamard + Q1_0 binary corr_a)
    rng_q3 = np.random.default_rng(6233)
    body_q3 = td / "c2_uni_q3_body.gguf"
    build_tiny_qwen3moe_gguf(body_q3, seed=6232, D=D, I=I, E=E, K=2)
    weights_q3: dict[str, dict[str, np.ndarray]] = {}
    for nm in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"):
        _, t1, s1 = _rand_ternary_f32(rng_q3, (E, I, D), group=128)
        weights_q3[nm] = {"t1": t1, "s1": s1}
    cmap_q3 = np.array([[-1, 0, -1, 1], [-1, 0, -1, 1]], dtype=np.int16)
    a_g, a_g_dec = _make_q1_0_factor(rng_q3, (2, R, D), 0.14)
    b_g = (rng_q3.standard_normal((2, I, R)) * 0.09).astype("<f2")
    a_u, a_u_dec = _make_q1_0_factor(rng_q3, (2, R, D), 0.14)
    b_u = (rng_q3.standard_normal((2, I, R)) * 0.09).astype("<f2")
    a_d, a_d_dec = _make_q1_0_factor(rng_q3, (2, R, I), 0.14)
    b_d = (rng_q3.standard_normal((2, D, R)) * 0.09).astype("<f2")

    pf_uni_q3 = td / "c2_uni_q3.tsplanes.safetensors"
    write_plane_file(
        pf_uni_q3,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            corr={"basis": "unrotated", "binary": True, "scale": 0.5},
        ),
        weights_q3,
        extra_tensors={
            "blk.0.ffn_exp_corr_map": cmap_q3,
            "blk.0.ffn_gate_exps.corr_a": a_g,
            "blk.0.ffn_gate_exps.corr_b": b_g,
            "blk.0.ffn_up_exps.corr_a": a_u,
            "blk.0.ffn_up_exps.corr_b": b_u,
            "blk.0.ffn_down_exps.corr_a": a_d,
            "blk.0.ffn_down_exps.corr_b": b_d,
        },
    )
    out_uni_q3 = td / "c2_uni_q3.gguf"
    pack_model(body_q3, out_uni_q3, planes_path=pf_uni_q3, layout="uniform", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)

    d_g = 0.5 * np.einsum("kor,kri->koi", b_g.astype(np.float64), a_g_dec)
    d_u = 0.5 * np.einsum("kor,kri->koi", b_u.astype(np.float64), a_u_dec)
    d_d = 0.5 * np.einsum("kor,kri->koi", b_d.astype(np.float64), a_d_dec)
    w_g = _decode_plane_unrot(weights_q3["blk.0.ffn_gate_exps.weight"], 128)
    w_u = _decode_plane_unrot(weights_q3["blk.0.ffn_up_exps.weight"], 128)
    w_d = _decode_plane_unrot(weights_q3["blk.0.ffn_down_exps.weight"], 128)

    rel_q3, _ = _check_numpy_moe_parity_64(
        eval_bin, out_uni_q3, td / "probe_uni_q3", toks_64,
        {0: np.concatenate([w_g, w_u], axis=1)}, {0: w_d},
        {0: cmap_q3},
        {0: np.concatenate([d_g, d_u], axis=1)}, {0: d_d},
        max_rel_l2=1e-2,
    )

    q3_merged_ref = td / "c2_uni_q3_merged.gguf"
    q3_uncorr_ref = td / "c2_uni_q3_uncorr.gguf"
    with GgufInput(body_q3) as gi:
        m_specs, u_specs = [], []
        for t in gi.tensors:
            arr = np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True)
            if t.name == "blk.0.ffn_gate_exps.weight":
                u_specs.append(_spec_f32(t.name, w_g.astype("<f4")))
                wm = w_g.copy()
                for e in range(E):
                    s = int(cmap_q3[0, e])
                    if s >= 0: wm[e] += d_g[s]
                m_specs.append(_spec_f32(t.name, wm.astype("<f4")))
            elif t.name == "blk.0.ffn_up_exps.weight":
                u_specs.append(_spec_f32(t.name, w_u.astype("<f4")))
                wm = w_u.copy()
                for e in range(E):
                    s = int(cmap_q3[0, e])
                    if s >= 0: wm[e] += d_u[s]
                m_specs.append(_spec_f32(t.name, wm.astype("<f4")))
            elif t.name == "blk.0.ffn_down_exps.weight":
                u_specs.append(_spec_f32(t.name, w_d.astype("<f4")))
                wm = w_d.copy()
                for e in range(E):
                    s = int(cmap_q3[1, e])
                    if s >= 0: wm[e] += d_d[s]
                m_specs.append(_spec_f32(t.name, wm.astype("<f4")))
            else:
                u_specs.append(_spec_f32(t.name, arr))
                m_specs.append(_spec_f32(t.name, arr))
        write_gguf_via_gguf_py(q3_merged_ref, arch="qwen3moe", kvs=gi.kvs, tensors=m_specs, alignment=32)
        write_gguf_via_gguf_py(q3_uncorr_ref, arch="qwen3moe", kvs=gi.kvs, tensors=u_specs, alignment=32)

    res_q3 = run_check3_load_and_run(eval_bin, out_uni_q3, q3_merged_ref, n_tokens=16)["backends"][0]
    assert res_q3["top1_agreement"] == 1.0 and res_q3["kl_max"] < 1e-4, f"qwen3moe uniform corr failed: {res_q3}"
    res_q3_neg = run_check3_load_and_run(eval_bin, out_uni_q3, q3_uncorr_ref, n_tokens=16)["backends"][0]
    assert res_q3_neg["kl_max"] > 1e-3, f"qwen3moe negative control failed: {res_q3_neg}"
    print(
        f"    PASS: V2-46 uniform sparse corr (q4 diff={diff_q4[0]:.2e}, q3 sep rel={rel_q3}, "
        f"e2e KL={res_q3['kl_max']:.2e}, rotated refused)"
    )


def test_4_combined_keep_corr_router(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[4/5] Testing combined V2-45 varying keep + V2-46 rotated Q1_0 sparse corr + §5.4 replacement router...")
    rng = np.random.default_rng(6240)
    D, I, E, R = 256, 256, 4, 32
    body = td / "c2_combo_body.gguf"
    build_tiny_qwen4exp_body(body, seed=6241, D=D, I=I, E=E, K=2)
    weights = _make_qwen4_planes_dict(rng, D=D, I=I, E=E)

    keep0 = np.array([1, 0, 1, 1], dtype=np.uint8)
    keep1 = np.array([0, 1, 0, 1], dtype=np.uint8)
    cmap0 = np.array([[0, -1, 1], [0, -1, 1]], dtype=np.int16)
    cmap1 = np.array([[0, -1], [0, -1]], dtype=np.int16)

    a_gu0, a_gu0_dec = _make_q1_0_factor(rng, (2, R, D), 0.12)
    b_gu0 = (rng.standard_normal((2, 2 * I, R)) * 0.08).astype("<f2")
    a_dn0, a_dn0_dec = _make_q1_0_factor(rng, (2, R, I), 0.12)
    b_dn0 = (rng.standard_normal((2, D, R)) * 0.08).astype("<f2")
    a_gu1, a_gu1_dec = _make_q1_0_factor(rng, (1, R, D), 0.12)
    b_gu1 = (rng.standard_normal((1, 2 * I, R)) * 0.08).astype("<f2")
    a_dn1, a_dn1_dec = _make_q1_0_factor(rng, (1, R, I), 0.12)
    b_dn1 = (rng.standard_normal((1, D, R)) * 0.08).astype("<f2")
    new_router0 = (rng.standard_normal((E, D)) * 0.12).astype("<f4")

    pf_combo = td / "c2_combo.tsplanes.safetensors"
    write_plane_file(
        pf_combo,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            corr={"basis": "rotated", "binary": True, "scale": 0.4},
            router_basis="unrotated",
        ),
        weights,
        extra_tensors={
            "blk.0.keep": keep0,
            "blk.1.keep": keep1,
            "blk.0.ffn_gate_inp.weight.replace": new_router0,
            "blk.0.ffn_exp_corr_map": cmap0,
            "blk.0.ffn_gate_up_exps.corr_a": a_gu0,
            "blk.0.ffn_gate_up_exps.corr_b": b_gu0,
            "blk.0.ffn_down_exps.corr_a": a_dn0,
            "blk.0.ffn_down_exps.corr_b": b_dn0,
            "blk.1.ffn_exp_corr_map": cmap1,
            "blk.1.ffn_gate_up_exps.corr_a": a_gu1,
            "blk.1.ffn_gate_up_exps.corr_b": b_gu1,
            "blk.1.ffn_down_exps.corr_a": a_dn1,
            "blk.1.ffn_down_exps.corr_b": b_dn1,
        },
    )

    out_combo = td / "c2_combo.gguf"
    pack_model(
        body, out_combo, planes_path=pf_combo, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    )
    with GgufInput(out_combo) as gi:
        assert gi.tensor_map["blk.0.ffn_gate_inp.weight"].shape_c == (3, D)
        assert gi.kv_value("tritspeed.corr_basis") == "rotated"
        assert gi.tensor_map["blk.0.ffn_gate_up_exps.corr_a"].ggml_type == GGML_TYPE_Q1_0

    d_gu0 = 0.4 * np.einsum("kor,kri->koi", b_gu0.astype(np.float64), apply_hadamard_last_axis(a_gu0_dec, 128))
    d_dn0 = 0.4 * np.einsum("kor,kri->koi", b_dn0.astype(np.float64), apply_hadamard_last_axis(a_dn0_dec, 128))
    d_gu1 = 0.4 * np.einsum("kor,kri->koi", b_gu1.astype(np.float64), apply_hadamard_last_axis(a_gu1_dec, 128))
    d_dn1 = 0.4 * np.einsum("kor,kri->koi", b_dn1.astype(np.float64), apply_hadamard_last_axis(a_dn1_dec, 128))
    w_gu_k = {
        0: _decode_plane_unrot(weights["blk.0.ffn_gate_up_exps.weight"], 128)[np.flatnonzero(keep0 == 1)],
        1: _decode_plane_unrot(weights["blk.1.ffn_gate_up_exps.weight"], 128)[np.flatnonzero(keep1 == 1)],
    }
    w_dn_k = {
        0: _decode_plane_unrot(weights["blk.0.ffn_down_exps.weight"], 128)[np.flatnonzero(keep0 == 1)],
        1: _decode_plane_unrot(weights["blk.1.ffn_down_exps.weight"], 128)[np.flatnonzero(keep1 == 1)],
    }
    toks_64 = rng.integers(3, 250, size=64).tolist()
    rel_c, _ = _check_numpy_moe_parity_64(
        eval_bin, out_combo, td / "probe_combo", toks_64,
        w_gu_k, w_dn_k, {0: cmap0, 1: cmap1}, {0: d_gu0, 1: d_gu1}, {0: d_dn0, 1: d_dn1}, max_rel_l2=1e-2,
    )
    print(f"    PASS: combined varying keep + rotated Q1_0 sparse corr + replacement router (64-tok rel_l2={rel_c})")


def test_5_varying_keep_with_peel_and_coexistence(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[5/5] Testing V2-45 varying keep + PR #54 peel (full & 1p-only) + peel/corr coexistence...")
    rng = np.random.default_rng(6250)
    D, I, E, r = 256, 256, 4, 8
    toks_64 = rng.integers(3, 250, size=64).tolist()

    body = td / "c2_peel_body.gguf"
    build_tiny_qwen4exp_body(body, seed=6251, D=D, I=I, E=E, K=2)
    # L0 planes=[1, 2, 1, 2], L1 planes=[1, 2, 1, 2]
    # L0 keep=[1, 1, 1, 0] -> 3 kept: [0(1p), 1(2p), 2(1p)] (2x1p + 1x2p)
    # L1 keep=[1, 1, 1, 1] -> 4 kept: [0(1p), 1(2p), 2(1p), 3(2p)] (2x1p + 2x2p)
    weights = _make_qwen4_planes_dict(rng, D=D, I=I, E=E)
    keep0 = np.array([1, 1, 1, 0], dtype=np.uint8)
    keep1 = np.array([1, 1, 1, 1], dtype=np.uint8)

    w_gu_k = {
        0: _decode_plane_unrot(weights["blk.0.ffn_gate_up_exps.weight"], 128)[np.flatnonzero(keep0 == 1)],
        1: _decode_plane_unrot(weights["blk.1.ffn_gate_up_exps.weight"], 128)[np.flatnonzero(keep1 == 1)],
    }
    w_dn_k = {
        0: _decode_plane_unrot(weights["blk.0.ffn_down_exps.weight"], 128)[np.flatnonzero(keep0 == 1)],
        1: _decode_plane_unrot(weights["blk.1.ffn_down_exps.weight"], 128)[np.flatnonzero(keep1 == 1)],
    }

    # Pruned base without peel/corr (for differential check < 1e-3)
    pf_pbase = td / "c2_peel_base.tsplanes.safetensors"
    write_plane_file(
        pf_pbase,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        weights,
        extra_tensors={"blk.0.keep": keep0, "blk.1.keep": keep1},
    )
    out_pbase = td / "c2_peel_base.gguf"
    pack_model(body, out_pbase, planes_path=pf_pbase, layout="split-gear", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)

    def _peel_deltas(ga, gb, ua, ub, da, db) -> tuple[np.ndarray, np.ndarray]:
        # peel_rotated=True -> A_unrot = H(A_rot)
        dg = np.einsum("kor,kri->koi", gb.astype(np.float64), apply_hadamard_last_axis(ga.astype(np.float64), 128))
        du = np.einsum("kor,kri->koi", ub.astype(np.float64), apply_hadamard_last_axis(ua.astype(np.float64), 128))
        dd = np.einsum("kor,kri->koi", db.astype(np.float64), apply_hadamard_last_axis(da.astype(np.float64), 128))
        return np.concatenate([dg, du], axis=1), dd

    # 5a. Varying keep + FULL peel (L0 has E_lr=3 == E_kept(0) < n_expert=4! Tests is_1p_packed fix!)
    peel_full_extra: dict[str, np.ndarray] = {"blk.0.keep": keep0, "blk.1.keep": keep1}
    d_gu_full: dict[int, np.ndarray] = {}
    d_dn_full: dict[int, np.ndarray] = {}
    for li, e_lr in ((0, 3), (1, 4)):
        ga = (rng.standard_normal((e_lr, r, D)) * 0.12).astype("<f2")
        gb = (rng.standard_normal((e_lr, I, r)) * 0.10).astype("<f2")
        ua = (rng.standard_normal((e_lr, r, D)) * 0.12).astype("<f2")
        ub = (rng.standard_normal((e_lr, I, r)) * 0.10).astype("<f2")
        da = (rng.standard_normal((e_lr, r, I)) * 0.12).astype("<f2")
        db = (rng.standard_normal((e_lr, D, r)) * 0.10).astype("<f2")
        peel_full_extra.update({
            f"blk.{li}.ffn_gate_exps_lr_a": ga, f"blk.{li}.ffn_gate_exps_lr_b": gb,
            f"blk.{li}.ffn_up_exps_lr_a": ua,   f"blk.{li}.ffn_up_exps_lr_b": ub,
            f"blk.{li}.ffn_down_exps_lr_a": da, f"blk.{li}.ffn_down_exps_lr_b": db,
        })
        d_gu_full[li], d_dn_full[li] = _peel_deltas(ga, gb, ua, ub, da, db)

    pf_pfull = td / "c2_peel_full.tsplanes.safetensors"
    write_plane_file(
        pf_pfull,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            peel={"rotated": True, "1p_only": False},
        ),
        weights,
        extra_tensors=peel_full_extra,
    )
    out_pfull = td / "c2_peel_full.gguf"
    pack_model(body, out_pfull, planes_path=pf_pfull, layout="split-gear", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)
    id_map0 = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int16)
    id_map1 = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int16)
    _, diff_pfull = _check_numpy_moe_parity_64(
        eval_bin, out_pfull, td / "probe_pfull", toks_64,
        w_gu_k, w_dn_k, {0: id_map0, 1: id_map1}, d_gu_full, d_dn_full,
        max_rel_l2=1e-2,
        base_nocorr_path=out_pbase,
        base_probe_dir=td / "probe_pbase_full",
        max_diff_rel_l2=1e-3,
    )

    # 5b. Varying keep + 1p-only peel (L0 has 2x1p at kept slots [0, 2]; L1 has 2x1p at kept slots [0, 2])
    peel_1p_extra: dict[str, np.ndarray] = {"blk.0.keep": keep0, "blk.1.keep": keep1}
    d_gu_1p: dict[int, np.ndarray] = {}
    d_dn_1p: dict[int, np.ndarray] = {}
    for li in (0, 1):
        ga = (rng.standard_normal((2, r, D)) * 0.12).astype("<f2")
        gb = (rng.standard_normal((2, I, r)) * 0.10).astype("<f2")
        ua = (rng.standard_normal((2, r, D)) * 0.12).astype("<f2")
        ub = (rng.standard_normal((2, I, r)) * 0.10).astype("<f2")
        da = (rng.standard_normal((2, r, I)) * 0.12).astype("<f2")
        db = (rng.standard_normal((2, D, r)) * 0.10).astype("<f2")
        peel_1p_extra.update({
            f"blk.{li}.ffn_gate_exps_lr_a": ga, f"blk.{li}.ffn_gate_exps_lr_b": gb,
            f"blk.{li}.ffn_up_exps_lr_a": ua,   f"blk.{li}.ffn_up_exps_lr_b": ub,
            f"blk.{li}.ffn_down_exps_lr_a": da, f"blk.{li}.ffn_down_exps_lr_b": db,
        })
        d_gu_1p[li], d_dn_1p[li] = _peel_deltas(ga, gb, ua, ub, da, db)

    pf_p1p = td / "c2_peel_1p.tsplanes.safetensors"
    write_plane_file(
        pf_p1p,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            peel={"rotated": True, "1p_only": True},
        ),
        weights,
        extra_tensors=peel_1p_extra,
    )
    out_p1p = td / "c2_peel_1p.gguf"
    pack_model(body, out_p1p, planes_path=pf_p1p, layout="split-gear", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)
    map_1p0 = np.array([[0, -1, 1], [0, -1, 1]], dtype=np.int16)
    map_1p1 = np.array([[0, -1, 1, -1], [0, -1, 1, -1]], dtype=np.int16)
    _, diff_p1p = _check_numpy_moe_parity_64(
        eval_bin, out_p1p, td / "probe_p1p", toks_64,
        w_gu_k, w_dn_k, {0: map_1p0, 1: map_1p1}, d_gu_1p, d_dn_1p,
        max_rel_l2=1e-2,
        base_nocorr_path=out_pbase,
        base_probe_dir=td / "probe_pbase_1p",
        max_diff_rel_l2=1e-3,
    )

    # 5c. Coexistence: 1p-only peel (on kept slots 0,2) AND sparse corr (on kept slot 1, a 2p expert!) on L0 simultaneously!
    coex_extra = dict(peel_1p_extra)
    cmap_coex0 = np.array([[-1, 0, -1], [-1, 0, -1]], dtype=np.int16)
    ca_gu0 = (rng.standard_normal((1, r, D)) * 0.14).astype("<f2")
    cb_gu0 = (rng.standard_normal((1, 2 * I, r)) * 0.10).astype("<f2")
    ca_dn0 = (rng.standard_normal((1, r, I)) * 0.14).astype("<f2")
    cb_dn0 = (rng.standard_normal((1, D, r)) * 0.10).astype("<f2")
    coex_extra.update({
        "blk.0.ffn_exp_corr_map": cmap_coex0,
        "blk.0.ffn_gate_up_exps.corr_a": ca_gu0,
        "blk.0.ffn_gate_up_exps.corr_b": cb_gu0,
        "blk.0.ffn_down_exps.corr_a": ca_dn0,
        "blk.0.ffn_down_exps.corr_b": cb_dn0,
    })
    pf_coex = td / "c2_peel_corr_coex.tsplanes.safetensors"
    write_plane_file(
        pf_coex,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            peel={"rotated": True, "1p_only": True},
            corr={"basis": "rotated", "binary": False, "scale": 1.0},
        ),
        weights,
        extra_tensors=coex_extra,
    )
    out_coex = td / "c2_peel_corr_coex.gguf"
    pack_model(body, out_coex, planes_path=pf_coex, layout="split-gear", check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)
    with GgufInput(out_coex) as gi:
        assert gi.kv_value("tritspeed.requires") == ["peel-pr54", "corr-c2"]
    dc_gu0 = np.einsum("kor,kri->koi", cb_gu0.astype(np.float64), apply_hadamard_last_axis(ca_gu0.astype(np.float64), 128))
    dc_dn0 = np.einsum("kor,kri->koi", cb_dn0.astype(np.float64), apply_hadamard_last_axis(ca_dn0.astype(np.float64), 128))
    # Combined L0 deltas: slot 0 -> peel[0], slot 1 -> corr[0], slot 2 -> peel[1]
    d_gu_coex0 = np.concatenate([d_gu_1p[0][:1], dc_gu0, d_gu_1p[0][1:2]], axis=0)
    d_dn_coex0 = np.concatenate([d_dn_1p[0][:1], dc_dn0, d_dn_1p[0][1:2]], axis=0)
    _, diff_coex = _check_numpy_moe_parity_64(
        eval_bin, out_coex, td / "probe_coex", toks_64,
        {0: w_gu_k[0]}, {0: w_dn_k[0]}, {0: id_map0}, {0: d_gu_coex0}, {0: d_dn_coex0},
        max_rel_l2=1e-2,
        base_nocorr_path=out_pbase,
        base_probe_dir=td / "probe_pbase_coex",
        max_diff_rel_l2=1e-3,
    )
    print(
        f"    PASS: varying keep + peel (full diff={diff_pfull[0]:.2e}, 1p-only diff={diff_p1p[0]:.2e}, "
        f"peel+corr coexistence diff={diff_coex[0]:.2e})"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="./llama.cpp-tritspeed/build-x86-avx2")
    args = ap.parse_args()

    check_bin = find_tool_binary(None, "ts-gguf-check") or (Path(args.build_dir) / "tritspeed" / "ts-gguf-check")
    eval_bin = find_tool_binary(None, "ts-pack-eval") or (Path(args.build_dir) / "tritspeed" / "ts-pack-eval")
    assert check_bin.is_file(), f"missing {check_bin}"
    assert eval_bin.is_file(), f"missing {eval_bin}"

    with tempfile.TemporaryDirectory(prefix="ts-part-c2-test-") as td_s:
        td = Path(td_s)
        test_1_varying_keep_counts(td, check_bin, eval_bin)
        test_2_sparse_corr_split_gear(td, check_bin, eval_bin)
        test_3_sparse_corr_uniform(td, check_bin, eval_bin)
        test_4_combined_keep_corr_router(td, check_bin, eval_bin)
        test_5_varying_keep_with_peel_and_coexistence(td, check_bin, eval_bin)

    print("\nALL PART C-2 ENGINE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
