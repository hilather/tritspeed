#!/usr/bin/env python3
"""CPU-only CI test suite for Part C packer-only items (spec §5.1–§5.5, MIT, tritspeed).

Tests zero-download tiny synthetic models across every Part C packer-only feature:
  - §5.1: Mixed 1p/2p experts with 2p "sink" experts inside a mostly 1p layer (split-gear + uniform)
  - §5.2: Uniform-count pruned experts (`blk.N.keep`), `tritspeed.expert_keep.<N>`, `<arch>.expert_count`,
          renormalization flag check + `--allow-reweight`, varying-count refusal, and masked-reference parity
  - §5.3: Per-expert corrections using PR #54 peel names (`blk.N.ffn_{gate,up,down}_exps_lr_{a,b}`,
          `tritspeed.peel.{rank,rotated,1p_only}`, full-E & 1p_only) plus non-peel `corr_*` with float64
          basis fold and stock `Q1_0` binary factor encoding
  - §5.4: Replacement routers (`{gguf_name}.replace`) with and without pruning, plus rotated-router & NaN refusal
  - §5.5: `tritspeed-pack lora` on `qwen4exp` including DeltaNet `ssm_out` & `attn_gate` head reordering via
          `modify_tensors`, per-weight float64 parity (< 1e-6), end-to-end `base + --lora` vs merged float ref
          BOTH without and WITH `prism.hadamard.gdn_v_grouped=true`, plus `--merge-lora` (and ternary refusal).

Usage:
  python3 -B tests/test_tritspeed_part_c.py [--build-dir llama.cpp-tritspeed/build-x86-avx2]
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

from test_tritspeed_pack import (  # noqa: E402
    _rand_ternary_f32,
    _spec_f32,
    build_tiny_minicpm5_moe_pair,
    build_tiny_qwen4exp_body,
)
from ts_gguf.formats import (  # noqa: E402
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    apply_hadamard_last_axis,
)
from ts_gguf.gguf_io import (  # noqa: E402
    GGUFValueType,
    GgufInput,
    GgufKV,
    OutputTensorSpec,
    write_gguf_via_gguf_py,
)
from ts_gguf.lora import export_lora_adapter  # noqa: E402
from ts_gguf.pack import (  # noqa: E402
    CHECK3_PROMPTS,
    _compute_kl_and_top1,
    find_tool_binary,
    pack_model,
    run_check3_load_and_run,
    run_ts_gguf_check_hash,
)
from ts_gguf.part_c import GGML_TYPE_Q1_0, GGML_TYPE_Q8_0, dequant_q1_0, encode_q1_0  # noqa: E402
from ts_gguf.planes import (  # noqa: E402
    PlaneFileHeader,
    RotationSpec,
    write_plane_file,
    write_safetensors,
)


def _make_qwen4_planes_dict(
    rng: np.random.Generator,
    E: int = 4,
    I: int = 256,
    D: int = 256,
    planes_per_layer: dict[int, np.ndarray] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    weights: dict[str, dict[str, np.ndarray]] = {}
    for li in (0, 1):
        pl = planes_per_layer[li] if planes_per_layer else np.array([1, 2, 1, 2], dtype=np.uint8)
        for nm, shp in (
            (f"blk.{li}.ffn_gate_up_exps.weight", (E, 2 * I, D)),
            (f"blk.{li}.ffn_down_exps.weight", (E, D, I)),
        ):
            _, t1, s1 = _rand_ternary_f32(rng, shp, group=128)
            _, t2, s2 = _rand_ternary_f32(rng, shp, group=128)
            s2 = (s2.astype(np.float32) * 0.5).astype("<f2")
            weights[nm] = {"t1": t1, "s1": s1, "t2": t2, "s2": s2, "planes": pl}
    return weights


def test_51_sink_experts(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[1/5] Testing §5.1 mixed 1p/2p with 2p sink expert in mostly-1p layer (split-gear & uniform)...")
    rng = np.random.default_rng(5101)
    body = td / "c51_body.gguf"
    build_tiny_qwen4exp_body(body, seed=5100, D=256, I=256, E=4, K=2)
    # Mostly 1-plane layer with expert 2 kept on 2 planes as a "sink" expert
    pl = np.array([1, 1, 2, 1], dtype=np.uint8)
    pf = td / "c51_sink.tsplanes.safetensors"
    write_plane_file(
        pf,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        _make_qwen4_planes_dict(rng, planes_per_layer={0: pl, 1: pl}),
    )

    for layout in ("split-gear", "uniform"):
        out = td / f"c51_{layout}.gguf"
        ref = td / f"c51_{layout}_ref.gguf"
        rep = pack_model(
            body, out, planes_path=pf, layout=layout, reference_out=ref,
            check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
        )
        assert rep.checks["readback"]["ok"] is True
        assert rep.checks["load_and_run"]["backends"][0]["top1_agreement"] == 1.0
        assert rep.checks["load_and_run"]["backends"][0]["kl_max"] < 1e-4
        if layout == "split-gear":
            by_nm = {t.name: t for t in rep.tensors}
            assert by_nm["blk.0.ffn_gate_up_exps.ptq1_0"].shape[0] == 3
            assert by_nm["blk.0.ffn_gate_up_exps.ptq2_0"].shape[0] == 1
    print("    PASS: §5.1 sink experts (split-gear 3x1p+1x2p & uniform)")


def test_52_pruned_experts(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[2/5] Testing §5.2 uniform-count expert pruning, norm-flag check, --allow-reweight, and varying-count refusal...")
    rng = np.random.default_rng(5201)
    body = td / "c52_q4_body.gguf"
    build_tiny_qwen4exp_body(body, seed=5200, D=256, I=256, E=4, K=2)
    weights = _make_qwen4_planes_dict(rng)

    # Uniform kept count = 3 across both layers (different expert dropped per layer!)
    keep0 = np.array([1, 0, 1, 1], dtype=np.uint8)
    keep1 = np.array([1, 1, 0, 1], dtype=np.uint8)
    pf_pruned = td / "c52_pruned.tsplanes.safetensors"
    write_plane_file(
        pf_pruned,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        weights,
        extra_tensors={"blk.0.keep": keep0, "blk.1.keep": keep1},
    )

    for layout in ("split-gear", "uniform"):
        out = td / f"c52_{layout}.gguf"
        ref = td / f"c52_{layout}_ref.gguf"
        rep = pack_model(
            body, out, planes_path=pf_pruned, layout=layout, reference_out=ref,
            check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
        )
        assert rep.summary["pruning"]["n_expert_orig"] == 4
        assert rep.summary["pruning"]["n_kept"] == 3
        assert rep.summary["pruning"]["renormalizes"] is True
        assert rep.summary["pruning"]["reweighted"] is False
        assert rep.checks["load_and_run"]["backends"][0]["top1_agreement"] == 1.0
        assert rep.checks["load_and_run"]["backends"][0]["kl_max"] < 1e-4
        with GgufInput(out) as gi:
            assert gi.kv_value("qwen4exp.expert_count") == 3
            assert gi.tensor_map["blk.0.ffn_gate_inp.weight"].shape_c == (3, 256)
            assert gi.tensor_map["blk.1.ffn_gate_inp.weight"].shape_c == (3, 256)
            assert gi.kv_value("tritspeed.expert_keep.0") == [0, 2, 3]
            assert gi.kv_value("tritspeed.expert_keep.1") == [0, 1, 3]
            if layout == "split-gear":
                # Verify split-gear ffn_exp_map is compacted & remapped to kept experts [0,2,3] (planes [1,1,2])
                # and [0,1,3] (planes [1,2,2])!
                gear_ids = json.loads(gi.kv_value("tritspeed.exp_map_gear_ids"))
                g1p, g2p = int(gear_ids["ptq1_0"]), int(gear_ids["ptq2_0"])
                emap0 = gi.tensor_u8_view("blk.0.ffn_exp_map").view("<i2").reshape(2, 3)
                emap1 = gi.tensor_u8_view("blk.1.ffn_exp_map").view("<i2").reshape(2, 3)
                assert [(int(c) >> 12, int(c) & 0xFFF) for c in emap0[0]] == [(g1p, 0), (g1p, 1), (g2p, 0)]
                assert [(int(c) >> 12, int(c) & 0xFFF) for c in emap1[0]] == [(g1p, 0), (g2p, 0), (g2p, 1)]
                assert np.array_equal(emap0[0], emap0[1]) and np.array_equal(emap1[0], emap1[1])

    # PR #61 review checks:
    # (a) TSUSAGE1 usage profile passed alongside pruning -> MUST REFUSE
    try:
        pack_model(
            body, td / "c52_usage_refuse.gguf", planes_path=pf_pruned, layout="split-gear",
            usage_profile="/tmp/fake.tsusage1", check_bin=check_bin, eval_bin=eval_bin,
            run_check3=False, log=lambda *_: None,
        )
        raise AssertionError("expected refusal for TSUSAGE1 alongside pruning")
    except SystemExit as exc:
        assert "REFUSE" in str(exc) and "TSUSAGE1" in str(exc)

    # (b) TRITSPEED_TOPK_NORM_K > n_kept -> MUST REFUSE
    prev_k_env = os.environ.get("TRITSPEED_TOPK_NORM_K")
    try:
        os.environ["TRITSPEED_TOPK_NORM_K"] = "4"
        try:
            pack_model(
                body, td / "c52_topknorm_refuse.gguf", planes_path=pf_pruned, layout="split-gear",
                check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
            )
            raise AssertionError("expected refusal for TRITSPEED_TOPK_NORM_K > n_kept")
        except SystemExit as exc:
            assert "REFUSE" in str(exc) and "TRITSPEED_TOPK_NORM_K" in str(exc)
    finally:
        if prev_k_env is None:
            os.environ.pop("TRITSPEED_TOPK_NORM_K", None)
        else:
            os.environ["TRITSPEED_TOPK_NORM_K"] = prev_k_env

    # (c) Body with nextn/MTP MoE layer during pruning -> MUST REFUSE
    body_nextn = td / "c52_q4_nextn.gguf"
    with GgufInput(body) as gi:
        nx_specs = [
            _spec_f32(t.name, np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True))
            for t in gi.tensors
        ]
        nx_specs.append(_spec_f32("blk.2.ffn_gate_inp.weight", np.zeros((4, 256), dtype="<f4")))
        nx_specs.append(_spec_f32("blk.2.nextn.eh_proj.weight", np.zeros((256, 512), dtype="<f4")))
        write_gguf_via_gguf_py(body_nextn, arch="qwen4exp", kvs=gi.kvs, tensors=nx_specs, alignment=32)
    try:
        pack_model(
            body_nextn, td / "c52_nextn_refuse.gguf", planes_path=pf_pruned, layout="split-gear",
            check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
        )
        raise AssertionError("expected refusal when pruning body with nextn/MTP layer")
    except SystemExit as exc:
        assert "REFUSE" in str(exc) and "nextn" in str(exc)

    # (d) Block-aligned Q8_0 router row slicing on axis 0 -> PASS with Check 1 bit-exact readback!
    def _encode_q8_0(arr_f32: np.ndarray) -> bytes:
        g = arr_f32.reshape(-1, 32)
        d = (np.max(np.abs(g), axis=-1) / 127.0).astype("<f2")
        d32 = d.astype(np.float32)[:, None]
        q = np.clip(np.round(np.where(d32 > 0, g / d32, 0.0)), -127, 127).astype(np.int8)
        out_u8 = np.empty((g.shape[0], 34), dtype=np.uint8)
        out_u8[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
        out_u8[:, 2:34] = q.view(np.uint8)
        return out_u8.tobytes()

    body_q8r = td / "c52_q4_q8router.gguf"
    with GgufInput(body) as gi:
        q8_specs = []
        for t in gi.tensors:
            arr = np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True)
            if t.name == "blk.0.ffn_gate_inp.weight":
                b_q8 = _encode_q8_0(arr)
                q8_specs.append(
                    OutputTensorSpec(
                        name=t.name, shape_c=t.shape_c, ggml_type=GGML_TYPE_Q8_0, nbytes=len(b_q8),
                        data_fn=lambda bb=b_q8: np.frombuffer(bb, dtype=np.uint8),
                    )
                )
            else:
                q8_specs.append(_spec_f32(t.name, arr))
        write_gguf_via_gguf_py(body_q8r, arch="qwen4exp", kvs=gi.kvs, tensors=q8_specs, alignment=32)
    out_q8r = td / "c52_q8router_pruned.gguf"
    rep_q8r = pack_model(
        body_q8r, out_q8r, planes_path=pf_pruned, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, check3_tokens=8, log=lambda *_: None,
    )
    assert rep_q8r.checks["readback"]["ok"] is True
    with GgufInput(out_q8r) as gi:
        assert gi.tensor_map["blk.0.ffn_gate_inp.weight"].ggml_type == GGML_TYPE_Q8_0
        assert gi.tensor_map["blk.0.ffn_gate_inp.weight"].shape_c == (3, 256)

    # Varying kept counts per layer -> supported via Part C-2 blk.N.ffn_exp_keep (V2-45)
    pf_vary = td / "c52_vary.tsplanes.safetensors"
    write_plane_file(
        pf_vary,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        weights,
        extra_tensors={"blk.0.keep": np.array([1, 0, 1, 1], dtype=np.uint8), "blk.1.keep": np.array([1, 0, 0, 1], dtype=np.uint8)},
    )
    out_vary = td / "c52_vary_out.gguf"
    rep_vary = pack_model(
        body, out_vary, planes_path=pf_vary, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
    )
    assert rep_vary.summary["pruning"]["varying"] is True
    assert rep_vary.summary["pruning"]["kept_by_layer"] == {"0": 3, "1": 2}
    with GgufInput(out_vary) as gi:
        assert gi.kv_value("qwen4exp.expert_count") == 4
        assert gi.tensor_map["blk.0.ffn_exp_keep"].shape_c == (3,)
        assert gi.tensor_map["blk.1.ffn_exp_keep"].shape_c == (2,)
        assert gi.tensor_map["blk.0.ffn_gate_inp.weight"].shape_c == (3, 256)
        assert gi.tensor_map["blk.1.ffn_gate_inp.weight"].shape_c == (2, 256)

    # Non-renormalizing arch (minicpm5_moe with expert_weights_norm=False) -> REFUSE without --allow-reweight, PASS with it!
    mc_u, mc_r = td / "c52_mc_u.gguf", td / "c52_mc_r.gguf"
    build_tiny_minicpm5_moe_pair(mc_u, mc_r, seed=5210)
    mc_nonorm = td / "c52_mc_nonorm.gguf"
    with GgufInput(mc_u) as gi:
        kvs = [
            GgufKV(kv.key, False, int(GGUFValueType.BOOL)) if kv.key == "minicpm5_moe.expert_weights_norm" else kv
            for kv in gi.kvs
        ]
        specs = [_spec_f32(t.name, np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True)) for t in gi.tensors]
        write_gguf_via_gguf_py(mc_nonorm, arch="minicpm5_moe", kvs=kvs, tensors=specs, alignment=32)

    mc_weights = {}
    for nm, shp in (
        ("blk.1.ffn_gate_exps.weight", (4, 256, 256)),
        ("blk.1.ffn_up_exps.weight", (4, 256, 256)),
        ("blk.1.ffn_down_exps.weight", (4, 256, 256)),
    ):
        _, t1, s1 = _rand_ternary_f32(rng, shp, group=128)
        mc_weights[nm] = {"t1": t1, "s1": s1}
    pf_mc = td / "c52_mc.tsplanes.safetensors"
    write_plane_file(
        pf_mc,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        mc_weights,
        extra_tensors={"blk.1.keep": np.array([1, 1, 0, 1], dtype=np.uint8)},
    )
    try:
        pack_model(mc_nonorm, td / "c52_mc_refuse.gguf", planes_path=pf_mc, layout="split-gear",
                   check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)
        raise AssertionError("expected refusal for non-renormalizing pruning without --allow-reweight")
    except SystemExit as exc:
        assert "REFUSE" in str(exc) and "--allow-reweight" in str(exc)

    # Verify directly on live llama.cpp inference that pruning (E=3) gives the EXACT same
    # function as masking the dropped expert before top-k in the unpruned (E=4) float model
    # when expert_weights_norm=True (minicpm5_moe).
    mc_pruned_norm = td / "c52_mc_norm_pruned.gguf"
    mc_ref_unpruned_masked = td / "c52_mc_unpruned_masked.gguf"
    rep_mc_norm = pack_model(
        mc_u, mc_pruned_norm, planes_path=pf_mc, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
    )
    assert rep_mc_norm.summary["pruning"]["renormalizes"] is True
    assert rep_mc_norm.summary["pruning"]["reweighted"] is False
    # Build unpruned E=4 float model with exact same decoded ternary weights (unrotated) and dropped expert 2 masked via exp_probs_b=-1e9
    with GgufInput(mc_u) as gi:
        masked_specs = []
        for t in gi.tensors:
            arr = np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True)
            if t.name in mc_weights:
                w = mc_weights[t.name]
                dec = (w["t1"].astype(np.float32).reshape(*w["t1"].shape[:-1], -1, 128) * w["s1"].astype(np.float32)[..., None]).reshape(t.shape_c)
                arr = apply_hadamard_last_axis(dec, 128).astype("<f4")
            elif t.name == "blk.1.exp_probs_b.bias":
                arr[2] = -1.0e9
            masked_specs.append(_spec_f32(t.name, arr))
        write_gguf_via_gguf_py(mc_ref_unpruned_masked, arch="minicpm5_moe", kvs=gi.kvs, tensors=masked_specs, alignment=32)
    mask_res = run_check3_load_and_run(eval_bin, mc_pruned_norm, mc_ref_unpruned_masked, n_tokens=16)
    mask_cmp = mask_res["backends"][0]
    assert mask_cmp["top1_agreement"] == 1.0, f"pruned vs unpruned-masked top1 mismatch: {mask_cmp}"
    assert mask_cmp["kl_max"] < 1e-4, f"pruned vs unpruned-masked KL too high: {mask_cmp}"

    mc_ok = td / "c52_mc_ok.gguf"
    rep_mc = pack_model(
        mc_nonorm, mc_ok, planes_path=pf_mc, layout="split-gear", allow_reweight=True,
        check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
    )
    assert rep_mc.summary["pruning"]["reweighted"] is True
    with GgufInput(mc_ok) as gi:
        assert gi.kv_value("minicpm5_moe.expert_count") == 3
        assert gi.tensor_map["blk.1.exp_probs_b.bias"].shape_c == (3,)
    print("    PASS: §5.2 uniform pruning, non-renormalizing refusal + --allow-reweight, varying-count refusal")


def test_53_and_54_peel_corr_and_router(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[3/5] Testing §5.3 (PR #54 peel + extra Q1_0 corr with float64 basis fold) & §5.4 (replacement router)...")
    rng = np.random.default_rng(5301)
    body = td / "c53_body.gguf"
    build_tiny_qwen4exp_body(body, seed=5300, D=256, I=256, E=4, K=2)
    E, I, D, r = 4, 256, 256, 8
    pl = np.array([1, 2, 1, 2], dtype=np.uint8)
    weights = _make_qwen4_planes_dict(rng, E=E, I=I, D=D, planes_per_layer={0: pl, 1: pl})

    # 3a. PR #54 peel sidecars (1p_only -> E_lr = 2 per layer) + replacement router (F32)
    extra_peel: dict[str, np.ndarray] = {}
    for li in (0, 1):
        extra_peel[f"blk.{li}.ffn_gate_exps_lr_a"] = (rng.standard_normal((2, r, D)) * 0.02).astype("<f2")
        extra_peel[f"blk.{li}.ffn_gate_exps_lr_b"] = (rng.standard_normal((2, I, r)) * 0.02).astype("<f2")
        extra_peel[f"blk.{li}.ffn_up_exps_lr_a"] = (rng.standard_normal((2, r, D)) * 0.02).astype("<f2")
        extra_peel[f"blk.{li}.ffn_up_exps_lr_b"] = (rng.standard_normal((2, I, r)) * 0.02).astype("<f2")
        extra_peel[f"blk.{li}.ffn_down_exps_lr_a"] = (rng.standard_normal((2, r, I)) * 0.02).astype("<f2")
        extra_peel[f"blk.{li}.ffn_down_exps_lr_b"] = (rng.standard_normal((2, D, r)) * 0.02).astype("<f2")
    new_router = (rng.standard_normal((E, D)) * 0.1).astype("<f4")
    extra_peel["blk.0.ffn_gate_inp.weight.replace"] = new_router

    pf_peel = td / "c53_peel.tsplanes.safetensors"
    write_plane_file(
        pf_peel,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            peel={"rotated": True, "1p_only": True},
        ),
        weights,
        extra_tensors=extra_peel,
    )
    out_peel = td / "c53_peel_out.gguf"
    # Default MUST REFUSE engine-pending peel tensors (requires PR #54) unless --allow-engine-pending is set
    # On Part C-2 (stacked on PR #54 peel + PR #55 + V2-45/46), peel-pr54 is supported so peel packs by default
    # and still records tritspeed.requires=["peel-pr54"]. Also verify check_engine_pending_requirements refuses when
    # peel-pr54 is omitted from supported_features.
    from ts_gguf.part_c import check_engine_pending_requirements
    from ts_gguf.planes import PlaneFile
    with PlaneFile(pf_peel) as pf_chk:
        try:
            check_engine_pending_requirements(pf_chk, allow_engine_pending=False, supported_features=set())
            raise AssertionError("expected refusal for engine-pending peel tensors without --allow-engine-pending")
        except SystemExit as exc:
            assert "REFUSE" in str(exc) and "peel-pr54" in str(exc) and "--allow-engine-pending" in str(exc)

    rep_peel = pack_model(
        body, out_peel, planes_path=pf_peel, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    )
    assert rep_peel.checks["readback"]["ok"] is True
    assert rep_peel.summary["requires"] == ["peel-pr54"]
    assert "peel-pr54" in rep_peel.to_text()
    with GgufInput(out_peel) as gi:
        assert gi.kv_value("tritspeed.requires") == ["peel-pr54"]
        assert gi.kv_value("tritspeed.peel.rank") == [r, r]
        assert gi.kv_value("tritspeed.peel.rotated") is True
        assert gi.kv_value("tritspeed.peel.1p_only") is True
        assert gi.tensor_map["blk.0.ffn_gate_exps_lr_a"].shape_c == (2, r, D)
        assert gi.tensor_map["blk.0.ffn_gate_exps_lr_a"].ggml_type == GGML_TYPE_F16
        assert np.array_equal(gi.tensor_u8_view("blk.0.ffn_gate_inp.weight").view("<f4").reshape(E, D), new_router)

    # 3a-prune: Verify remapping pre-prune 1p_only peel tensors across pruning (planes [1,2,1,2], keep [0,1,2,3]->[1,2,3] drops 1p expert 0!)
    extra_peel_pruned = dict(extra_peel)
    extra_peel_pruned["blk.0.keep"] = np.array([0, 1, 1, 1], dtype=np.uint8)  # keeps [1(2p), 2(1p), 3(2p)] -> only old 1p slot 1 survives!
    extra_peel_pruned["blk.1.keep"] = np.array([1, 1, 0, 1], dtype=np.uint8)  # keeps [0(1p), 1(2p), 3(2p)] -> only old 1p slot 0 survives!
    pf_peel_pr = td / "c53_peel_pruned.tsplanes.safetensors"
    write_plane_file(
        pf_peel_pr,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            peel={"rotated": True, "1p_only": True},
        ),
        weights,
        extra_tensors=extra_peel_pruned,
    )
    out_peel_pr = td / "c53_peel_pruned_out.gguf"
    pack_model(
        body, out_peel_pr, planes_path=pf_peel_pr, layout="split-gear", allow_engine_pending=True,
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    )
    with GgufInput(out_peel_pr) as gi:
        g0 = gi.tensor_u8_view("blk.0.ffn_gate_exps_lr_a").view("<f2").reshape(1, r, D)
        g1 = gi.tensor_u8_view("blk.1.ffn_gate_exps_lr_a").view("<f2").reshape(1, r, D)
        assert np.array_equal(g0[0], extra_peel["blk.0.ffn_gate_exps_lr_a"][1])
        assert np.array_equal(g1[0], extra_peel["blk.1.ffn_gate_exps_lr_a"][0])

    # 3b. Replacement router + Check 3 against --reference-out (verifies router replacement changes & matches ref!)
    pf_router = td / "c54_router.tsplanes.safetensors"
    write_plane_file(
        pf_router,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        weights,
        extra_tensors={"blk.0.ffn_gate_inp.weight.replace": new_router},
    )
    out_r = td / "c54_router_out.gguf"
    ref_r = td / "c54_router_ref.gguf"
    rep_r = pack_model(
        body, out_r, planes_path=pf_router, layout="split-gear", reference_out=ref_r,
        check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
    )
    assert rep_r.checks["load_and_run"]["backends"][0]["top1_agreement"] == 1.0
    assert rep_r.checks["load_and_run"]["backends"][0]["kl_max"] < 1e-4

    # 3c. Rotated replacement router -> MUST REFUSE (§5.4)
    pf_bad_router = td / "c54_bad_router.tsplanes.safetensors"
    write_plane_file(
        pf_bad_router,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            router_basis="rotated",
        ),
        weights,
        extra_tensors={"blk.0.ffn_gate_inp.weight.replace": new_router},
    )
    try:
        pack_model(body, td / "c54_bad_out.gguf", planes_path=pf_bad_router, layout="split-gear",
                   check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None)
        raise AssertionError("expected refusal for rotated replacement router")
    except SystemExit as exc:
        assert "REFUSE" in str(exc) and "un-rotated" in str(exc)

    # 3d. Extra non-peel corr_* with binary Q1_0 factor (width=256) + F16 corr_b (r=16) + float64 rotation fold!
    # Uniform: rotated -> unrotated fold produces exact binary Q1_0 and corr_basis="unrotated".
    # Split-gear: unrotated -> rotated fold produces exact binary Q1_0 and corr_basis="rotated" (keeps fused swiglu_r256 ON!).
    signs_b = rng.choice([-1, 1], size=(2, 16, D)).astype(np.int8)
    scales_b = rng.uniform(0.02, 0.06, size=(2, 16, D // 128)).astype("<f2")
    raw_q1 = encode_q1_0(signs_b, scales_b)
    corr_a_target_true = dequant_q1_0(raw_q1, (2, 16, D))
    # Rotate into opposite basis in float64 -> packer must fold it back in float64 to exact binary factor -> Q1_0!
    corr_a_opp = apply_hadamard_last_axis(corr_a_target_true.astype(np.float64), 128).astype("<f4")
    corr_b = (rng.standard_normal((2, 2 * I, 16)) * 0.02).astype("<f2")
    corr_map = np.array([[0, -1, 1, -1], [-1, -1, -1, -1]], dtype="<i2")

    pf_corr_uni = td / "c53_corr_uni.tsplanes.safetensors"
    write_plane_file(
        pf_corr_uni,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            corr={"basis": "rotated", "binary": True, "scale": 0.5},
        ),
        weights,
        extra_tensors={
            "blk.0.ffn_gate_up_exps.corr_a": corr_a_opp,
            "blk.0.ffn_gate_up_exps.corr_b": corr_b,
            "blk.0.ffn_exp_corr_map": corr_map,
        },
    )
    out_corr_uni = td / "c53_corr_uni_out.gguf"
    rep_corr_uni = pack_model(
        body, out_corr_uni, planes_path=pf_corr_uni, layout="uniform",
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    )
    assert rep_corr_uni.checks["readback"]["ok"] is True
    assert rep_corr_uni.summary["requires"] == ["corr-c2"]
    assert "corr-c2" in rep_corr_uni.to_text()
    with GgufInput(out_corr_uni) as gi:
        assert gi.kv_value("tritspeed.requires") == ["corr-c2"]
        assert gi.kv_value("tritspeed.corr_basis") == "unrotated"
        assert abs(float(gi.kv_value("tritspeed.corr_scale")) - 0.5) < 1e-6
        assert gi.tensor_map["blk.0.ffn_gate_up_exps.corr_a"].ggml_type == GGML_TYPE_Q1_0
        assert gi.tensor_map["blk.0.ffn_gate_up_exps.corr_b"].ggml_type == GGML_TYPE_F16

    pf_corr_sg = td / "c53_corr_sg.tsplanes.safetensors"
    write_plane_file(
        pf_corr_sg,
        PlaneFileHeader(
            rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity"),
            corr={"basis": "unrotated", "binary": True, "scale": 0.5},
        ),
        weights,
        extra_tensors={
            "blk.0.ffn_gate_up_exps.corr_a": corr_a_opp,
            "blk.0.ffn_gate_up_exps.corr_b": corr_b,
            "blk.0.ffn_exp_corr_map": corr_map,
        },
    )
    out_corr_sg = td / "c53_corr_sg_out.gguf"
    rep_corr_sg = pack_model(
        body, out_corr_sg, planes_path=pf_corr_sg, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
    )
    assert rep_corr_sg.checks["readback"]["ok"] is True
    with GgufInput(out_corr_sg) as gi:
        assert gi.kv_value("tritspeed.requires") == ["corr-c2"]
        assert gi.kv_value("tritspeed.corr_basis") == "rotated"
        assert gi.tensor_map["blk.0.ffn_gate_up_exps.corr_a"].ggml_type == GGML_TYPE_Q1_0
        assert gi.tensor_map["blk.0.ffn_gate_up_exps.corr_b"].ggml_type == GGML_TYPE_F16
    print("    PASS: §5.3 PR #54 peel + extra Q1_0 corr w/ float64 basis fold (uniform->unrot & sg->rot) & §5.4 router")


def _build_qwen4_gdn_v_grouped_copy(unrot_path: Path, grouped_rot_path: Path) -> None:
    """Fold blk.1.ssm_out.weight in HF grouped V-head order with H128 and set prism.hadamard.gdn_v_grouped=true.

    In tiny qwen4exp: num_k_heads=2, num_v_heads=4 (num_v_per_k=2), head_v_dim=64 (value_dim=256).
    The unrotated GGUF stores ssm_out columns in llama.cpp tiled order [G0_v0, G1_v0, G0_v1, G1_v1].
    Permuting columns back to grouped order [G0_v0, G0_v1, G1_v0, G1_v1] and applying H128 gives the exact
    `prism.hadamard.gdn_v_grouped=true` weight that llama.cpp runtime expects!
    """
    nk, nvk, hv = 2, 2, 64
    # Tiled index for each grouped slot (k, vp) is (vp * nk + k)
    tiled_to_grouped = np.arange(nk * nvk * hv).reshape(nvk, nk, hv).transpose(1, 0, 2).reshape(-1)
    with GgufInput(unrot_path) as gi:
        specs = []
        for te in gi.tensors:
            arr = np.array(gi.tensor_u8_view(te.name).view("<f4").reshape(te.shape_c), copy=True)
            if te.name == "blk.1.ssm_out.weight":
                arr_grouped = arr[:, tiled_to_grouped]
                arr = apply_hadamard_last_axis(arr_grouped.astype(np.float64), 128).astype("<f4")
            specs.append(_spec_f32(te.name, arr))
        kvs = list(gi.kvs) + [
            GgufKV("prism.hadamard.version", 1, int(GGUFValueType.UINT32)),
            GgufKV("prism.hadamard.block_size", 128, int(GGUFValueType.UINT32)),
            GgufKV("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard", int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.axis", "input-last-dimension", int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.sign_mode", "identity", int(GGUFValueType.STRING)),
            GgufKV("prism.hadamard.gdn_v_grouped", True, int(GGUFValueType.BOOL)),
            GgufKV("prism.hadamard.weight_names", ["blk.1.ssm_out.weight"], int(GGUFValueType.ARRAY), int(GGUFValueType.STRING)),
        ]
        write_gguf_via_gguf_py(grouped_rot_path, arch="qwen4exp", kvs=kvs, tensors=specs, alignment=32)


def test_55_body_lora_and_merge(td: Path, check_bin: Path, eval_bin: Path) -> None:
    print("[4/5] Testing §5.5 `tritspeed-pack lora` (DeltaNet ssm_out head reorder + gdn_v_grouped + parity) & `--merge-lora`...")
    rng = np.random.default_rng(5501)
    D, I, E, r = 256, 256, 4, 8
    base_unrot = td / "c55_q4_base.gguf"
    build_tiny_qwen4exp_body(base_unrot, seed=5500, D=D, I=I, E=E, K=2)

    # Build a PEFT adapter targeting full-attn o_proj, shared expert gate/down, AND linear-attn out_proj (ssm_out) + in_proj_z (attn_gate)!
    # Notice: ssm_out has num_k_heads=2 != num_v_heads=4 -> modify_tensors reorders lora_A columns;
    # in_proj_z (attn_gate) has num_k_heads=2 != num_v_heads=4 -> modify_tensors reorders lora_B rows!
    peft_dir = td / "peft_q4_body"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": 16, "target_modules": ["o_proj", "out_proj", "in_proj_z", "gate_proj", "down_proj"]}),
        encoding="utf-8",
    )
    peft_tensors = {
        "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": (rng.standard_normal((r, D)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": (rng.standard_normal((D, r)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight": (rng.standard_normal((r, D)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight": (rng.standard_normal((I, r)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.1.linear_attn.out_proj.lora_A.weight": (rng.standard_normal((r, D)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.1.linear_attn.out_proj.lora_B.weight": (rng.standard_normal((D, r)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.1.linear_attn.in_proj_z.lora_A.weight": (rng.standard_normal((r, D)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.1.linear_attn.in_proj_z.lora_B.weight": (rng.standard_normal((D, r)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.1.mlp.shared_expert.down_proj.lora_A.weight": (rng.standard_normal((r, I)) * 0.05).astype("<f4"),
        "base_model.model.model.layers.1.mlp.shared_expert.down_proj.lora_B.weight": (rng.standard_normal((D, r)) * 0.05).astype("<f4"),
    }
    write_safetensors(peft_dir / "adapter_model.safetensors", peft_tensors)

    # 4a. Export LoRA adapter against unrotated base GGUF (per-weight f64 parity < 1e-6 AND e2e vs merged float ref!)
    adapter_f32 = td / "q4_body_lora_f32.gguf"
    rep_l = export_lora_adapter(
        peft_dir, base_unrot, adapter_f32, outtype="f32",
        eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
    )
    assert rep_l.n_weights == 5
    assert rep_l.max_weight_rel_l2_f64 < 1e-6, f"parity error {rep_l.max_weight_rel_l2_f64}"
    assert rep_l.end_to_end is not None and rep_l.end_to_end["top1_agreement"] == 1.0
    assert rep_l.end_to_end["kl_max"] < 1e-5, f"e2e KL_max={rep_l.end_to_end['kl_max']}"

    # 4b. Confirm `prism.hadamard.gdn_v_grouped=true` order on `ssm_out` (§5.5 explicit requirement!):
    #     Base ssm_out is Hadamard-folded in grouped V order, runtime permutes input for base matmul,
    #     while LoRA reads `cur` in tiled V order -> base_gdn_grouped + --lora MUST match unrotated merged float ref!
    base_gdn_grouped = td / "c55_q4_gdn_grouped.gguf"
    _build_qwen4_gdn_v_grouped_copy(base_unrot, base_gdn_grouped)
    adapter_gdn = td / "q4_body_lora_gdn.gguf"
    rep_gdn = export_lora_adapter(
        peft_dir, base_gdn_grouped, adapter_gdn, outtype="f32",
        reference_float=base_unrot, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
    )
    assert rep_gdn.max_weight_rel_l2_f64 < 1e-6
    assert rep_gdn.end_to_end is not None and rep_gdn.end_to_end["top1_agreement"] == 1.0
    assert rep_gdn.end_to_end["kl_max"] < 1e-5, f"gdn_v_grouped e2e KL_max={rep_gdn.end_to_end['kl_max']}"

    # 4c. Optional `--merge-lora` on split-gear packed model:
    #     Verify merged packed model logits match (unmerged packed model + --lora adapter)!
    pf_sg = td / "c55_sg.tsplanes.safetensors"
    write_plane_file(
        pf_sg,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        _make_qwen4_planes_dict(rng, E=E, I=I, D=D),
    )
    packed_plain = td / "c55_packed_plain.gguf"
    packed_merged = td / "c55_packed_merged.gguf"
    pack_model(
        base_unrot, packed_plain, planes_path=pf_sg, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
    )
    rep_m = pack_model(
        base_unrot, packed_merged, planes_path=pf_sg, layout="split-gear", merge_lora=peft_dir,
        check_bin=check_bin, eval_bin=eval_bin, check3_tokens=16, log=lambda *_: None,
    )
    assert rep_m.checks["readback"]["ok"] is True

    # Compare logits of (packed_plain + --lora adapter_f32) vs (packed_merged)
    prompt_file = td / "c55_prompts.nul"
    prompt_file.write_bytes(("\0".join(CHECK3_PROMPTS) + "\0").encode("utf-8"))
    b_lora, b_mrg = td / "c55_l.bin", td / "c55_m.bin"
    r1 = subprocess.run(
        [str(eval_bin), "run", "-m", str(packed_plain), "--lora", str(adapter_f32),
         "-f", str(prompt_file), "-n", "16", "-ngl", "0", "-o", str(b_lora)],
        capture_output=True, text=True, check=True,
    )
    r2 = subprocess.run(
        [str(eval_bin), "run", "-m", str(packed_merged),
         "-f", str(prompt_file), "-n", "16", "-ngl", "0", "-o", str(b_mrg)],
        capture_output=True, text=True, check=True,
    )
    nv = int(json.loads(r1.stdout)["n_vocab"])
    l1 = np.fromfile(b_lora, dtype="<f4").reshape(-1, nv)
    l2 = np.fromfile(b_mrg, dtype="<f4").reshape(-1, nv)
    top1, _, kl_max = _compute_kl_and_top1(l1, l2)
    assert top1 == 1.0 and kl_max < 1e-5, f"merge-lora vs --lora mismatch: top1={top1}, kl_max={kl_max:.3e}"

    # 4d. `--merge-lora` targeting a ternary expert tensor -> MUST REFUSE (§5.5)
    bad_peft = td / "peft_bad_expert"
    bad_peft.mkdir()
    (bad_peft / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": 16}), encoding="utf-8"
    )
    write_safetensors(
        bad_peft / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.mlp.experts.down_proj.lora_A.weight": np.zeros((E, r, I), dtype="<f4"),
            "base_model.model.model.layers.0.mlp.experts.down_proj.lora_B.weight": np.zeros((E, D, r), dtype="<f4"),
        },
    )
    try:
        pack_model(
            base_unrot, td / "c55_bad_merge.gguf", planes_path=pf_sg, layout="uniform", merge_lora=bad_peft,
            check_bin=check_bin, eval_bin=eval_bin, run_check3=False, log=lambda *_: None,
        )
        raise AssertionError("expected refusal when --merge-lora targets ternary expert")
    except SystemExit as exc:
        assert "REFUSE" in str(exc) and "ternary" in str(exc)
    print("    PASS: §5.5 tritspeed-pack lora (ssm_out/attn_gate reorder, gdn_v_grouped=true, f64 <1e-6, e2e KL<1e-5) & --merge-lora")


def test_55_router_lora_on_split_gear(td: Path, eval_bin: Path, check_bin: Path) -> None:
    print("[5/5] Testing §5.4 router LoRA on split-gear (`build_ts_moe` router runs through `build_lora_mm`)...")
    rng = np.random.default_rng(5601)
    D, I, E, r = 256, 256, 4, 2
    base_unrot = td / "c56_base.gguf"
    build_tiny_qwen4exp_body(base_unrot, seed=5600, D=D, I=I, E=E, K=2)
    pf_sg = td / "c56_sg.tsplanes.safetensors"
    write_plane_file(
        pf_sg,
        PlaneFileHeader(rotation=RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")),
        _make_qwen4_planes_dict(rng, E=E, I=I, D=D),
    )
    packed_sg = td / "c56_sg.gguf"
    pack_model(
        base_unrot, packed_sg, planes_path=pf_sg, layout="split-gear",
        check_bin=check_bin, eval_bin=eval_bin, check3_tokens=8, log=lambda *_: None,
    )

    peft_router = td / "peft_router"
    peft_router.mkdir()
    (peft_router / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": r, "lora_alpha": 4}), encoding="utf-8"
    )
    write_safetensors(
        peft_router / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.mlp.gate.lora_A.weight": (rng.standard_normal((r, D)) * 0.05).astype("<f4"),
            "base_model.model.model.layers.0.mlp.gate.lora_B.weight": (rng.standard_normal((E, r)) * 0.05).astype("<f4"),
        },
    )
    router_adapter = td / "c56_router_lora.gguf"
    rep = export_lora_adapter(
        peft_router, packed_sg, router_adapter, outtype="f32",
        eval_bin=eval_bin, check3_tokens=8, log=lambda *_: None,
    )
    assert rep.max_weight_rel_l2_f64 < 1e-6
    assert rep.end_to_end is not None and rep.end_to_end["ok"] is True
    print("    PASS: §5.4 router LoRA works on split-gear layout without engine changes")


def _check_lora_deps() -> str | None:
    """Return a skip reason if optional §5.5 LoRA dependencies (torch + llama.cpp/conversion) are missing."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return "PyTorch (torch) not installed"
    env_src = os.environ.get("TRITSPEED_LLAMA_SRC")
    candidates = [Path(env_src)] if env_src else []
    candidates.extend([REPO_ROOT / "llama.cpp-tritspeed", REPO_ROOT / "llama.cpp"])
    if not any((c / "conversion").is_dir() for c in candidates):
        return "pinned llama.cpp/conversion not found (set TRITSPEED_LLAMA_SRC)"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="")
    args = ap.parse_args()
    if args.build_dir:
        check_bin = Path(args.build_dir) / "tritspeed" / "ts-gguf-check"
        eval_bin = Path(args.build_dir) / "tritspeed" / "ts-pack-eval"
    else:
        check_bin = find_tool_binary(None, "ts-gguf-check")
        eval_bin = find_tool_binary(None, "ts-pack-eval")
    assert check_bin and check_bin.is_file() and eval_bin and eval_bin.is_file()

    lora_skip = _check_lora_deps()
    with tempfile.TemporaryDirectory(prefix="ts-part-c-") as tmp:
        td = Path(tmp)
        test_51_sink_experts(td, check_bin, eval_bin)
        test_52_pruned_experts(td, check_bin, eval_bin)
        test_53_and_54_peel_corr_and_router(td, check_bin, eval_bin)
        if lora_skip is not None:
            print(f"[4/5] SKIP: §5.5 body LoRA & --merge-lora ({lora_skip})")
            print(f"[5/5] SKIP: §5.4 router LoRA on split-gear ({lora_skip})")
        else:
            test_55_body_lora_and_merge(td, check_bin, eval_bin)
            test_55_router_lora_on_split_gear(td, eval_bin, check_bin)

    print("\nALL PART C PACKER-ONLY TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
