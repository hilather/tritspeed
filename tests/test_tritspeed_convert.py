#!/usr/bin/env python3
"""CPU-only end-to-end CI test suite for tritspeed-convert and llama-ts-capture (Part B, spec §4.6).

Tests tiny synthetic MoE models built in-test with zero downloads:
  1. llama-ts-capture standalone on qwen4exp (fused gate_up), minicpm5_moe (separate gate/up, scaled & norm weights),
     and qwen3moe (separate gate/up) — checks safetensors wire format, shapes, dtypes, finite values, routing-weight sums,
     and --tokens-file replay.
  2. tritspeed-convert end-to-end on CPU:
     - qwen4exp -> capture -> twinplane (diag_h_legacy default & full_h) -> plane file -> tritspeed-pack (split-gear & uniform, Checks 1-4)
     - minicpm5_moe (L0 dense + L1 MoE, scaled weights 2.5) -> capture -> twinplane -> split-gear
     - qwen3moe -> capture -> twinplane -> uniform (prism.hadamard)
     - Pre-captured PyTorch .pt compatibility (L00.pt with X_cal/topk_idx/topk_weights) + --work-dir resume
  3. Recipe math invariants: Bussgang gain reduces/preserves RMSE, 1p refit + drop_sum ranking, plane-2 zeroing for 1p experts.
  4. Refusal paths (missing/multiple calibration sources, bad arch, split-gear on qwen3moe, non-float source).

Usage:
  python3 -B tests/test_tritspeed_convert.py [--build-dir llama.cpp-tritspeed/build-x86-avx2]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TESTS_DIR = REPO_ROOT / "tests"
for p in (str(TOOLS_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_tritspeed_pack import (  # noqa: E402
    _add_minimal_vocab_kvs,
    _spec_f32,
    build_tiny_minicpm5_moe_pair,
    build_tiny_qwen4exp_body,
)
from ts_convert.convert import main as convert_main  # noqa: E402
from ts_convert.recipe_twinplane import (  # noqa: E402
    apply_one_plane_share,
    compute_rung1b_sensitivity_and_refit,
    convert_and_bussgang_layer,
    dequant_2p_sum,
    dequant_plane,
)
from ts_gguf.gguf_io import (  # noqa: E402
    GGUFValueType,
    GgufInput,
    GgufKV,
    write_gguf_via_gguf_py,
)
from ts_gguf.pack import find_tool_binary  # noqa: E402
from ts_gguf.planes import PlaneFile, SafetensorsReader  # noqa: E402


def _make_cal_text(path: Path, n_repeats: int = 8) -> Path:
    """Create a synthetic public ASCII calibration text file (no external downloads)."""
    base = (
        "The quick brown fox jumps over the lazy dog while computing blockwise Hadamard transforms.\n"
        "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)\n"
        "In linear algebra, an orthogonal matrix Q satisfies Q^T Q = I and preserves Euclidean norms.\n"
        "Mixture of experts models route each token to top-k specialized feed-forward networks.\n"
    )
    path.write_text(base * n_repeats, encoding="utf-8")
    return path


def build_tiny_qwen3moe_gguf(
    out_path: Path,
    seed: int = 51,
    *,
    D: int = 256,
    I: int = 256,
    E: int = 4,
    K: int = 2,
    V: int = 256,
) -> None:
    """Build a valid tiny 1-layer float qwen3moe GGUF (separate gate/up/down experts)."""
    rng = np.random.default_rng(seed)
    n_head, n_head_kv, hd = 4, 2, 64
    kvs: list[GgufKV] = [
        GgufKV("qwen3moe.context_length", 512, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.embedding_length", D, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.block_count", 1, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.expert_count", E, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.expert_used_count", K, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.expert_feed_forward_length", I, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.attention.head_count", n_head, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.attention.head_count_kv", n_head_kv, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.attention.key_length", hd, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.attention.value_length", hd, int(GGUFValueType.UINT32)),
        GgufKV("qwen3moe.attention.layer_norm_rms_epsilon", 1e-5, int(GGUFValueType.FLOAT32)),
        GgufKV("qwen3moe.rope.dimension_count", hd, int(GGUFValueType.UINT32)),
    ]
    _add_minimal_vocab_kvs(kvs, V)

    raw: dict[str, np.ndarray] = {
        "token_embd.weight": rng.standard_normal((V, D)).astype(np.float32) * 0.15,
        "output_norm.weight": np.ones((D,), dtype=np.float32),
        "output.weight": rng.standard_normal((V, D)).astype(np.float32) * 0.15,
        "blk.0.attn_norm.weight": np.ones((D,), dtype=np.float32),
        "blk.0.attn_q_norm.weight": np.ones((hd,), dtype=np.float32),
        "blk.0.attn_k_norm.weight": np.ones((hd,), dtype=np.float32),
        "blk.0.attn_q.weight": rng.standard_normal((n_head * hd, D)).astype(np.float32) * 0.08,
        "blk.0.attn_k.weight": rng.standard_normal((n_head_kv * hd, D)).astype(np.float32) * 0.08,
        "blk.0.attn_v.weight": rng.standard_normal((n_head_kv * hd, D)).astype(np.float32) * 0.08,
        "blk.0.attn_output.weight": rng.standard_normal((D, n_head * hd)).astype(np.float32) * 0.08,
        "blk.0.ffn_norm.weight": np.ones((D,), dtype=np.float32),
        "blk.0.ffn_gate_inp.weight": rng.standard_normal((E, D)).astype(np.float32) * 0.12,
        "blk.0.ffn_gate_exps.weight": rng.standard_normal((E, I, D)).astype(np.float32) * 0.08,
        "blk.0.ffn_up_exps.weight": rng.standard_normal((E, I, D)).astype(np.float32) * 0.08,
        "blk.0.ffn_down_exps.weight": rng.standard_normal((E, D, I)).astype(np.float32) * 0.08,
    }
    write_gguf_via_gguf_py(
        out_path, arch="qwen3moe", kvs=kvs, tensors=[_spec_f32(k, v) for k, v in raw.items()], alignment=32
    )


def build_tiny_minicpm5_moe_scaled(out_path: Path, scale: float = 2.5, seed: int = 37) -> None:
    """Build a tiny 2-layer minicpm5_moe GGUF (L0 dense, L1 MoE) with explicit expert_weights_scale."""
    with tempfile.TemporaryDirectory() as td:
        unrot = Path(td) / "u.gguf"
        rot = Path(td) / "r.gguf"
        build_tiny_minicpm5_moe_pair(unrot, rot, seed=seed)
        with GgufInput(unrot) as g:
            kvs = []
            for kv in g.kvs:
                if kv.key == "minicpm5_moe.expert_weights_scale":
                    kvs.append(GgufKV(kv.key, float(scale), int(GGUFValueType.FLOAT32)))
                else:
                    kvs.append(kv)
            specs = []
            for t in g.tensors:
                arr = np.array(g.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True)
                specs.append(_spec_f32(t.name, arr))
            write_gguf_via_gguf_py(out_path, arch="minicpm5_moe", kvs=kvs, tensors=specs, alignment=32)


def _check_captured_safetensors(
    path: Path, expected_n: int, expected_d: int, expected_k: int, expected_e: int, expected_w_sum: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert path.is_file(), f"missing capture file {path}"
    with SafetensorsReader(path) as r:
        assert r.metadata.get("format") == "tritspeed-capture-v1"
        x_dt, x_sh = r.get_tensor_info("X")
        i_dt, i_sh = r.get_tensor_info("topk_idx")
        w_dt, w_sh = r.get_tensor_info("topk_weights")
        assert x_dt == "BF16" and x_sh == (expected_n, expected_d), f"bad X: {x_dt}{x_sh}"
        assert i_dt == "I32" and i_sh == (expected_n, expected_k), f"bad idx: {i_dt}{i_sh}"
        assert w_dt == "F32" and w_sh == (expected_n, expected_k), f"bad w: {w_dt}{w_sh}"

        X = torch.from_numpy(np.array(r.get_tensor("X"), copy=True)).view(torch.bfloat16)
        idx = torch.from_numpy(np.array(r.get_tensor("topk_idx"), copy=True))
        w = torch.from_numpy(np.array(r.get_tensor("topk_weights"), copy=True))

    assert torch.isfinite(X.float()).all(), "X contains NaN/Inf"
    assert float(X.float().std()) > 1e-4, "X appears constant/zero"
    assert int(idx.min()) >= 0 and int(idx.max()) < expected_e, f"idx out of range [0, {expected_e})"
    assert torch.isfinite(w).all(), "topk_weights contains NaN/Inf"
    w_sums = w.sum(dim=-1)
    max_err = float((w_sums - expected_w_sum).abs().max())
    assert max_err < 1e-4, f"routing weights sum max_err={max_err} vs expected {expected_w_sum}"
    return X, idx, w


def test_capture_standalone(capture_bin: Path, tmp: Path) -> None:
    print("[1/5] Testing llama-ts-capture standalone (qwen4exp, minicpm5_moe scaled, tokens-file replay)...")
    cal_txt = _make_cal_text(tmp / "cal.txt")

    # 1a. qwen4exp (2 MoE layers, fused gate_up, normalized weights summing to 1.0)
    q4_src = tmp / "q4_cap_src.gguf"
    build_tiny_qwen4exp_body(q4_src, seed=61, D=256, I=256, E=4, K=2)
    cap_q4 = tmp / "cap_q4"
    proc = subprocess.run(
        [
            str(capture_bin),
            "-m", str(q4_src),
            "-f", str(cal_txt),
            "-o", str(cap_q4),
            "--weights-node", "ffn_moe_weights_norm",
            "--n-tokens", "96",
            "--seq-len", "48",
            "--n-batch", "24",
            "-ngl", "0",
            "-t", "2",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"llama-ts-capture failed:\n{proc.stderr}"
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["arch"] == "qwen4exp" and summary["n_tokens"] == 96 and summary["n_layers"] == 2
    assert (cap_q4 / "capture_meta.json").is_file()
    for li in (0, 1):
        _check_captured_safetensors(cap_q4 / f"L{li:02d}.safetensors", 96, 256, 2, 4, 1.0)

    # 1b. --tokens-file replay
    tok_bin = tmp / "tokens.i32"
    tok_ids = np.arange(32, 96, dtype="<i4")
    tok_bin.write_bytes(tok_ids.tobytes())
    cap_tok = tmp / "cap_q4_tok"
    proc2 = subprocess.run(
        [
            str(capture_bin),
            "-m", str(q4_src),
            "--tokens-file", str(tok_bin),
            "-o", str(cap_tok),
            "--weights-node", "ffn_moe_weights_norm",
            "--n-tokens", "64",
            "--seq-len", "32",
            "--n-batch", "16",
            "-ngl", "0",
            "-t", "2",
        ],
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 0, f"tokens-file capture failed:\n{proc2.stderr}"
    _check_captured_safetensors(cap_tok / "L00.safetensors", 64, 256, 2, 4, 1.0)
    _check_captured_safetensors(cap_tok / "L01.safetensors", 64, 256, 2, 4, 1.0)

    # 1c. minicpm5_moe with expert_weights_scale=2.5 (verifies ffn_moe_weights_scaled wins over ffn_moe_weights_norm!)
    mc_src = tmp / "mc_scaled_src.gguf"
    build_tiny_minicpm5_moe_scaled(mc_src, scale=2.5, seed=62)
    cap_mc = tmp / "cap_mc_scaled"
    proc3 = subprocess.run(
        [
            str(capture_bin),
            "-m", str(mc_src),
            "-f", str(cal_txt),
            "-o", str(cap_mc),
            "--weights-node", "ffn_moe_weights_scaled,ffn_moe_weights_norm",
            "--n-tokens", "64",
            "--seq-len", "32",
            "--n-batch", "16",
            "-ngl", "0",
            "-t", "2",
        ],
        capture_output=True,
        text=True,
    )
    assert proc3.returncode == 0, f"minicpm5_moe capture failed:\n{proc3.stderr}"
    sum_mc = json.loads(proc3.stdout.strip().splitlines()[-1])
    assert sum_mc["n_layers"] == 1 and sum_mc["weights_node"] == "ffn_moe_weights_scaled", f"bad summary: {sum_mc}"
    assert not (cap_mc / "L00.safetensors").exists(), "L0 is dense and must not be captured"
    _check_captured_safetensors(cap_mc / "L01.safetensors", 64, 256, 2, 4, 2.5)
    print("    PASS: llama-ts-capture standalone (qwen4exp, tokens-file, minicpm5_moe scaled)")


def test_qwen4exp_end_to_end(capture_bin: Path, check_bin: Path, eval_bin: Path, tmp: Path) -> None:
    print("[2/5] Testing tritspeed-convert end-to-end on tiny qwen4exp (split-gear + uniform, diag_h_legacy & full_h)...")
    cal_txt = _make_cal_text(tmp / "cal_q4.txt")
    src = tmp / "q4_src.gguf"
    build_tiny_qwen4exp_body(src, seed=71, D=256, I=256, E=4, K=2)

    # 2a. Default recipe (diag_h_legacy, h128, split-gear auto, one-plane-share=0.25 -> 1 of 4 experts 1p)
    work = tmp / "work_q4"
    planes_out = tmp / "q4.tsplanes.safetensors"
    out_sg = tmp / "q4_split_gear.gguf"
    rep_sg = tmp / "q4_sg_report.json"
    rc = convert_main([
        "--in", str(src),
        "--cal-text", str(cal_txt),
        "--work-dir", str(work),
        "--planes-out", str(planes_out),
        "--out", str(out_sg),
        "--one-plane-share", "0.25",
        "--n-tokens", "96",
        "--seq-len", "48",
        "--n-batch", "24",
        "--capture-ngl", "0",
        "--capture-threads", "2",
        "--device", "cpu",
        "--capture-bin", str(capture_bin),
        "--check-bin", str(check_bin),
        "--eval-bin", str(eval_bin),
        "--report", str(rep_sg),
    ])
    assert rc == 0 and out_sg.is_file() and planes_out.is_file()
    rep = json.loads(rep_sg.read_text())
    assert rep["layout"] == "split_gear_fused"
    assert rep["checks"]["readback"]["ok"] is True
    assert rep["checks"]["load_and_run"]["ok"] is True

    # Verify plane file header & exact 1-of-4 mixed planes
    with PlaneFile(planes_out) as pf:
        assert pf.header.rotation.mode == "hadamard"
        assert pf.header.rotation.block_in == 128 and pf.header.rotation.block_mid == 128
        assert pf.header.rotation.signs == "identity"
        assert pf.header.recipe["polish"] == "diag_h_legacy"
        for li in (0, 1):
            _, _, _, _, pl_gu = pf.load_weight(f"blk.{li}.ffn_gate_up_exps.weight")
            _, _, _, _, pl_dn = pf.load_weight(f"blk.{li}.ffn_down_exps.weight")
            assert pl_gu is not None and pl_dn is not None
            assert np.array_equal(pl_gu, pl_dn)
            assert int((pl_gu == 1).sum()) == 1 and int((pl_gu == 2).sum()) == 3

    # 2b. Reuse existing capture + --polish full_h + --one-plane-share 0.50 + --layout uniform
    out_uni = tmp / "q4_uniform_fullh.gguf"
    planes_uni = tmp / "q4_fullh.tsplanes.safetensors"
    rc2 = convert_main([
        "--in", str(src),
        "--capture-dir", str(work / "capture"),
        "--planes-out", str(planes_uni),
        "--out", str(out_uni),
        "--polish", "full_h",
        "--one-plane-share", "0.50",
        "--layout", "uniform",
        "--device", "cpu",
        "--check-bin", str(check_bin),
        "--eval-bin", str(eval_bin),
    ])
    assert rc2 == 0 and out_uni.is_file()
    with PlaneFile(planes_uni) as pf:
        assert pf.header.recipe["polish"] == "full_h"
        _, _, _, _, pl = pf.load_weight("blk.0.ffn_down_exps.weight")
        assert pl is not None and int((pl == 1).sum()) == 2 and int((pl == 2).sum()) == 2

    # 2c. Verify safe weights_only=True resume cache keyed on (src_sha256, cap_sha256)
    cache_files_before = sorted((work / "layers").glob("*.pt"))
    assert len(cache_files_before) == 2, f"expected 2 layer cache files, got {cache_files_before}"
    for cf in cache_files_before:
        obj = torch.load(cf, map_location="cpu", weights_only=True)
        assert "src_sha256" in obj and "cap_sha256" in obj

    # Re-run with SAME source + SAME capture -> must hit existing cache files (no new files created)
    planes_resume = tmp / "q4_resumed.tsplanes.safetensors"
    rc_res = convert_main([
        "--in", str(src),
        "--capture-dir", str(work / "capture"),
        "--work-dir", str(work),
        "--planes-out", str(planes_resume),
        "--planes-only",
        "--one-plane-share", "0.25",
        "--device", "cpu",
    ])
    assert rc_res == 0 and planes_resume.is_file()
    assert sorted((work / "layers").glob("*.pt")) == cache_files_before, "expected cache HIT for identical source+capture"

    # 2d. Verify PyTorch .pt capture interoperability (distinct file hash -> fresh cache entries, NOT stale reuse)
    pt_cap_dir = tmp / "pt_capture"
    pt_cap_dir.mkdir()
    for li in (0, 1):
        with SafetensorsReader(work / "capture" / f"L{li:02d}.safetensors") as r:
            X = torch.from_numpy(np.array(r.get_tensor("X"), copy=True)).view(torch.bfloat16)
            idx = torch.from_numpy(np.array(r.get_tensor("topk_idx"), copy=True))
            w = torch.from_numpy(np.array(r.get_tensor("topk_weights"), copy=True))
        torch.save({"X_cal": X, "topk_idx": idx, "topk_weights": w}, pt_cap_dir / f"L{li:02d}.pt")
    planes_pt = tmp / "q4_from_pt.tsplanes.safetensors"
    rc3 = convert_main([
        "--in", str(src),
        "--capture-dir", str(pt_cap_dir),
        "--work-dir", str(work),
        "--planes-out", str(planes_pt),
        "--planes-only",
        "--one-plane-share", "0.25",
        "--device", "cpu",
    ])
    assert rc3 == 0 and planes_pt.is_file()
    assert len(list((work / "layers").glob("*.pt"))) == 4, "expected new cache keys when capture file hash changed"
    print("    PASS: qwen4exp end-to-end (split-gear, uniform, diag_h_legacy, full_h, .pt capture, hashed weights_only cache)")


def test_minicpm5_and_qwen3moe_end_to_end(capture_bin: Path, check_bin: Path, eval_bin: Path, tmp: Path) -> None:
    print("[3/5] Testing tritspeed-convert end-to-end on minicpm5_moe (split-gear) and qwen3moe (uniform)...")
    cal_txt = _make_cal_text(tmp / "cal_other.txt")

    # 3a. minicpm5_moe (separate gate/up, L0 dense + L1 MoE, scaled weights 2.5 -> auto split-gear)
    mc_src = tmp / "mc_src.gguf"
    build_tiny_minicpm5_moe_scaled(mc_src, scale=2.5, seed=81)
    mc_out = tmp / "mc_split_gear.gguf"
    mc_rep = tmp / "mc_report.json"
    rc_mc = convert_main([
        "--in", str(mc_src),
        "--cal-text", str(cal_txt),
        "--out", str(mc_out),
        "--one-plane-share", "0.25",
        "--n-tokens", "64",
        "--seq-len", "32",
        "--n-batch", "16",
        "--capture-ngl", "0",
        "--capture-threads", "2",
        "--device", "cpu",
        "--capture-bin", str(capture_bin),
        "--check-bin", str(check_bin),
        "--eval-bin", str(eval_bin),
        "--report", str(mc_rep),
    ])
    assert rc_mc == 0 and mc_out.is_file()
    rep = json.loads(mc_rep.read_text())
    assert rep["layout"] == "split_gear_fused"
    assert rep["checks"]["readback"]["ok"] is True
    assert rep["checks"]["load_and_run"]["ok"] is True

    # 3b. qwen3moe (separate gate/up -> auto uniform with prism.hadamard)
    q3_src = tmp / "q3_src.gguf"
    build_tiny_qwen3moe_gguf(q3_src, seed=82, D=256, I=256, E=4, K=2)
    q3_out = tmp / "q3_uniform.gguf"
    q3_rep = tmp / "q3_report.json"
    rc_q3 = convert_main([
        "--in", str(q3_src),
        "--cal-text", str(cal_txt),
        "--out", str(q3_out),
        "--one-plane-share", "0.25",
        "--n-tokens", "64",
        "--seq-len", "32",
        "--n-batch", "16",
        "--capture-ngl", "0",
        "--capture-threads", "2",
        "--device", "cpu",
        "--capture-bin", str(capture_bin),
        "--check-bin", str(check_bin),
        "--eval-bin", str(eval_bin),
        "--report", str(q3_rep),
    ])
    assert rc_q3 == 0 and q3_out.is_file()
    rep3 = json.loads(q3_rep.read_text())
    assert rep3["layout"] == "uniform"
    assert rep3["rotation"]["mechanism"] == "prism.hadamard"
    assert rep3["rotation"]["block_size"] == 128
    assert rep3["checks"]["readback"]["ok"] is True
    assert rep3["checks"]["load_and_run"]["ok"] is True
    print("    PASS: minicpm5_moe (split-gear) and qwen3moe (uniform + prism.hadamard)")


def test_recipe_math_invariants_and_parity() -> None:
    print("[4/5] Testing twinplane recipe math invariants (and optional parity vs research qwen4_convert.py)...")
    torch.manual_seed(1234)
    E, I, D, N, K = 16, 256, 256, 96, 4
    Wg = (torch.randn(E, I, D) * 0.04).to(torch.bfloat16)
    Wu = (torch.randn(E, I, D) * 0.04).to(torch.bfloat16)
    Wd = (torch.randn(E, D, I) * 0.04).to(torch.bfloat16)
    X = torch.randn(N, D).to(torch.bfloat16)
    logits = torch.randn(N, E)
    topv, topk_idx = torch.topk(torch.softmax(logits, dim=-1), K, dim=-1)
    topk_w = topv / topv.sum(dim=-1, keepdim=True)

    for polish in ("diag_h_legacy", "full_h"):
        ld = convert_and_bussgang_layer(Wg, Wu, Wd, X, topk_idx, topk_w, polish=polish, chunk_experts=8)
        assert ld["stats"]["post_buss_rel_rmse"] <= ld["stats"]["pre_buss_rel_rmse"] + 1e-4
        assert ld["stats"]["post_buss_rel_rmse"] < 0.25, f"unexpected high RMSE: {ld['stats']}"
        r1b = compute_rung1b_sensitivity_and_refit(ld, Wg, Wu, Wd, X, topk_idx, topk_w, chunk_experts=8)
        assert (r1b["drop_sum"] >= 0).all()
        final = apply_one_plane_share(ld, r1b, 0.25)
        assert len(final["selected_1p"]) == 4
        assert int((final["planes"] == 1).sum()) == 4
        # Plane 2 must be zeroed for selected 1p experts
        for proj in ("gate", "up", "down"):
            for e in final["selected_1p"]:
                assert np.all(final["packed_p2"][proj][e] == 0x55)
                assert np.all(final["scales_p2"][proj][e] == 0.0)
        # Dequantized 2p vs 1p check
        dq_2p = dequant_2p_sum(
            torch.from_numpy(final["packed_p1"]["gate"]),
            torch.from_numpy(final["scales_p1"]["gate"]),
            torch.from_numpy(final["packed_p2"]["gate"]),
            torch.from_numpy(final["scales_p2"]["gate"]),
        )
        dq_1p = dequant_plane(
            torch.from_numpy(final["packed_p1"]["gate"]),
            torch.from_numpy(final["scales_p1"]["gate"]),
        )
        for e in final["selected_1p"]:
            assert torch.equal(dq_2p[e], dq_1p[e])
    print("    PASS: recipe math invariants (diag_h_legacy & full_h)")


def test_refusals(tmp: Path) -> None:
    print("[5/5] Testing tritspeed-convert refusal paths...")
    q3_src = tmp / "q3_refuse.gguf"
    build_tiny_qwen3moe_gguf(q3_src, seed=91, D=256, I=256, E=4, K=2)
    cal_txt = _make_cal_text(tmp / "cal_refuse.txt")

    def expect_refuse(argv: list[str], substr: str) -> None:
        try:
            convert_main(argv)
        except SystemExit as exc:
            msg = str(exc)
            assert "REFUSE" in msg and substr in msg, f"unexpected refusal message: {msg!r} (want {substr!r})"
            return
        raise AssertionError(f"expected SystemExit REFUSE for {argv}")

    # Missing calibration source
    expect_refuse(["--in", str(q3_src), "--out", str(tmp / "x.gguf")], "specify exactly one")
    # Multiple calibration sources
    expect_refuse(
        ["--in", str(q3_src), "--out", str(tmp / "x.gguf"), "--cal-text", str(cal_txt), "--capture-dir", str(tmp)],
        "specify exactly one",
    )
    # Unsupported architecture
    expect_refuse(
        ["--in", str(q3_src), "--out", str(tmp / "x.gguf"), "--cal-text", str(cal_txt), "--arch", "no_such_arch"],
        "unsupported architecture",
    )
    # split-gear requested on qwen3moe (not supported)
    expect_refuse(
        ["--in", str(q3_src), "--out", str(tmp / "x.gguf"), "--cal-text", str(cal_txt), "--layout", "split-gear"],
        "does not support --layout split-gear",
    )
    # Invalid one-plane-share
    expect_refuse(
        ["--in", str(q3_src), "--out", str(tmp / "x.gguf"), "--cal-text", str(cal_txt), "--one-plane-share", "1.5"],
        "--one-plane-share",
    )

    # Non-SwiGLU ffn_act in arch JSON -> refuse
    bad_act_json = tmp / "gelu_moe.json"
    bad_act = json.loads((REPO_ROOT / "tools" / "ts_convert" / "archs" / "qwen3moe.json").read_text())
    bad_act["ffn_act"] = "gelu"
    bad_act_json.write_text(json.dumps(bad_act))
    expect_refuse(
        ["--in", str(q3_src), "--out", str(tmp / "x.gguf"), "--cal-text", str(cal_txt), "--arch-config", str(bad_act_json)],
        "SwiGLU",
    )

    # Gate-less MoE model (missing ffn_gate_exps.weight) -> refuse
    gateless_src = tmp / "q3_gateless.gguf"
    with GgufInput(q3_src) as gi:
        specs = [
            _spec_f32(t.name, np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True))
            for t in gi.tensors if t.name != "blk.0.ffn_gate_exps.weight"
        ]
        write_gguf_via_gguf_py(gateless_src, arch="qwen3moe", kvs=gi.kvs, tensors=specs, alignment=32)
    expect_refuse(
        ["--in", str(gateless_src), "--out", str(tmp / "x.gguf"), "--cal-text", str(cal_txt)],
        "gate-less",
    )

    # nextn/MTP MoE block present -> refuse by default; succeed with --skip-nextn
    nextn_src = tmp / "q3_with_nextn.gguf"
    with GgufInput(q3_src) as gi:
        specs = [
            _spec_f32(t.name, np.array(gi.tensor_u8_view(t.name).view("<f4").reshape(t.shape_c), copy=True))
            for t in gi.tensors
        ]
        # Add an MTP block at blk.1 (>= block_count=1) with MoE experts + nextn.eh_proj
        for suf, shp in (
            ("ffn_gate_exps.weight", (4, 256, 256)),
            ("ffn_up_exps.weight", (4, 256, 256)),
            ("ffn_down_exps.weight", (4, 256, 256)),
            ("nextn.eh_proj.weight", (256, 512)),
        ):
            specs.append(_spec_f32(f"blk.1.{suf}", np.zeros(shp, dtype="<f4")))
        write_gguf_via_gguf_py(nextn_src, arch="qwen3moe", kvs=gi.kvs, tensors=specs, alignment=32)

    expect_refuse(
        ["--in", str(nextn_src), "--out", str(tmp / "x.gguf"), "--cal-text", str(cal_txt)],
        "--skip-nextn",
    )
    # With --skip-nextn + pre-captured L00, conversion succeeds and records skipped_nextn_layers=[1]
    cap_nextn = tmp / "cap_nextn"
    cap_nextn.mkdir()
    torch.save(
        {
            "X_cal": torch.randn(32, 256).to(torch.bfloat16),
            "topk_idx": torch.randint(0, 4, (32, 2), dtype=torch.int32),
            "topk_weights": torch.full((32, 2), 0.5, dtype=torch.float32),
        },
        cap_nextn / "L00.pt",
    )
    planes_nextn = tmp / "q3_nextn_skipped.tsplanes.safetensors"
    rc_nx = convert_main([
        "--in", str(nextn_src),
        "--capture-dir", str(cap_nextn),
        "--planes-out", str(planes_nextn),
        "--planes-only",
        "--skip-nextn",
        "--one-plane-share", "0.25",
        "--device", "cpu",
    ])
    assert rc_nx == 0 and planes_nextn.is_file()
    with PlaneFile(planes_nextn) as pf:
        assert pf.header.recipe["skipped_nextn_layers"] == [1]
        assert pf.header.recipe["layers"] == [0]
        assert "blk.0.ffn_down_exps.weight" in pf.weights
        assert "blk.1.ffn_down_exps.weight" not in pf.weights
    print("    PASS: all refusal paths (incl. ffn_act, gate-less, nextn default refusal + --skip-nextn)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", help="llama.cpp build dir containing tritspeed/{llama-ts-capture,ts-gguf-check,ts-pack-eval}")
    args = ap.parse_args()

    def _find(name: str) -> Path:
        if args.build_dir:
            p = Path(args.build_dir) / "tritspeed" / name
            assert p.is_file(), f"missing {p}"
            return p
        p = find_tool_binary(None, name)
        assert p is not None, f"cannot find {name}; build with tools/build-tools.sh or pass --build-dir"
        return p

    capture_bin = _find("llama-ts-capture")
    check_bin = _find("ts-gguf-check")
    eval_bin = _find("ts-pack-eval")
    print(f"Using capture={capture_bin} check={check_bin} eval={eval_bin}")

    with tempfile.TemporaryDirectory(prefix="ts-convert-test-") as td:
        tmp = Path(td)
        test_capture_standalone(capture_bin, tmp)
        test_qwen4exp_end_to_end(capture_bin, check_bin, eval_bin, tmp)
        test_minicpm5_and_qwen3moe_end_to_end(capture_bin, check_bin, eval_bin, tmp)
        test_recipe_math_invariants_and_parity()
        test_refusals(tmp)

    print("\nALL PART B TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
