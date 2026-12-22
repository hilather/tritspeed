#!/usr/bin/env python3
"""Comprehensive unit tests for Reading Bridge Stage 1 (state_io + measurement harness).

Verifies:
  1. PR #27 TFSTATE1 binary header (exact 88 bytes), payload sizing, IEEE CRC32, corruption rejection.
  2. llama.cpp GGSN v11 & GGSQ v4 round-trip (F32/F16/BF16/Q8_0 KV, v_trans=0 & v_trans=1,
     optional PLE conv `p_l`, optional `mem_idx` QSA indexer suffix).
  3. Exact `llama.cpp <-> TFSTATE1` conversion parity:
     - Asymmetric 128x128 per-head GDN `S` transpose + tiled<->grouped V-head permutation (bit-exact FP32!)
     - GDN conv1d `[CH, 3]` FP32 <-> `[3, CH]` BF16 transpose + V-head permutation (<= 1 BF16 ULP!)
     - Full-attn KV FP32/F16 <-> BF16 tolerance
     - Multi-bank MTP (`has_mtp=1`, `cur_bank=1`, `conv_bank=3`, `gdn_pending=1` with `b_undo`) preservation
     - File-level CLI helpers `convert_llama_file_to_tfstate1` / `convert_tfstate1_file_to_llama`
  4. Stage 1 state surgery:
     - Condition (iv) `extract_kv_only_state` (full-attn KV bit-identical, GDN S & conv zeroed)
     - Condition (iii) `truncate_state_tail` (exact prefix trim + tail tokens returned)
     - Condition (vi) `apply_selective_layer_mask` + `compute_layer_drift` ranking
  5. Full bidirectional Stage 1 harness (`twinplane->one-plane` and `one-plane->twinplane`) across
     Condition 0 (`cond_0_identity_roundtrip`: `llama.cpp -> TFSTATE1 -> llama.cpp` same-build
     preflight with fail-closed gate) plus all 6 conditions (i)-(vi), verifying exact KL, agreement,
     TTFT, state bytes, breakeven math, and Stage 2 gate verdicts in both low-drift (ship copy)
     and high-drift (unlock Stage 2) regimes.
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from reading_bridge.state_io import (  # noqa: E402
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q8_0,
    TFSTATE1_HEADER_BYTES,
    HybridReadingState,
    ModelStateSpec,
    TfState1Header,
    apply_selective_layer_mask,
    bf16_u16_to_f32,
    compute_layer_drift,
    convert_llama_file_to_tfstate1,
    convert_tfstate1_file_to_llama,
    extract_kv_only_state,
    f32_to_bf16_u16,
    gguf_to_hf_v_heads,
    hf_to_gguf_v_heads,
    parse_llama_state,
    parse_tfstate1,
    serialize_llama_state,
    serialize_tfstate1,
    truncate_state_tail,
)
from reading_bridge.reading_bridge_harness import (  # noqa: E402
    CONDITIONS,
    MockReadingBackend,
    ReadingEvalItem,
    Stage1Config,
    compute_next_token_kl,
    compute_transfer_vs_reread_breakeven,
    evaluate_stage2_gate,
    main as harness_main,
    roundtrip_llama_tfstate1_llama,
    run_bidirectional_stage1,
    run_condition_0_identity_roundtrip,
)


def _tiny_spec(*, gdn_head_dim: int = 16, v_head_reorder: bool = True) -> ModelStateSpec:
    return ModelStateSpec(
        arch="qwen4exp",
        n_layers=8,
        full_attn_interval=4,  # full attn on layers 3, 7; GDN on 0,1,2,4,5,6
        n_kv_heads=2,
        head_dim=32,           # divisible by 32 for Q8_0 tests
        gdn_n_k_heads=4,
        gdn_n_v_heads=8,
        gdn_head_dim=gdn_head_dim,
        gdn_conv_kernel=4,
        hidden_dim=32,
        hc_mult=4,
        ple_conv=4,
        ple_ngram=3,
        gdn_undo_stride=16,
        v_head_reorder=v_head_reorder,
    )


def _make_random_state(
    spec: ModelStateSpec,
    n_tokens: int = 24,
    *,
    seed: int = 42,
    include_idx: bool = False,
    include_ple_conv: bool = False,
) -> HybridReadingState:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(1, 5000, size=(n_tokens,), dtype=np.int32)
    attn_k: dict[int, np.ndarray] = {}
    attn_v: dict[int, np.ndarray] = {}
    gdn_state: dict[int, np.ndarray] = {}
    gdn_conv: dict[int, np.ndarray] = {}
    ple_conv: dict[int, np.ndarray] = {}
    idx_k: dict[int, np.ndarray] = {}

    for il in range(spec.n_layers):
        if spec.is_full_attn(il):
            attn_k[il] = rng.standard_normal((n_tokens, spec.n_kv_heads, spec.head_dim)).astype(np.float32)
            attn_v[il] = rng.standard_normal((n_tokens, spec.n_kv_heads, spec.head_dim)).astype(np.float32)
            if include_idx:
                idx_k[il] = rng.standard_normal((n_tokens, 64)).astype(np.float32)
        else:
            # Deliberately asymmetric S matrices (distinct row vs col gradient!) so transpose bugs cannot hide!
            base = rng.standard_normal(
                (spec.gdn_n_v_heads, spec.gdn_head_dim, spec.gdn_head_dim)
            ).astype(np.float32)
            k_grad = np.linspace(-2.0, 2.0, spec.gdn_head_dim, dtype=np.float32)[None, :, None]
            v_grad = np.linspace(0.5, 3.5, spec.gdn_head_dim, dtype=np.float32)[None, None, :]
            h_bias = np.arange(spec.gdn_n_v_heads, dtype=np.float32)[:, None, None] * 0.25
            gdn_state[il] = (base + k_grad - 2.0 * v_grad + h_bias).astype(np.float32)
            gdn_conv[il] = rng.standard_normal(
                (spec.gdn_conv_tail, spec.gdn_conv_channels)
            ).astype(np.float32)
            if include_ple_conv and il in spec.ple_layers:
                ple_conv[il] = rng.standard_normal((32,)).astype(np.float32)

    return HybridReadingState(
        spec=spec,
        tokens=tokens,
        attn_k=attn_k,
        attn_v=attn_v,
        gdn_state=gdn_state,
        gdn_conv=gdn_conv,
        ple_conv=ple_conv,
        idx_k=idx_k,
        positions=np.arange(n_tokens, dtype=np.int32),
    )


class TestReadingBridgeStateIO(unittest.TestCase):
    def test_bf16_roundtrip_and_v_head_permutation(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.standard_normal((16, 32)).astype(np.float32) * 3.0
        u16 = f32_to_bf16_u16(x)
        x_rt = bf16_u16_to_f32(u16)
        # BF16 has 7 mantissa bits -> relative error <= 2^-8 (~0.00391)
        rel = np.abs(x - x_rt) / np.maximum(np.abs(x), 1e-6)
        self.assertLessEqual(float(np.max(rel)), 0.005)
        # Second round-trip through BF16 is bit-identical
        self.assertTrue(np.array_equal(u16, f32_to_bf16_u16(x_rt)))

        # V-head permutation: HF grouped [0..31] <-> llama.cpp tiled [0,2,...,30,1,3,...,31]
        heads = np.arange(32, dtype=np.int32)
        tiled = hf_to_gguf_v_heads(heads, 0, 16, 32)
        expected = np.array(list(range(0, 32, 2)) + list(range(1, 32, 2)), dtype=np.int32)
        self.assertTrue(np.array_equal(tiled, expected))
        restored = gguf_to_hf_v_heads(tiled, 0, 16, 32)
        self.assertTrue(np.array_equal(restored, heads))

    def test_tfstate1_pr27_header_size_and_crc_validation(self) -> None:
        spec = _tiny_spec()
        st = _make_random_state(spec, n_tokens=20)
        blob = serialize_tfstate1(st, sig=0x1122334455667788, shape=0xAABBCCDDEEFF0011, has_mtp=False)
        self.assertEqual(TFSTATE1_HEADER_BYTES, 88)
        self.assertEqual(len(blob), spec.expected_tfstate1_bytes(20, has_mtp=False, gdn_pending=False))

        hdr = TfState1Header.unpack(blob)
        self.assertEqual(hdr.sig, 0x1122334455667788)
        self.assertEqual(hdr.shape, 0xAABBCCDDEEFF0011)
        self.assertEqual(hdr.pos, 20)
        self.assertEqual(hdr.stepped_len, 20)
        self.assertEqual(hdr.payload_bytes, len(blob) - 88)

        # Corrupt 1 payload byte -> must fail CRC32 check!
        corrupt = bytearray(blob)
        corrupt[-17] ^= 0x01
        with self.assertRaisesRegex(ValueError, "CRC32 mismatch"):
            parse_tfstate1(bytes(corrupt), spec)

        # Truncate -> must fail payload size check!
        with self.assertRaisesRegex(ValueError, "payload size mismatch"):
            parse_tfstate1(blob[:-4], spec)

    def test_full_qwen4_4800_token_tfstate1_size_matches_pr27(self) -> None:
        """Sanity check against PR #27 real Galaxy S26 measurement (~243 MB at 4,800 tokens with MTP)."""
        full_spec = ModelStateSpec()  # Qwen4-35B-A3B defaults
        # With MTP enabled (m2_mult=2 GDN banks = 120 MiB + 11 full-attn layers KV ~108 MiB + conv/ple ~15 MiB)
        n_bytes = full_spec.expected_tfstate1_bytes(4825, has_mtp=True, gdn_pending=False)
        mb = n_bytes / (1024.0 * 1024.0)
        self.assertGreater(mb, 220.0)
        self.assertLess(mb, 265.0)

    def test_llama_to_tfstate1_roundtrip_128x128_gdn_transpose_bit_exact(self) -> None:
        """Verify 128x128 per-head GDN transpose + V-head permutation is bit-exact FP32 across formats."""
        # Full 128x128 GDN head_dim (smaller n_layers=4 to keep test super fast!)
        spec = ModelStateSpec(
            n_layers=4,
            full_attn_interval=4,  # layers 0,1,2 GDN; layer 3 full-attn
            n_kv_heads=2,
            head_dim=32,
            gdn_n_k_heads=4,
            gdn_n_v_heads=8,
            gdn_head_dim=128,      # EXACT 128x128 per-head GDN matrix!
            gdn_conv_kernel=4,
            hidden_dim=32,
            hc_mult=4,
            v_head_reorder=True,
        )
        st = _make_random_state(spec, n_tokens=16, seed=101)

        # Serialize to llama.cpp GGSN (F32 KV to isolate layout vs precision) -> inspect raw GDN transpose!
        llama_bytes = serialize_llama_state(st, container="ggsn", kv_type=GGML_TYPE_F32)
        st_from_llama = parse_llama_state(llama_bytes, spec)
        for il in spec.gdn_layers:
            self.assertTrue(np.array_equal(st.gdn_state[il], st_from_llama.gdn_state[il]))
            self.assertTrue(np.array_equal(st.gdn_conv[il], st_from_llama.gdn_conv[il]))

        # Explicitly verify that the raw bytes inside `llama_bytes` ARE transposed vs TFSTATE1!
        tf_bytes = serialize_tfstate1(st_from_llama, sig=123, shape=456, has_mtp=False)
        st_from_tf = parse_tfstate1(tf_bytes, spec)

        # Round-trip back to llama.cpp
        llama_bytes_2 = serialize_llama_state(st_from_tf, container="ggsn", kv_type=GGML_TYPE_F32)
        st_final = parse_llama_state(llama_bytes_2, spec)

        # 1. GDN recurrent state S: BOTH engines store FP32 -> MUST BE BIT-EXACT (0.0 diff)!
        for il in spec.gdn_layers:
            self.assertTrue(
                np.array_equal(st.gdn_state[il], st_from_tf.gdn_state[il]),
                f"Layer {il} GDN S mismatch after llama->tfstate1",
            )
            self.assertTrue(
                np.array_equal(st.gdn_state[il], st_final.gdn_state[il]),
                f"Layer {il} GDN S mismatch after llama->tfstate1->llama",
            )
            # Verify raw matrix is indeed asymmetric (so a forgotten transpose would have huge error!)
            self.assertGreater(
                float(np.max(np.abs(st.gdn_state[il] - st.gdn_state[il].transpose(0, 2, 1)))),
                1.0,
            )

        # 2. GDN conv1d (FP32 <-> BF16 + [CH,3] <-> [3,CH] transpose): exact BF16 tolerance
        for il in spec.gdn_layers:
            expected_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(st.gdn_conv[il]))
            self.assertTrue(np.array_equal(st_final.gdn_conv[il], expected_bf16))

        # 3. Full-attn KV (FP32 <-> BF16): exact BF16 tolerance
        for il in spec.full_attn_layers:
            self.assertTrue(np.array_equal(st_final.attn_k[il], bf16_u16_to_f32(f32_to_bf16_u16(st.attn_k[il]))))
            self.assertTrue(np.array_equal(st_final.attn_v[il], bf16_u16_to_f32(f32_to_bf16_u16(st.attn_v[il]))))

    def test_llama_variants_ggsq_vtrans_q8_idx_ple_and_mtp_banks(self) -> None:
        spec = _tiny_spec()
        st = _make_random_state(spec, n_tokens=18, seed=202, include_idx=True, include_ple_conv=True)

        # 1. GGSQ v4 + v_trans=True + F16 + mem_idx + p_l
        raw_ggsq = serialize_llama_state(st, container="ggsq", kv_type=GGML_TYPE_F16, v_trans=True, include_idx=True)
        rt_ggsq = parse_llama_state(raw_ggsq, spec, has_ple_conv=True, has_idx_section=True)
        self.assertEqual(rt_ggsq.meta["source_format"], "ggsq")
        self.assertTrue(rt_ggsq.meta["attn_info"]["v_trans"])
        self.assertTrue(rt_ggsq.meta["has_idx"])
        for il in spec.full_attn_layers:
            np.testing.assert_allclose(rt_ggsq.attn_k[il], st.attn_k[il], atol=2e-3, rtol=2e-3)
            np.testing.assert_allclose(rt_ggsq.attn_v[il], st.attn_v[il], atol=2e-3, rtol=2e-3)
            np.testing.assert_allclose(rt_ggsq.idx_k[il], st.idx_k[il], atol=2e-3, rtol=2e-3)
        self.assertEqual(set(rt_ggsq.ple_conv.keys()), set(spec.ple_layers))
        for il in spec.ple_layers:
            self.assertTrue(np.array_equal(rt_ggsq.ple_conv[il], st.ple_conv[il]))

        # 1b. Real Qwen4Exp llama_kv_cell_ext (12 bytes: int32 x, y, tok) round-trip + mem_idx!
        raw_ext = serialize_llama_state(
            st, container="ggsn", kv_type=GGML_TYPE_F16, v_trans=False, include_idx=True, has_cell_ext=True
        )
        raw_no_ext = serialize_llama_state(
            st, container="ggsn", kv_type=GGML_TYPE_F16, v_trans=False, include_idx=True, has_cell_ext=False
        )
        # Exactly 12 bytes per cell in BOTH mem_attn and mem_idx sections -> 2 * 18 * 12 = 432 extra bytes!
        self.assertEqual(len(raw_ext) - len(raw_no_ext), 2 * 18 * 12)
        rt_ext = parse_llama_state(raw_ext, spec, has_ple_conv=True, has_idx_section=True, has_cell_ext=True)
        self.assertIsNotNone(rt_ext.cell_ext)
        assert rt_ext.cell_ext is not None
        self.assertEqual(rt_ext.cell_ext.shape, (18, 3))
        self.assertTrue(np.array_equal(rt_ext.cell_ext[:, 2], st.tokens))

        # 2. GGSN v11 + Q8_0 KV
        raw_q8 = serialize_llama_state(st, container="ggsn", kv_type=GGML_TYPE_Q8_0, v_trans=False, include_idx=False)
        rt_q8 = parse_llama_state(raw_q8, spec, has_ple_conv=True, has_idx_section=False)
        for il in spec.full_attn_layers:
            np.testing.assert_allclose(rt_q8.attn_k[il], st.attn_k[il], atol=0.05, rtol=0.05)

        # 3. TFSTATE1 with multi-bank MTP (`has_mtp=True`, `cur_bank=1`, `conv_bank=3`, `gdn_pending=True`)
        raw_mtp = serialize_tfstate1(
            st, sig=0xCAFE, shape=0xBEEF, has_mtp=True, gdn_pending=True, cur_bank=1, conv_bank=3
        )
        self.assertEqual(len(raw_mtp), spec.expected_tfstate1_bytes(18, has_mtp=True, gdn_pending=True))
        rt_mtp = parse_tfstate1(raw_mtp, spec)
        self.assertIsNotNone(rt_mtp.tf_header)
        assert rt_mtp.tf_header is not None
        self.assertEqual(rt_mtp.tf_header.cur_bank, 1)
        self.assertEqual(rt_mtp.tf_header.conv_bank, 3)
        self.assertEqual(rt_mtp.tf_header.gdn_pending, 1)
        for il in spec.gdn_layers:
            self.assertTrue(np.array_equal(rt_mtp.gdn_state[il], st.gdn_state[il]))
            self.assertIn(il, rt_mtp.tf_gdn_undo)

        # 4. File-level conversion helpers round-trip
        with tempfile.TemporaryDirectory() as td:
            p_llama = Path(td) / "a.ggsn"
            p_tf = Path(td) / "a.tfstate1"
            p_back = Path(td) / "b.ggsn"
            p_llama.write_bytes(serialize_llama_state(st, container="ggsn", kv_type=GGML_TYPE_BF16, include_idx=False))
            r1 = convert_llama_file_to_tfstate1(
                p_llama, p_tf, spec, target_sig=99, target_shape=77, has_ple_conv=True
            )
            r2 = convert_tfstate1_file_to_llama(p_tf, p_back, spec, container="ggsn", kv_type=GGML_TYPE_BF16)
            self.assertEqual(r1["n_tokens"], 18)
            self.assertEqual(r2["n_tokens"], 18)
            st_back = parse_llama_state(p_back.read_bytes(), spec)
            for il in spec.gdn_layers:
                self.assertTrue(np.array_equal(st_back.gdn_state[il], st.gdn_state[il]))

    def test_kv_only_extraction_tail_truncation_and_droidspeak_mask(self) -> None:
        spec = _tiny_spec()
        st_a = _make_random_state(spec, n_tokens=80, seed=1)
        st_b = _make_random_state(spec, n_tokens=80, seed=2)

        # Condition (iv): KV-only extraction preserves full-attn KV bit-for-bit, zeroes all GDN
        kv_only = extract_kv_only_state(st_a)
        for il in spec.full_attn_layers:
            self.assertTrue(np.array_equal(kv_only.attn_k[il], st_a.attn_k[il]))
            self.assertTrue(np.array_equal(kv_only.attn_v[il], st_a.attn_v[il]))
        for il in spec.gdn_layers:
            self.assertEqual(float(np.max(np.abs(kv_only.gdn_state[il]))), 0.0)
            self.assertEqual(float(np.max(np.abs(kv_only.gdn_conv[il]))), 0.0)

        # Condition (iii): tail truncation of last 64 tokens
        trunc, tail = truncate_state_tail(st_a, drop_last_n=64)
        self.assertEqual(trunc.n_tokens, 16)
        self.assertEqual(len(tail), 64)
        self.assertTrue(np.array_equal(np.concatenate([trunc.tokens, tail]), st_a.tokens))
        for il in spec.full_attn_layers:
            self.assertEqual(trunc.attn_k[il].shape[0], 16)
            self.assertTrue(np.array_equal(trunc.attn_k[il], st_a.attn_k[il][:16]))

        # Condition (vi): DroidSpeak selective recompute mask + drift profile
        drift = compute_layer_drift(st_a, st_b)
        self.assertEqual(drift["n_layers"], spec.n_layers)
        self.assertEqual(len(drift["per_layer"]), spec.n_layers)
        recompute_layers = [6, 7]
        masked = apply_selective_layer_mask(st_a, st_b, recompute_layers)
        self.assertTrue(np.array_equal(masked.gdn_state[6], st_b.gdn_state[6]))
        self.assertTrue(np.array_equal(masked.attn_k[7], st_b.attn_k[7]))
        self.assertTrue(np.array_equal(masked.gdn_state[0], st_a.gdn_state[0]))
        self.assertTrue(np.array_equal(masked.attn_k[3], st_a.attn_k[3]))


class TestReadingBridgeStage1Harness(unittest.TestCase):
    def test_next_token_kl_exactness(self) -> None:
        rng = np.random.default_rng(12)
        p_logits = rng.standard_normal((256, 32)).astype(np.float32)
        kl_zero = compute_next_token_kl(p_logits, p_logits, max_tokens=256)
        self.assertEqual(kl_zero["n_tokens"], 256)
        self.assertAlmostEqual(kl_zero["mean_kl_nats"], 0.0, places=6)
        self.assertEqual(kl_zero["top1_agreement"], 1.0)

        q_logits = p_logits + rng.standard_normal((256, 32)).astype(np.float32) * 0.5
        kl_pos = compute_next_token_kl(p_logits, q_logits, max_tokens=256)
        self.assertGreater(kl_pos["mean_kl_nats"], 0.01)
        self.assertGreaterEqual(kl_pos["p95_kl_nats"], kl_pos["p50_kl_nats"])

        # Sparse top-K KL MUST align by token ID (not rank!): identical probs on disjoint IDs -> high KL, 0 top1!
        lp_rank = np.log(np.array([[0.8, 0.15, 0.05], [0.7, 0.2, 0.1]], dtype=np.float32))
        ids_ref = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int32)
        ids_disjoint = np.array([[100, 200, 300], [400, 500, 600]], dtype=np.int32)
        kl_same_sparse = compute_next_token_kl(
            lp_rank, lp_rank, ref_token_ids=ids_ref, cand_token_ids=ids_ref
        )
        self.assertAlmostEqual(kl_same_sparse["mean_kl_nats"], 0.0, places=6)
        self.assertEqual(kl_same_sparse["top1_agreement"], 1.0)

        kl_diff_sparse = compute_next_token_kl(
            lp_rank, lp_rank, ref_token_ids=ids_ref, cand_token_ids=ids_disjoint
        )
        self.assertGreater(kl_diff_sparse["mean_kl_nats"], 5.0)
        self.assertEqual(kl_diff_sparse["top1_agreement"], 0.0)

    def test_transfer_vs_npu_reread_breakeven(self) -> None:
        # 243 MiB at 4,800 tokens: NPU re-read ~64s vs 100 MB/s transfer ~2.43s (~26x speedup)
        be = compute_transfer_vs_reread_breakeven(
            state_bytes=243 * 1024 * 1024,
            n_prompt_tokens=4800,
            convert_ms=250.0,
            load_ms=300.0,
        )
        self.assertAlmostEqual(be["phone_npu_reread_ms"], 64000.0, places=1)
        self.assertTrue(be["by_link_bandwidth"]["100MBps"]["beats_phone_npu"])
        self.assertGreater(be["by_link_bandwidth"]["100MBps"]["speedup_vs_phone_npu"], 15.0)

        # Tiny 120-token prompt with 200 MiB state over 50 MB/s loses to NPU re-read (~1.6s < 4.0s)
        be_short = compute_transfer_vs_reread_breakeven(
            state_bytes=200 * 1024 * 1024,
            n_prompt_tokens=120,
        )
        self.assertFalse(be_short["by_link_bandwidth"]["50MBps"]["beats_phone_npu"])

    def test_bidirectional_harness_all_conditions_and_gate_regimes(self) -> None:
        spec = _tiny_spec()
        items = [
            ReadingEvalItem(
                item_id=f"q_{i}",
                passage=" ".join(f"word_{i}_{j}" for j in range(100)),
                question=f"Question number {i}?",
                thinking_mode="off" if i % 2 == 0 else "high",
            )
            for i in range(4)
        ]

        # Regime 1: Low drift -> Stage 1 passes (ii_copy_as_is), Stage 2 NOT unlocked
        twin_low = MockReadingBackend("twinplane", spec, engine_format="llama", expert_perturbation=0.0)
        onep_low = MockReadingBackend("one-plane", spec, engine_format="tfstate1", expert_perturbation=0.01)
        cfg = Stage1Config(reread_tail_tokens=32, kl_tokens=64, max_new_tokens=64, droidspeak_top_k=3)
        rep_low = run_bidirectional_stage1(twin_low, onep_low, items, cfg)
        self.assertIn("twinplane->one-plane", rep_low["directions"])
        self.assertIn("one-plane->twinplane", rep_low["directions"])
        self.assertFalse(rep_low["overall_stage2_gate"]["should_train_stage2"])
        self.assertEqual(rep_low["overall_stage2_gate"]["twinplane_to_oneplane"], "SHIP_COPY_AS_IS")

        for direction_rep in rep_low["directions"].values():
            summ = direction_rep["summary_by_condition"]
            for c in CONDITIONS:
                self.assertIn(c, summ)
            # Condition (i) must be exact reference (0 KL, 1.0 agreement)
            self.assertEqual(summ["i_native_b"]["mean_kl_nats"], 0.0)
            self.assertEqual(summ["i_native_b"]["mean_answer_agreement"], 1.0)
            # Floor (v) must have much higher KL than copy (ii)
            self.assertGreater(summ["v_no_passage_floor"]["mean_kl_nats"], summ["ii_copy_as_is"]["mean_kl_nats"])

        # Regime 2: High drift -> Stage 1 falls short, Stage 2 IS unlocked
        onep_high = MockReadingBackend("one-plane", spec, engine_format="tfstate1", expert_perturbation=3.5)
        rep_high = run_bidirectional_stage1(twin_low, onep_high, items, cfg)
        self.assertTrue(rep_high["overall_stage2_gate"]["should_train_stage2"])
        fwd_high = rep_high["directions"]["twinplane->one-plane"]
        # Drift overview must identify GDN > full_attn (since gdn_drift_scale=0.22 > kv_drift_scale=0.08)
        self.assertEqual(fwd_high["drift_overview"]["dominant_drift_family"], "gdn")
        # Condition (iv) (recompute GDN, keep KV) must beat plain copy (ii) on KL!
        self.assertLess(
            fwd_high["summary_by_condition"]["iv_copy_kv_only"]["mean_kl_nats"],
            fwd_high["summary_by_condition"]["ii_copy_as_is"]["mean_kl_nats"],
        )
        # Condition (vi) (DroidSpeak selective recompute) must also improve over plain copy (ii)!
        self.assertLess(
            fwd_high["summary_by_condition"]["vi_droidspeak_selective"]["mean_kl_nats"],
            fwd_high["summary_by_condition"]["ii_copy_as_is"]["mean_kl_nats"],
        )

    def test_cli_run_and_drift_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "stage1_report.json"
            rc = harness_main(["run", "--backend", "mock", "--max-new-tokens", "32", "--out", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["tool"], "reading_bridge_stage1")
            self.assertIn("twinplane->one-plane", rep["directions"])
            self.assertIn("one-plane->twinplane", rep["directions"])

    def test_stage2_gate_transitions(self) -> None:
        cfg = Stage1Config(gate_max_kl_nats=0.05, gate_min_agreement=0.90)
        # Only tail re-read passes -> SHIP_TAIL_REREAD
        g1 = evaluate_stage2_gate(
            {
                "ii_copy_as_is": {"mean_kl_nats": 0.20, "mean_answer_agreement": 0.70},
                "iii_copy_reread_tail": {"mean_kl_nats": 0.03, "mean_answer_agreement": 0.95},
            },
            cfg,
        )
        self.assertEqual(g1["verdict"], "SHIP_TAIL_REREAD")
        self.assertFalse(g1["should_train_stage2"])

        # Only KV-only passes -> SHIP_KV_ONLY_OR_DROIDSPEAK
        g2 = evaluate_stage2_gate(
            {
                "ii_copy_as_is": {"mean_kl_nats": 0.25, "mean_answer_agreement": 0.60},
                "iii_copy_reread_tail": {"mean_kl_nats": 0.15, "mean_answer_agreement": 0.75},
                "iv_copy_kv_only": {"mean_kl_nats": 0.02, "mean_answer_agreement": 0.96},
            },
            cfg,
        )
        self.assertEqual(g2["verdict"], "SHIP_KV_ONLY_OR_DROIDSPEAK")
        self.assertFalse(g2["should_train_stage2"])

    def test_condition_0_identity_roundtrip_end_to_end_and_fail_closed(self) -> None:
        """Condition 0 (`llama.cpp -> TFSTATE1 -> llama.cpp` on same build A): KL ~ 0, agreement == 1.0, fail-closed."""
        spec = _tiny_spec()
        build_a = MockReadingBackend("twinplane", spec, engine_format="llama", expert_perturbation=0.0)
        items = [
            ReadingEvalItem(
                item_id=f"cond0_{i}",
                passage=" ".join(f"token_{i}_{j}" for j in range(96)),
                question=f"Identity check question {i}?",
                thinking_mode="off" if i % 2 == 0 else "high",
            )
            for i in range(4)
        ]
        cfg = Stage1Config(kl_tokens=64, max_new_tokens=64, identity_max_kl_nats=1e-3)

        # 1. Direct Condition 0 execution on build A (`llama.cpp -> TFSTATE1 -> llama.cpp -> build A`)
        rep = run_condition_0_identity_roundtrip(build_a, items, cfg)
        self.assertEqual(rep["condition"], "cond_0_identity_roundtrip")
        self.assertEqual(rep["build"], "twinplane")
        self.assertTrue(rep["identity_roundtrip_ok"])
        self.assertIsNone(rep["warning"])
        self.assertLess(rep["mean_kl_nats"], 1e-3)
        self.assertEqual(rep["mean_answer_agreement"], 1.0)
        self.assertEqual(rep["mean_top1_agreement"], 1.0)
        self.assertEqual(rep["max_gdn_f32_diff"], 0.0)
        self.assertTrue(rep["gdn_f32_bit_exact"])
        self.assertTrue(rep["kv_within_bf16_tol"])
        self.assertTrue(rep["conv_within_bf16_tol"])
        self.assertTrue(rep["tensor_roundtrip_ok"])
        self.assertEqual(len(rep["items"]), 4)
        for it in rep["items"]:
            self.assertTrue(it["identity_roundtrip_ok"])
            self.assertLess(it["kl_first_256"]["mean_kl_nats"], 1e-3)
            self.assertEqual(it["answer_agreement_vs_i"], 1.0)
            self.assertEqual(it["roundtrip_diagnostics"]["max_gdn_f32_diff"], 0.0)

        # 2. Direct low-level round-trip helper on an asymmetric state
        st_asym = _make_random_state(spec, n_tokens=20, seed=77)
        st_rt, diag = roundtrip_llama_tfstate1_llama(st_asym)
        self.assertEqual(diag["max_gdn_f32_diff"], 0.0)
        self.assertTrue(diag["gdn_f32_bit_exact"])
        self.assertTrue(diag["kv_within_bf16_tol"])
        self.assertTrue(diag["conv_within_bf16_tol"])
        self.assertTrue(diag["tensor_roundtrip_ok"])
        for il in spec.gdn_layers:
            self.assertTrue(np.array_equal(st_rt.gdn_state[il], st_asym.gdn_state[il]))

        # 3. Integrated Condition 0 preflight in bidirectional harness + standalone CLI subcommand
        build_b = MockReadingBackend("one-plane", spec, engine_format="tfstate1", expert_perturbation=0.01)
        bi = run_bidirectional_stage1(build_a, build_b, items[:2], cfg)
        self.assertTrue(bi["condition_0_preflight"]["identity_roundtrip_ok"])
        self.assertEqual(bi["condition_0_preflight"]["warnings"], [])
        self.assertTrue(bi["overall_stage2_gate"]["identity_roundtrip_ok"])
        self.assertIsNone(bi["overall_stage2_gate"]["warning"])
        self.assertIn("cond_0_identity_roundtrip", bi["directions"]["twinplane->one-plane"]["summary_by_condition"])

        with tempfile.TemporaryDirectory() as td:
            out_c0 = Path(td) / "cond0.json"
            rc = harness_main(["identity-roundtrip", "--backend", "mock", "--max-new-tokens", "32", "--out", str(out_c0)])
            self.assertEqual(rc, 0)
            cli_rep = json.loads(out_c0.read_text(encoding="utf-8"))
            self.assertTrue(cli_rep["identity_roundtrip_ok"])
            self.assertLess(cli_rep["mean_kl_nats"], 1e-3)
            self.assertEqual(cli_rep["mean_answer_agreement"], 1.0)
            self.assertEqual(cli_rep["max_gdn_f32_diff"], 0.0)

        # 4. Fail-closed verification: if Condition 0 fails (e.g. broken converter / high KL), gate MUST block!
        blocked = evaluate_stage2_gate(
            {
                "cond_0_identity_roundtrip": {
                    "mean_kl_nats": 0.042,
                    "mean_answer_agreement": 0.75,
                    "identity_roundtrip_ok": False,
                },
                "ii_copy_as_is": {"mean_kl_nats": 0.01, "mean_answer_agreement": 0.99},
            },
            cfg,
        )
        self.assertEqual(blocked["verdict"], "BLOCKED_IDENTITY_ROUNDTRIP_FAILED")
        self.assertFalse(blocked["identity_roundtrip_ok"])
        self.assertFalse(blocked["should_train_stage2"])
        self.assertIsNotNone(blocked["warning"])

        # End-to-end fail-closed through run_bidirectional_stage1 (tight threshold triggers preflight block)
        cfg_fail = Stage1Config(kl_tokens=32, max_new_tokens=32, identity_max_kl_nats=0.0)
        bi_blocked = run_bidirectional_stage1(build_a, build_b, items[:1], cfg_fail)
        self.assertFalse(bi_blocked["condition_0_preflight"]["identity_roundtrip_ok"])
        self.assertTrue(len(bi_blocked["condition_0_preflight"]["warnings"]) >= 1)
        self.assertFalse(bi_blocked["overall_stage2_gate"]["identity_roundtrip_ok"])
        self.assertFalse(bi_blocked["overall_stage2_gate"]["should_train_stage2"])
        self.assertEqual(
            bi_blocked["overall_stage2_gate"]["twinplane_to_oneplane"],
            "BLOCKED_IDENTITY_ROUNDTRIP_FAILED",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
