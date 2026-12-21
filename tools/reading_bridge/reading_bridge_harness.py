#!/usr/bin/env python3
"""Stage 1 Reading Bridge measurement harness (no training; MIT, tritspeed).

Measures cross-build reading reuse between `twinplane` (Dell/Mac) and `one-plane` (phone)
in BOTH directions (`twinplane->one-plane`, `one-plane->twinplane`) across all 5 handoff
conditions plus the DroidSpeak selective-layer recomputation diagnostic:

  (i)   native_b            : B reads the passage natively (reference)
  (ii)  copy_as_is          : A reads -> state copied (and converted if cross-engine) into B as is
  (iii) copy_reread_tail    : Copy A->B, then B re-reads the last K tokens (default 64)
  (iv)  copy_kv_only        : Copy ONLY full-attention KV caches from A; B recomputes GDN states
  (v)   no_passage_floor    : B answers with no passage (floor)
  (vi)  droidspeak_selective: (diagnostic) Copy A->B, recompute top-K drifting layers with B

Metrics per condition:
  - Answer agreement vs condition (i) (exact normalized match + token F1; optional gold accuracy)
  - Next-token KL(native_B || condition) over the first N answer tokens (default 256) + top-1 rate
  - Per-layer KV & GDN cosine/L2 drift profiling (identifying where mismatch lives)
  - TTFT after switch (with transfer / convert / load / tail-reread breakdown)
  - Exact state bytes moved + Transfer-vs-NPU-reread breakeven analysis (Spec Risk #3)
  - Automated Stage 1 -> Stage 2 gate decision (do NOT train Stage 2 unless Stage 1 falls short)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Protocol, Sequence
import urllib.request

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from reading_bridge.state_io import (  # noqa: E402
    GGML_TYPE_F16,
    HybridReadingState,
    ModelStateSpec,
    apply_selective_layer_mask,
    compute_layer_drift,
    convert_llama_file_to_tfstate1,
    convert_tfstate1_file_to_llama,
    extract_kv_only_state,
    parse_llama_state,
    parse_tfstate1,
    serialize_llama_state,
    serialize_tfstate1,
    truncate_state_tail,
)


CONDITIONS: tuple[str, ...] = (
    "i_native_b",
    "ii_copy_as_is",
    "iii_copy_reread_tail",
    "iv_copy_kv_only",
    "v_no_passage_floor",
    "vi_droidspeak_selective",
)


# ---------------------------------------------------------------------------
# Eval item & generation result schemas
# ---------------------------------------------------------------------------


@dataclass
class ReadingEvalItem:
    item_id: str
    passage: str
    question: str
    expected_answer: str | None = None
    thinking_mode: str = "off"  # "off" or "high"


@dataclass
class GenerationResult:
    answer_text: str
    answer_tokens: list[int]
    # [T, V] dense log-probabilities OR [T, K] sparse top-K log-probabilities paired with `next_token_top_ids`.
    next_token_logprobs: np.ndarray  # float32 [T, V] or [T, K]
    ttft_ms: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    next_token_top_ids: np.ndarray | None = None  # optional int32 [T, K] token IDs for sparse top-K KL alignment


# ---------------------------------------------------------------------------
# Pure metric helpers (KL, agreement, token F1, transfer vs NPU breakeven)
# ---------------------------------------------------------------------------


def normalize_answer(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def answer_exact_agreement(pred: str, ref: str) -> float:
    return 1.0 if normalize_answer(pred) == normalize_answer(ref) else 0.0


def answer_token_f1(pred: str, ref: str) -> float:
    p_toks = normalize_answer(pred).split()
    r_toks = normalize_answer(ref).split()
    if not p_toks and not r_toks:
        return 1.0
    if not p_toks or not r_toks:
        return 0.0
    p_counts: dict[str, int] = {}
    for t in p_toks:
        p_counts[t] = p_counts.get(t, 0) + 1
    common = 0
    for t in r_toks:
        if p_counts.get(t, 0) > 0:
            common += 1
            p_counts[t] -= 1
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


def compute_next_token_kl(
    ref_logprobs: np.ndarray,
    cand_logprobs: np.ndarray,
    max_tokens: int = 256,
    *,
    ref_token_ids: np.ndarray | None = None,
    cand_token_ids: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute forward KL(P_ref || P_cand) in nats over the first `max_tokens` answer positions.

    Supports both:
      - Dense aligned arrays (`ref_token_ids is None and cand_token_ids is None`): `[T, V]` log-probs.
      - Sparse top-K arrays (`ref_token_ids` and `cand_token_ids` of shape `[T, K]`): aligns distributions
        by actual token ID per step with residual tail probability mass so differing token predictions
        cannot falsely appear identical by rank!
    """
    t = min(int(ref_logprobs.shape[0]), int(cand_logprobs.shape[0]), int(max_tokens))
    if t <= 0:
        return {
            "n_tokens": 0,
            "mean_kl_nats": 0.0,
            "p50_kl_nats": 0.0,
            "p95_kl_nats": 0.0,
            "max_kl_nats": 0.0,
            "top1_agreement": 1.0,
        }

    if ref_token_ids is not None or cand_token_ids is not None:
        if ref_token_ids is None or cand_token_ids is None:
            raise ValueError("Both ref_token_ids and cand_token_ids must be provided for sparse KL")
        kl_list: list[float] = []
        top1_hits = 0
        eps = 1e-12
        for i in range(t):
            r_ids = np.asarray(ref_token_ids[i], dtype=np.int64)
            c_ids = np.asarray(cand_token_ids[i], dtype=np.int64)
            r_lp = np.asarray(ref_logprobs[i], dtype=np.float64)
            c_lp = np.asarray(cand_logprobs[i], dtype=np.float64)

            r_valid = r_ids >= 0
            c_valid = c_ids >= 0
            r_map = {int(tid): float(np.exp(lp)) for tid, lp in zip(r_ids[r_valid], r_lp[r_valid])}
            c_map = {int(tid): float(np.exp(lp)) for tid, lp in zip(c_ids[c_valid], c_lp[c_valid])}
            if not r_map or not c_map:
                kl_list.append(0.0)
                continue

            r_top1 = max(r_map.items(), key=lambda kv: kv[1])[0]
            c_top1 = max(c_map.items(), key=lambda kv: kv[1])[0]
            if r_top1 == c_top1:
                top1_hits += 1

            # Normalize probabilities cleanly while preserving residual tail mass if top-K sums < 1
            r_sum = sum(r_map.values())
            c_sum = sum(c_map.values())
            if r_sum > 1.0:
                r_map = {k: v / r_sum for k, v in r_map.items()}
                r_tail = 0.0
            else:
                r_tail = max(0.0, 1.0 - r_sum)
            if c_sum > 1.0:
                c_map = {k: v / c_sum for k, v in c_map.items()}
                c_tail = 0.0
            else:
                c_tail = max(0.0, 1.0 - c_sum)

            # Distribute cand's residual tail across unseen ref tokens (bounded away from 0 by eps)
            unseen_in_c = [tid for tid in r_map if tid not in c_map]
            c_fallback = max(eps, (c_tail / max(len(unseen_in_c) + 1, 1)) if c_tail > 0.0 else eps)
            # Re-normalize aligned distribution over union + shared tail bucket
            union_ids = sorted(set(r_map.keys()) | set(c_map.keys()))
            p_vec = np.array([r_map.get(tid, 0.0) for tid in union_ids] + [r_tail], dtype=np.float64)
            q_vec = np.array([c_map.get(tid, c_fallback) for tid in union_ids] + [max(c_tail, eps)], dtype=np.float64)
            p_vec = p_vec / max(float(p_vec.sum()), eps)
            q_vec = q_vec / max(float(q_vec.sum()), eps)
            nz = p_vec > 0.0
            kl_i = float(np.sum(p_vec[nz] * (np.log(p_vec[nz]) - np.log(np.maximum(q_vec[nz], eps)))))
            kl_list.append(max(0.0, kl_i))

        kl_arr = np.asarray(kl_list, dtype=np.float64)
        return {
            "n_tokens": t,
            "mean_kl_nats": float(np.mean(kl_arr)),
            "p50_kl_nats": float(np.percentile(kl_arr, 50)),
            "p95_kl_nats": float(np.percentile(kl_arr, 95)),
            "max_kl_nats": float(np.max(kl_arr)),
            "top1_agreement": float(top1_hits / float(t)),
        }

    p_log = np.asarray(ref_logprobs[:t], dtype=np.float64)
    q_log = np.asarray(cand_logprobs[:t], dtype=np.float64)
    # Normalize log-probs safely
    p_log = p_log - _logsumexp(p_log, axis=-1, keepdims=True)
    q_log = q_log - _logsumexp(q_log, axis=-1, keepdims=True)
    p = np.exp(p_log)
    kl_per_tok = np.sum(p * (p_log - q_log), axis=-1)
    kl_per_tok = np.maximum(kl_per_tok, 0.0)
    top1_match = np.mean(np.argmax(p_log, axis=-1) == np.argmax(q_log, axis=-1))
    return {
        "n_tokens": t,
        "mean_kl_nats": float(np.mean(kl_per_tok)),
        "p50_kl_nats": float(np.percentile(kl_per_tok, 50)),
        "p95_kl_nats": float(np.percentile(kl_per_tok, 95)),
        "max_kl_nats": float(np.max(kl_per_tok)),
        "top1_agreement": float(top1_match),
    }


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    s = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return s if keepdims else np.squeeze(s, axis=axis)


def compute_transfer_vs_reread_breakeven(
    state_bytes: int,
    n_prompt_tokens: int,
    *,
    convert_ms: float = 0.0,
    load_ms: float = 0.0,
    npu_prefill_tps: float = 75.0,
    gpu_prefill_tps: float = 35.0,
    link_speeds_mb_s: Sequence[float] = (50.0, 100.0, 300.0, 1000.0),
) -> dict[str, Any]:
    """Spec Risk #3 analysis: compare full state transfer + load time vs phone NPU/GPU re-read."""
    mb = state_bytes / (1024.0 * 1024.0)
    npu_reread_ms = (n_prompt_tokens / max(npu_prefill_tps, 1e-6)) * 1000.0
    gpu_reread_ms = (n_prompt_tokens / max(gpu_prefill_tps, 1e-6)) * 1000.0
    links: dict[str, dict[str, Any]] = {}
    for bw in link_speeds_mb_s:
        xfer_ms = (mb / max(bw, 1e-6)) * 1000.0
        total_ms = xfer_ms + convert_ms + load_ms
        links[f"{int(bw)}MBps"] = {
            "transfer_ms": round(xfer_ms, 2),
            "total_switch_ms": round(total_ms, 2),
            "speedup_vs_phone_npu": round(npu_reread_ms / max(total_ms, 1e-6), 2),
            "speedup_vs_phone_gpu": round(gpu_reread_ms / max(total_ms, 1e-6), 2),
            "beats_phone_npu": total_ms < npu_reread_ms,
        }
    return {
        "state_bytes": int(state_bytes),
        "state_mib": round(mb, 2),
        "n_prompt_tokens": int(n_prompt_tokens),
        "phone_npu_reread_ms": round(npu_reread_ms, 2),
        "phone_gpu_reread_ms": round(gpu_reread_ms, 2),
        "convert_ms": round(convert_ms, 2),
        "load_ms": round(load_ms, 2),
        "by_link_bandwidth": links,
    }


# ---------------------------------------------------------------------------
# Backend interface + real & mock implementations
# ---------------------------------------------------------------------------


class ReadingBackend(Protocol):
    name: str
    engine_format: str  # "llama" or "tfstate1"

    def tokenize(self, text: str) -> list[int]: ...
    def prefill_and_save_state(self, tokens: Sequence[int]) -> tuple[HybridReadingState, float]: ...
    def generate_from_state(
        self,
        state: HybridReadingState | None,
        question: str,
        *,
        thinking_mode: str,
        max_new_tokens: int,
        reread_tail_tokens: Sequence[int] | None = None,
        recompute_gdn_from_tokens: Sequence[int] | None = None,
        teacher_tokens: Sequence[int] | None = None,
    ) -> GenerationResult: ...


class MockReadingBackend:
    """Deterministic, zero-weight synthetic backend modeling twinplane vs pruned one-plane drift.

    Models realistic Qwen4-35B-A3B hybrid behavior:
      - Shared attention/body with build-specific expert perturbations that grow smoothly in later
        layers (matching Spec Risk #2: pruned phone build diverges most in later layers).
      - GDN recurrent states accumulate token-by-token perturbation slightly faster than full-attn KV
        when `gdn_drift_scale > kv_drift_scale`, letting tests verify condition (iv) and DroidSpeak (vi).
      - Teacher-forced next-token logprobs over `V=64` vocab allow exact, deterministic KL(native_B || cond).
    """

    def __init__(
        self,
        name: str,
        spec: ModelStateSpec,
        *,
        engine_format: str = "llama",
        expert_perturbation: float = 0.0,
        kv_drift_scale: float = 0.08,
        gdn_drift_scale: float = 0.22,
        vocab_size: int = 64,
        seed: int = 1234,
    ) -> None:
        self.name = name
        self.spec = spec
        self.engine_format = engine_format
        self.expert_perturbation = float(expert_perturbation)
        self.kv_drift_scale = float(kv_drift_scale)
        self.gdn_drift_scale = float(gdn_drift_scale)
        self.vocab_size = int(vocab_size)
        self.seed = int(seed)
        # Shared body projection for synthetic logits
        body_rng = np.random.default_rng(seed)
        self._vocab_proj = body_rng.standard_normal((spec.n_layers, vocab_size)).astype(np.float32) * 0.6

    def tokenize(self, text: str) -> list[int]:
        words = re.findall(r"\S+", text)
        out: list[int] = []
        for w in words:
            h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
            out.append(1 + (h % 32000))
        return out or [1]

    def _layer_seed(self, tokens: Sequence[int], layer: int, salt: str) -> int:
        h = hashlib.blake2b(digest_size=8)
        h.update(f"{self.seed}:{layer}:{salt}:".encode("utf-8"))
        h.update(np.asarray(tokens, dtype=np.int32).tobytes())
        return int.from_bytes(h.digest(), "little")

    def _layer_depth_factor(self, layer: int) -> float:
        # Later layers drift more (Spec Risk #2)
        return 0.25 + 1.75 * ((layer + 1) / float(self.spec.n_layers))

    def _build_layer_tensors(
        self, tokens: Sequence[int], il: int
    ) -> tuple[np.ndarray, np.ndarray]:
        n_tok = len(tokens)
        depth = self._layer_depth_factor(il)
        base_rng = np.random.default_rng(self._layer_seed(tokens, il, "base"))
        pert_rng = np.random.default_rng(self._layer_seed(tokens, il, "pert"))
        if self.spec.is_full_attn(il):
            k_base = base_rng.standard_normal((n_tok, self.spec.n_kv_heads, self.spec.head_dim)).astype(np.float32)
            v_base = base_rng.standard_normal((n_tok, self.spec.n_kv_heads, self.spec.head_dim)).astype(np.float32)
            if self.expert_perturbation != 0.0:
                s = self.expert_perturbation * self.kv_drift_scale * depth
                k_base = k_base + s * pert_rng.standard_normal(k_base.shape).astype(np.float32)
                v_base = v_base + s * pert_rng.standard_normal(v_base.shape).astype(np.float32)
            return k_base, v_base
        else:
            s_base = base_rng.standard_normal(
                (self.spec.gdn_n_v_heads, self.spec.gdn_head_dim, self.spec.gdn_head_dim)
            ).astype(np.float32)
            c_base = base_rng.standard_normal(
                (self.spec.gdn_conv_tail, self.spec.gdn_conv_channels)
            ).astype(np.float32)
            if self.expert_perturbation != 0.0:
                s = self.expert_perturbation * self.gdn_drift_scale * depth
                s_base = s_base + s * pert_rng.standard_normal(s_base.shape).astype(np.float32)
                c_base = c_base + 0.5 * s * pert_rng.standard_normal(c_base.shape).astype(np.float32)
            return s_base, c_base

    def prefill_and_save_state(self, tokens: Sequence[int]) -> tuple[HybridReadingState, float]:
        t0 = time.perf_counter()
        tok_arr = np.asarray(list(tokens), dtype=np.int32)
        attn_k: dict[int, np.ndarray] = {}
        attn_v: dict[int, np.ndarray] = {}
        gdn_state: dict[int, np.ndarray] = {}
        gdn_conv: dict[int, np.ndarray] = {}
        for il in range(self.spec.n_layers):
            a, b = self._build_layer_tensors(tok_arr, il)
            if self.spec.is_full_attn(il):
                attn_k[il] = a
                attn_v[il] = b
            else:
                gdn_state[il] = a
                gdn_conv[il] = b
        st = HybridReadingState(
            spec=self.spec,
            tokens=tok_arr,
            attn_k=attn_k,
            attn_v=attn_v,
            gdn_state=gdn_state,
            gdn_conv=gdn_conv,
            positions=np.arange(len(tok_arr), dtype=np.int32),
            meta={"backend": self.name, "engine_format": self.engine_format},
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return st, ms

    def _state_summary_vector(self, state: HybridReadingState | None) -> np.ndarray:
        vec = np.zeros(self.spec.n_layers, dtype=np.float32)
        if state is None:
            return vec
        for il in range(self.spec.n_layers):
            if self.spec.is_full_attn(il):
                k = state.attn_k.get(il)
                v = state.attn_v.get(il)
                if k is not None and k.size > 0:
                    vec[il] = float(np.mean(k) + np.mean(v)) * 2.5
            else:
                s = state.gdn_state.get(il)
                c = state.gdn_conv.get(il)
                if s is not None and s.size > 0:
                    vec[il] = float(np.mean(s) * 4.0 + np.mean(c))
        return vec

    def generate_from_state(
        self,
        state: HybridReadingState | None,
        question: str,
        *,
        thinking_mode: str,
        max_new_tokens: int,
        reread_tail_tokens: Sequence[int] | None = None,
        recompute_gdn_from_tokens: Sequence[int] | None = None,
        teacher_tokens: Sequence[int] | None = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        eff_state = None if state is None else state.clone()
        reread_ms = 0.0

        # Condition (iii): simulate B re-reading tail tokens (partially aligns late layers & conv)
        if eff_state is not None and reread_tail_tokens is not None and len(reread_tail_tokens) > 0:
            t_rr = time.perf_counter()
            full_toks = np.concatenate([eff_state.tokens, np.asarray(reread_tail_tokens, dtype=np.int32)])
            native_full, _ = self.prefill_and_save_state(full_toks)
            alpha = min(0.65, len(reread_tail_tokens) / max(float(len(full_toks)), 1.0) * 2.5)
            eff_state.tokens = full_toks
            eff_state.positions = np.arange(len(full_toks), dtype=np.int32)
            for il in range(self.spec.n_layers):
                if self.spec.is_full_attn(il):
                    # Keep copied prefix KV, append native tail KV
                    k_pref = eff_state.attn_k[il]
                    v_pref = eff_state.attn_v[il]
                    eff_state.attn_k[il] = np.concatenate(
                        [k_pref, native_full.attn_k[il][len(k_pref) :]], axis=0
                    )
                    eff_state.attn_v[il] = np.concatenate(
                        [v_pref, native_full.attn_v[il][len(v_pref) :]], axis=0
                    )
                else:
                    eff_state.gdn_state[il] = (1.0 - alpha) * eff_state.gdn_state[il] + alpha * native_full.gdn_state[il]
                    eff_state.gdn_conv[il] = native_full.gdn_conv[il]
            reread_ms = (time.perf_counter() - t_rr) * 1000.0

        # Condition (iv): B recomputes GDN states natively while keeping A's full-attn KV
        if eff_state is not None and recompute_gdn_from_tokens is not None:
            t_rr = time.perf_counter()
            native_gdn, _ = self.prefill_and_save_state(recompute_gdn_from_tokens)
            for il in self.spec.gdn_layers:
                eff_state.gdn_state[il] = native_gdn.gdn_state[il]
                eff_state.gdn_conv[il] = native_gdn.gdn_conv[il]
            reread_ms += (time.perf_counter() - t_rr) * 1000.0

        # Build deterministic next-token logprobs from state + question + thinking_mode
        q_toks = self.tokenize(question + f"::{thinking_mode}")
        q_rng = np.random.default_rng(self._layer_seed(q_toks, 999, "question"))
        base_bias = q_rng.standard_normal((max_new_tokens, self.vocab_size)).astype(np.float32) * 0.4

        if eff_state is None:
            # No-passage floor: unconditioned logits (missing passage signal)
            logits = base_bias * 0.5
        else:
            # Compare eff_state against what this backend expects natively for `eff_state.tokens`
            native_ref, _ = self.prefill_and_save_state(eff_state.tokens)
            drift_vec = np.zeros(self.spec.n_layers, dtype=np.float32)
            for il in range(self.spec.n_layers):
                if self.spec.is_full_attn(il):
                    diff_k = float(np.linalg.norm(eff_state.attn_k[il] - native_ref.attn_k[il]))
                    ref_k = max(float(np.linalg.norm(native_ref.attn_k[il])), 1e-6)
                    diff_v = float(np.linalg.norm(eff_state.attn_v[il] - native_ref.attn_v[il]))
                    ref_v = max(float(np.linalg.norm(native_ref.attn_v[il])), 1e-6)
                    drift_vec[il] = 0.5 * (diff_k / ref_k + diff_v / ref_v)
                else:
                    diff_s = float(np.linalg.norm(eff_state.gdn_state[il] - native_ref.gdn_state[il]))
                    ref_s = max(float(np.linalg.norm(native_ref.gdn_state[il])), 1e-6)
                    drift_vec[il] = diff_s / ref_s

            native_signal = self._state_summary_vector(native_ref) @ self._vocab_proj  # [V]
            # Weighted drift perturbs logits deterministically in proportion to layer mismatch
            step_ids = np.arange(max_new_tokens, dtype=np.float32)[:, None]
            decay = np.exp(-0.005 * step_ids)
            sig = np.broadcast_to(native_signal[None, :], (max_new_tokens, self.vocab_size)) * 3.5 * decay
            noise_scale = float(np.mean(drift_vec)) * (1.15 if thinking_mode == "high" else 1.0)
            err_rng = np.random.default_rng(self._layer_seed(q_toks, 777, f"{self.name}:{round(noise_scale, 5)}"))
            pert = err_rng.standard_normal((max_new_tokens, self.vocab_size)).astype(np.float32) * (noise_scale * 2.2)
            logits = base_bias + sig + pert

        logprobs = logits - _logsumexp(logits, axis=-1, keepdims=True)
        ans_toks = [int(x) for x in np.argmax(logprobs, axis=-1)]
        # Decode compact deterministic answer tokens
        vocab_words = [f"tok{i}" for i in range(self.vocab_size)]
        ans_text = " ".join(vocab_words[i] for i in ans_toks[: min(16, len(ans_toks))])
        total_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationResult(
            answer_text=ans_text,
            answer_tokens=ans_toks,
            next_token_logprobs=logprobs.astype(np.float32),
            ttft_ms=total_ms,
            timings_ms={"reread_ms": reread_ms, "decode_first_tok_ms": max(0.0, total_ms - reread_ms)},
        )


class LlamaServerBackend:
    """Live `tritspeed` (`llama-server`) backend using `/slots/0?action=save|restore` and `/completion`."""

    engine_format = "llama"

    def __init__(
        self,
        name: str,
        base_url: str,
        slot_save_dir: Path | str,
        spec: ModelStateSpec,
        *,
        slot_id: int = 0,
        n_probs: int = 64,
        timeout_s: float = 300.0,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.slot_save_dir = Path(slot_save_dir)
        self.spec = spec
        self.slot_id = int(slot_id)
        self.n_probs = int(n_probs)
        self.timeout_s = float(timeout_s)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def tokenize(self, text: str) -> list[int]:
        res = self._post_json("/tokenize", {"content": text, "add_special": False})
        return [int(t) for t in res.get("tokens", [])]

    def prefill_and_save_state(self, tokens: Sequence[int]) -> tuple[HybridReadingState, float]:
        t0 = time.perf_counter()
        self._post_json(
            "/completion",
            {
                "prompt": list(tokens),
                "n_predict": 0,
                "id_slot": self.slot_id,
                "cache_prompt": True,
                "temperature": 0.0,
            },
        )
        fname = f"rb_{self.name}_{int(time.time() * 1000)}.bin"
        self._post_json(f"/slots/{self.slot_id}?action=save", {"filename": fname})
        raw = (self.slot_save_dir / fname).read_bytes()
        st = parse_llama_state(raw, self.spec)
        return st, (time.perf_counter() - t0) * 1000.0

    def generate_from_state(
        self,
        state: HybridReadingState | None,
        question: str,
        *,
        thinking_mode: str,
        max_new_tokens: int,
        reread_tail_tokens: Sequence[int] | None = None,
        recompute_gdn_from_tokens: Sequence[int] | None = None,
        teacher_tokens: Sequence[int] | None = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        load_ms = 0.0
        if state is not None:
            t_ld = time.perf_counter()
            fname = f"rb_load_{self.name}_{int(time.time() * 1000)}.bin"
            (self.slot_save_dir / fname).write_bytes(serialize_llama_state(state, container="ggsq"))
            self._post_json(f"/slots/{self.slot_id}?action=restore", {"filename": fname})
            load_ms = (time.perf_counter() - t_ld) * 1000.0

        prompt_prefix: list[int] = []
        if reread_tail_tokens:
            prompt_prefix.extend(int(t) for t in reread_tail_tokens)
        q_toks = self.tokenize(question)
        full_prompt = prompt_prefix + q_toks
        res = self._post_json(
            "/completion",
            {
                "prompt": full_prompt,
                "n_predict": max_new_tokens,
                "id_slot": self.slot_id,
                "cache_prompt": state is not None,
                "temperature": 0.0,
                "n_probs": self.n_probs,
            },
        )
        content = str(res.get("content", ""))
        probs_raw = res.get("completion_probabilities", [])
        ans_toks: list[int] = []
        lp_rows: list[np.ndarray] = []
        id_rows: list[np.ndarray] = []
        for step in probs_raw[:max_new_tokens]:
            top = step.get("probs", [])
            if top:
                ans_toks.append(int(top[0].get("id", 0)))
                row = np.full((self.n_probs,), -20.0, dtype=np.float32)
                ids = np.full((self.n_probs,), -1, dtype=np.int32)
                for j, entry in enumerate(top[: self.n_probs]):
                    p = max(float(entry.get("prob", 1e-9)), 1e-9)
                    row[j] = math.log(p)
                    ids[j] = int(entry.get("id", -1))
                lp_rows.append(row)
                id_rows.append(ids)
        lp_arr = np.stack(lp_rows, axis=0) if lp_rows else np.zeros((0, self.n_probs), dtype=np.float32)
        id_arr = np.stack(id_rows, axis=0) if id_rows else np.zeros((0, self.n_probs), dtype=np.int32)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationResult(
            answer_text=content,
            answer_tokens=ans_toks,
            next_token_logprobs=lp_arr,
            ttft_ms=total_ms,
            timings_ms={"load_ms": load_ms, "decode_first_tok_ms": max(0.0, total_ms - load_ms)},
            next_token_top_ids=id_arr,
        )


# ---------------------------------------------------------------------------
# Stage 1 Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class Stage1Config:
    reread_tail_tokens: int = 64
    kl_tokens: int = 256
    max_new_tokens: int = 256
    droidspeak_top_k: int = 6
    conditions: tuple[str, ...] = CONDITIONS
    # Gate thresholds (Stage 1 -> Stage 2 decision)
    gate_max_kl_nats: float = 0.05
    gate_min_agreement: float = 0.90
    # Spec Risk #3 phone prefill speeds
    phone_npu_prefill_tps: float = 75.0
    phone_gpu_prefill_tps: float = 35.0


def evaluate_stage2_gate(
    summary_by_condition: dict[str, dict[str, Any]],
    cfg: Stage1Config,
) -> dict[str, Any]:
    """Decide whether Stage 1 suffices or whether Stage 2 bridge training is justified."""
    def passes(cond: str) -> bool:
        m = summary_by_condition.get(cond)
        if not m:
            return False
        return (
            float(m["mean_kl_nats"]) <= cfg.gate_max_kl_nats
            and float(m["mean_answer_agreement"]) >= cfg.gate_min_agreement
        )

    if passes("ii_copy_as_is"):
        verdict = "SHIP_COPY_AS_IS"
        should_train_stage2 = False
        reason = "Plain copy (ii) is within gate thresholds of native B (i); ship format converter + engine load without any bridge adapter."
    elif passes("iii_copy_reread_tail"):
        verdict = "SHIP_TAIL_REREAD"
        should_train_stage2 = False
        reason = f"Copy + re-read last {cfg.reread_tail_tokens} tokens (iii) closes the gap cheaply; no Stage 2 bridge needed."
    elif passes("iv_copy_kv_only") or passes("vi_droidspeak_selective"):
        verdict = "SHIP_KV_ONLY_OR_DROIDSPEAK"
        should_train_stage2 = False
        reason = "Selective recomputation ((iv) GDN recompute or (vi) DroidSpeak tail layers) closes the gap; no Stage 2 adapter required."
    else:
        verdict = "PROCEED_TO_STAGE2_BRIDGE"
        should_train_stage2 = True
        reason = "Conditions (ii)-(iv) & (vi) fall short of native B (i); Stage 2 closed-form KV/GDN bridge training is unlocked."

    return {
        "verdict": verdict,
        "should_train_stage2": should_train_stage2,
        "reason": reason,
        "thresholds": {
            "max_kl_nats": cfg.gate_max_kl_nats,
            "min_agreement": cfg.gate_min_agreement,
        },
    }


def _simulate_wire_transfer_and_convert(
    state: HybridReadingState,
    src_format: str,
    dst_format: str,
) -> tuple[HybridReadingState, int, float]:
    """Serialize `state` in `src_format`, convert to `dst_format` if cross-engine, return `(state, bytes, ms)`."""
    t0 = time.perf_counter()
    if src_format == "tfstate1":
        raw_src = serialize_tfstate1(state)
        parsed = parse_tfstate1(raw_src, state.spec)
    else:
        raw_src = serialize_llama_state(state, container="ggsn", kv_type=GGML_TYPE_F16)
        parsed = parse_llama_state(raw_src, state.spec)

    if dst_format == src_format:
        out_state = parsed
        bytes_moved = len(raw_src)
    elif dst_format == "tfstate1":
        raw_dst = serialize_tfstate1(parsed)
        out_state = parse_tfstate1(raw_dst, state.spec)
        bytes_moved = len(raw_dst)
    else:
        raw_dst = serialize_llama_state(parsed, container="ggsn", kv_type=GGML_TYPE_F16)
        out_state = parse_llama_state(raw_dst, state.spec)
        bytes_moved = len(raw_dst)
    convert_ms = (time.perf_counter() - t0) * 1000.0
    return out_state, bytes_moved, convert_ms


def run_direction_experiment(
    source_a: ReadingBackend,
    target_b: ReadingBackend,
    items: Sequence[ReadingEvalItem],
    cfg: Stage1Config,
) -> dict[str, Any]:
    """Run all Stage 1 conditions for one direction (`source_a -> target_b`)."""
    direction = f"{source_a.name}->{target_b.name}"
    per_item_reports: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {
        c: {"kl": [], "top1": [], "agree": [], "f1": [], "ttft_ms": [], "bytes": [], "gold": []}
        for c in cfg.conditions
    }
    drift_summaries: list[dict[str, Any]] = []

    for item in items:
        passage_toks = target_b.tokenize(item.passage)
        # Prefill both A and B natively (B native is condition (i); A native feeds (ii)-(iv), (vi))
        state_b_native, b_prefill_ms = target_b.prefill_and_save_state(passage_toks)
        state_a_raw, a_prefill_ms = source_a.prefill_and_save_state(passage_toks)

        # Wire serialization + cross-engine format conversion (catches layout/BF16 effects!)
        state_a_converted, state_bytes_moved, convert_ms = _simulate_wire_transfer_and_convert(
            state_a_raw, source_a.engine_format, target_b.engine_format
        )

        # Per-layer KV & GDN drift profile (DroidSpeak diagnostic)
        drift = compute_layer_drift(state_a_converted, state_b_native)
        drift_summaries.append(drift)
        top_k_layers = drift["top_drifting_layers"][: cfg.droidspeak_top_k]

        # Condition (i): B reads natively (reference)
        ref_res = target_b.generate_from_state(
            state_b_native,
            item.question,
            thinking_mode=item.thinking_mode,
            max_new_tokens=cfg.max_new_tokens,
        )
        ref_res.ttft_ms += b_prefill_ms
        ref_res.timings_ms["prefill_ms"] = b_prefill_ms

        cond_results: dict[str, dict[str, Any]] = {}

        for cond in cfg.conditions:
            if cond == "i_native_b":
                res = ref_res
                moved_b = 0
                extra_ms = 0.0
            elif cond == "ii_copy_as_is":
                res = target_b.generate_from_state(
                    state_a_converted,
                    item.question,
                    thinking_mode=item.thinking_mode,
                    max_new_tokens=cfg.max_new_tokens,
                    teacher_tokens=ref_res.answer_tokens,
                )
                moved_b = state_bytes_moved
                extra_ms = convert_ms
            elif cond == "iii_copy_reread_tail":
                trunc_state, tail_toks = truncate_state_tail(state_a_converted, cfg.reread_tail_tokens)
                res = target_b.generate_from_state(
                    trunc_state,
                    item.question,
                    thinking_mode=item.thinking_mode,
                    max_new_tokens=cfg.max_new_tokens,
                    reread_tail_tokens=tail_toks,
                    teacher_tokens=ref_res.answer_tokens,
                )
                moved_b = state_bytes_moved
                extra_ms = convert_ms
            elif cond == "iv_copy_kv_only":
                kv_only = extract_kv_only_state(state_a_converted)
                res = target_b.generate_from_state(
                    kv_only,
                    item.question,
                    thinking_mode=item.thinking_mode,
                    max_new_tokens=cfg.max_new_tokens,
                    recompute_gdn_from_tokens=passage_toks,
                    teacher_tokens=ref_res.answer_tokens,
                )
                # Only full-attn KV bytes moved (much smaller than full hybrid state!)
                kv_bytes = sum(
                    arr.size * 2 for arr in kv_only.attn_k.values()
                ) + sum(arr.size * 2 for arr in kv_only.attn_v.values())
                moved_b = int(kv_bytes)
                extra_ms = convert_ms
            elif cond == "v_no_passage_floor":
                res = target_b.generate_from_state(
                    None,
                    item.question,
                    thinking_mode=item.thinking_mode,
                    max_new_tokens=cfg.max_new_tokens,
                    teacher_tokens=ref_res.answer_tokens,
                )
                moved_b = 0
                extra_ms = 0.0
            elif cond == "vi_droidspeak_selective":
                masked = apply_selective_layer_mask(state_a_converted, state_b_native, top_k_layers)
                res = target_b.generate_from_state(
                    masked,
                    item.question,
                    thinking_mode=item.thinking_mode,
                    max_new_tokens=cfg.max_new_tokens,
                    teacher_tokens=ref_res.answer_tokens,
                )
                moved_b = state_bytes_moved
                extra_ms = convert_ms
            else:
                raise ValueError(f"Unknown Stage 1 condition: {cond}")

            kl_stats = compute_next_token_kl(
                ref_res.next_token_logprobs,
                res.next_token_logprobs,
                max_tokens=cfg.kl_tokens,
                ref_token_ids=ref_res.next_token_top_ids,
                cand_token_ids=res.next_token_top_ids,
            )
            agree = answer_exact_agreement(res.answer_text, ref_res.answer_text)
            f1 = answer_token_f1(res.answer_text, ref_res.answer_text)
            ttft_total = res.ttft_ms + extra_ms
            gold_acc = (
                answer_exact_agreement(res.answer_text, item.expected_answer)
                if item.expected_answer is not None
                else None
            )

            agg[cond]["kl"].append(kl_stats["mean_kl_nats"])
            agg[cond]["top1"].append(kl_stats["top1_agreement"])
            agg[cond]["agree"].append(agree)
            agg[cond]["f1"].append(f1)
            agg[cond]["ttft_ms"].append(ttft_total)
            agg[cond]["bytes"].append(float(moved_b))
            if gold_acc is not None:
                agg[cond]["gold"].append(gold_acc)

            cond_results[cond] = {
                "answer_agreement_vs_i": round(agree, 4),
                "token_f1_vs_i": round(f1, 4),
                "gold_accuracy": None if gold_acc is None else round(gold_acc, 4),
                "kl_first_256": {k: round(v, 6) if isinstance(v, float) else v for k, v in kl_stats.items()},
                "ttft_ms": round(ttft_total, 3),
                "convert_ms": round(extra_ms, 3),
                "state_bytes_moved": int(moved_b),
            }

        breakeven = compute_transfer_vs_reread_breakeven(
            state_bytes_moved,
            len(passage_toks),
            convert_ms=convert_ms,
            npu_prefill_tps=cfg.phone_npu_prefill_tps,
            gpu_prefill_tps=cfg.phone_gpu_prefill_tps,
        )
        per_item_reports.append(
            {
                "item_id": item.item_id,
                "thinking_mode": item.thinking_mode,
                "n_passage_tokens": len(passage_toks),
                "source_prefill_ms": round(a_prefill_ms, 3),
                "target_prefill_ms": round(b_prefill_ms, 3),
                "droidspeak_recomputed_layers": top_k_layers,
                "layer_drift": drift,
                "transfer_vs_reread_breakeven": breakeven,
                "conditions": cond_results,
            }
        )

    summary_by_condition: dict[str, dict[str, Any]] = {}
    for cond, d in agg.items():
        summary_by_condition[cond] = {
            "n_items": len(d["kl"]),
            "mean_kl_nats": round(float(np.mean(d["kl"])) if d["kl"] else 0.0, 6),
            "mean_top1_agreement": round(float(np.mean(d["top1"])) if d["top1"] else 1.0, 4),
            "mean_answer_agreement": round(float(np.mean(d["agree"])) if d["agree"] else 1.0, 4),
            "mean_token_f1": round(float(np.mean(d["f1"])) if d["f1"] else 1.0, 4),
            "mean_gold_accuracy": round(float(np.mean(d["gold"])), 4) if d["gold"] else None,
            "mean_ttft_ms": round(float(np.mean(d["ttft_ms"])) if d["ttft_ms"] else 0.0, 3),
            "mean_state_bytes_moved": int(round(float(np.mean(d["bytes"])))) if d["bytes"] else 0,
        }

    # Aggregate per-layer drift across all items
    mean_full_drift = float(np.mean([d["mean_full_attn_rel_l2"] for d in drift_summaries])) if drift_summaries else 0.0
    mean_gdn_drift = float(np.mean([d["mean_gdn_rel_l2"] for d in drift_summaries])) if drift_summaries else 0.0
    gate = evaluate_stage2_gate(summary_by_condition, cfg)

    return {
        "direction": direction,
        "source_build": source_a.name,
        "source_format": source_a.engine_format,
        "target_build": target_b.name,
        "target_format": target_b.engine_format,
        "n_items": len(items),
        "summary_by_condition": summary_by_condition,
        "drift_overview": {
            "mean_full_attn_rel_l2": round(mean_full_drift, 6),
            "mean_gdn_rel_l2": round(mean_gdn_drift, 6),
            "dominant_drift_family": "gdn" if mean_gdn_drift >= mean_full_drift else "full_attn",
        },
        "stage2_gate": gate,
        "items": per_item_reports,
    }


def run_bidirectional_stage1(
    twinplane_backend: ReadingBackend,
    oneplane_backend: ReadingBackend,
    items: Sequence[ReadingEvalItem],
    cfg: Stage1Config | None = None,
) -> dict[str, Any]:
    """Run Stage 1 in BOTH directions (`twinplane->one-plane` and `one-plane->twinplane`)."""
    cfg = cfg or Stage1Config()
    fwd = run_direction_experiment(twinplane_backend, oneplane_backend, items, cfg)
    rev = run_direction_experiment(oneplane_backend, twinplane_backend, items, cfg)
    any_stage2 = bool(fwd["stage2_gate"]["should_train_stage2"] or rev["stage2_gate"]["should_train_stage2"])
    return {
        "tool": "reading_bridge_stage1",
        "config": {
            "reread_tail_tokens": cfg.reread_tail_tokens,
            "kl_tokens": cfg.kl_tokens,
            "droidspeak_top_k": cfg.droidspeak_top_k,
            "gate_max_kl_nats": cfg.gate_max_kl_nats,
            "gate_min_agreement": cfg.gate_min_agreement,
        },
        "directions": {
            fwd["direction"]: fwd,
            rev["direction"]: rev,
        },
        "overall_stage2_gate": {
            "should_train_stage2": any_stage2,
            "twinplane_to_oneplane": fwd["stage2_gate"]["verdict"],
            "oneplane_to_twinplane": rev["stage2_gate"]["verdict"],
        },
    }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def _load_eval_items(path: Path | None) -> list[ReadingEvalItem]:
    if path is None:
        # Built-in public synthetic sanity items (never private eval text!)
        return [
            ReadingEvalItem(
                item_id="public_synth_off_0",
                passage=" ".join(f"alpha_{i} beta_{i % 17} gamma_{i % 7}" for i in range(120)),
                question="What is the pattern of alpha and gamma?",
                thinking_mode="off",
            ),
            ReadingEvalItem(
                item_id="public_synth_high_1",
                passage=" ".join(f"delta_{i} epsilon_{i % 13} zeta_{i % 5}" for i in range(120)),
                question="Summarize the repeating sequence of delta and zeta.",
                thinking_mode="high",
            ),
        ]
    items: list[ReadingEvalItem] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(
                ReadingEvalItem(
                    item_id=str(obj.get("item_id", f"item_{idx}")),
                    passage=str(obj["passage"]),
                    question=str(obj["question"]),
                    expected_answer=obj.get("expected_answer"),
                    thinking_mode=str(obj.get("thinking_mode", "off")),
                )
            )
    return items


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reading Bridge Stage 1 harness & state converter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run Stage 1 bidirectional measurement harness")
    p_run.add_argument("--backend", choices=("mock", "llama-server"), default="mock")
    p_run.add_argument("--items-jsonl", type=Path, default=None, help="JSONL with passage/question/thinking_mode")
    p_run.add_argument("--twinplane-url", default="http://127.0.0.1:8081")
    p_run.add_argument("--oneplane-url", default="http://127.0.0.1:8082")
    p_run.add_argument("--slot-save-dir", type=Path, default=Path(tempfile.gettempdir()))
    p_run.add_argument("--reread-tail", type=int, default=64)
    p_run.add_argument("--kl-tokens", type=int, default=256)
    p_run.add_argument("--max-new-tokens", type=int, default=64)
    p_run.add_argument("--droidspeak-top-k", type=int, default=6)
    p_run.add_argument("--mock-perturbation", type=float, default=0.35)
    p_run.add_argument("--out", type=Path, default=None, help="Output JSON report path")

    p_conv = sub.add_parser("convert", help="Convert between llama.cpp state and Android TFSTATE1")
    p_conv.add_argument("--direction", choices=("llama-to-tfstate1", "tfstate1-to-llama"), required=True)
    p_conv.add_argument("--src", type=Path, required=True)
    p_conv.add_argument("--dst", type=Path, required=True)
    p_conv.add_argument("--target-sig", type=lambda x: int(x, 0), default=0)
    p_conv.add_argument("--target-shape", type=lambda x: int(x, 0), default=0)
    p_conv.add_argument("--has-mtp", action="store_true")
    p_conv.add_argument("--has-ple-conv", action="store_true")
    p_conv.add_argument("--has-cell-ext", action="store_true")
    p_conv.add_argument("--container", choices=("ggsn", "ggsq"), default="ggsn")

    p_drift = sub.add_parser("profile-drift", help="Compute per-layer KV & GDN drift between two saved state files")
    p_drift.add_argument("--state-a", type=Path, required=True)
    p_drift.add_argument("--format-a", choices=("llama", "tfstate1"), default="llama")
    p_drift.add_argument("--state-b", type=Path, required=True)
    p_drift.add_argument("--format-b", choices=("llama", "tfstate1"), default="llama")
    p_drift.add_argument("--out", type=Path, default=None)

    args = ap.parse_args(argv)

    if args.cmd == "convert":
        spec = ModelStateSpec()
        if args.direction == "llama-to-tfstate1":
            rep = convert_llama_file_to_tfstate1(
                args.src,
                args.dst,
                spec,
                target_sig=args.target_sig,
                target_shape=args.target_shape,
                has_mtp=args.has_mtp,
                has_ple_conv=args.has_ple_conv,
                has_cell_ext=args.has_cell_ext,
            )
        else:
            rep = convert_tfstate1_file_to_llama(
                args.src, args.dst, spec, container=args.container, has_cell_ext=args.has_cell_ext
            )
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "profile-drift":
        spec = ModelStateSpec()
        raw_a = args.state_a.read_bytes()
        raw_b = args.state_b.read_bytes()
        st_a = parse_tfstate1(raw_a, spec) if args.format_a == "tfstate1" else parse_llama_state(raw_a, spec)
        st_b = parse_tfstate1(raw_b, spec) if args.format_b == "tfstate1" else parse_llama_state(raw_b, spec)
        rep = compute_layer_drift(st_a, st_b)
        txt = json.dumps(rep, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0

    # cmd == "run"
    items = _load_eval_items(args.items_jsonl)
    cfg = Stage1Config(
        reread_tail_tokens=args.reread_tail,
        kl_tokens=args.kl_tokens,
        max_new_tokens=args.max_new_tokens,
        droidspeak_top_k=args.droidspeak_top_k,
    )
    if args.backend == "mock":
        spec = ModelStateSpec(
            n_layers=8,
            full_attn_interval=4,
            n_kv_heads=2,
            head_dim=16,
            gdn_n_k_heads=4,
            gdn_n_v_heads=8,
            gdn_head_dim=16,
            gdn_conv_kernel=4,
            hidden_dim=32,
            hc_mult=4,
        )
        twin = MockReadingBackend("twinplane", spec, engine_format="llama", expert_perturbation=0.0)
        onep = MockReadingBackend("one-plane", spec, engine_format="tfstate1", expert_perturbation=args.mock_perturbation)
    else:
        spec = ModelStateSpec()
        twin = LlamaServerBackend("twinplane", args.twinplane_url, args.slot_save_dir, spec)
        onep = LlamaServerBackend("one-plane", args.oneplane_url, args.slot_save_dir, spec)

    report = run_bidirectional_stage1(twin, onep, items, cfg)
    txt = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(json.dumps(report["overall_stage2_gate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
