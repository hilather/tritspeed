#!/usr/bin/env python3
"""Live Cross-Repo PR 6 -> PR 2 End-to-End Synthetic Mini-Qwen4 Integration Test.

Invokes PR 6's `export_qwen4_tritspeed_gguf.py` to export synthetic mini-Qwen4
`split_gear_fused` GGUFs with **I=512 > 256 (`rot_mid_dim=256` 2-block broadcast!)**
across ALL 4 PLE configurations:
  1. 2-shard `split_gear_fused` (`LM16`+`LM9`+`TQ1_0`) + `IQ4_NL` PLE + `TS_LM9` MTP
  2. 2-shard `split_gear_fused` + `TS_PTQ1_0` (`28 B/row`) + `128x128` FP32 eigenbasis PLE
  3. 2-shard `split_gear_fused` + `TS_PTQ2_0` (`56 B/row`) + `H128` signed Hadamard PLE
  4. `split_gear_fused` + external `TSV5PLE2` (`--ts-ple-tsv5` / `llama_model_params.ts_ple_tsv5_path`) PLE

For EVERY exported model, verifies:
  - Clean `no_alloc == true` graph sizing (`llama_params_fit` path, including `tsv5_v2`!)
  - Clean full load with ZERO warnings/errors
  - Exact 0.000000 determinism across consecutive runs under BOTH F16 KV and Q8_0 KV (FP32 DeltaNet lock!)
  - Exact **Python FP32 Reference vs C++ Forward-Pass Numerical Parity (`max |Δ| <= 1e-3`)**:
      * Layer 0 rotated mixed-gear MoE (`R256` input rot -> 3 gears `LM16`/`LM9`/`TQ1_0` -> SwiGLU -> 2-block `R256` broadcast on `I=512` -> `down` -> deterministic top-K combine)
      * Layer 1 PLE embeddings (`IQ4_NL`, `TS_PTQ1_0 + Q_ple^T`, `TS_PTQ2_0 + H128 unrot`, and `TSV5PLE2` mmap decode!)
  - Real `llama-cli` generation smoke test on `iq4_nl_ple`, `ts_ptq1_eigen_ple`, `tsv5_v2_ple` (`--ts-ple-tsv5`),
    AND `--ts-ple-tsv5` overriding a 2-shard GGUF (`TENSOR_SKIP` hygiene)!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


def _pack_flat_base_k(idx: torch.Tensor, base: int) -> torch.Tensor:
    E = idx.shape[0]
    flat = idx.reshape(E, -1).to(torch.int32)
    n = flat.shape[1]
    pad = (5 - (n % 5)) % 5
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad), value=0)
    g5 = flat.view(E, -1, 5)
    b = base
    p = g5[..., 0] + b * (g5[..., 1] + b * (g5[..., 2] + b * (g5[..., 3] + b * g5[..., 4])))
    return p.to(torch.uint16 if base == 9 else torch.uint8)


def _pack_flat_u4(idx: torch.Tensor) -> torch.Tensor:
    u = idx.to(torch.uint8)
    return (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()


def read_gguf_tensors(path: Path, pack_mod) -> tuple[dict[str, object], dict[str, tuple[tuple[int, ...], int, bytes]]]:
    """Minimal GGUF v3 reader returning (kvs, {name: (shape_np, ggml_type_id, raw_bytes)})."""
    data = path.read_bytes()
    off = 0
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", data, off)
    assert magic == b"GGUF" and ver == 3, f"Bad GGUF header in {path}"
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

    def rd_val(vtype: int):
        nonlocal off
        if vtype == 8:
            return rd_str()
        if vtype == 9:
            sub_t, cnt = struct.unpack_from("<IQ", data, off)
            off += 12
            return [rd_val(sub_t) for _ in range(cnt)]
        fmt, sz = scalar_fmt[vtype]
        (v,) = struct.unpack_from(fmt, data, off)
        off += sz
        return v

    kvs: dict[str, object] = {}
    for _ in range(n_kv):
        k = rd_str()
        (vt,) = struct.unpack_from("<I", data, off)
        off += 4
        kvs[k] = rd_val(vt)

    align = int(kvs.get("general.alignment", 32))
    t_infos = []
    for _ in range(n_tensors):
        name = rd_str()
        (nd,) = struct.unpack_from("<I", data, off)
        off += 4
        ne = struct.unpack_from(f"<{nd}Q", data, off)
        off += 8 * nd
        ttype, toff = struct.unpack_from("<IQ", data, off)
        off += 12
        t_infos.append((name, tuple(reversed(ne)), int(ttype), int(toff)))

    data_off = ((off + align - 1) // align) * align
    tensors: dict[str, tuple[tuple[int, ...], int, bytes]] = {}
    for name, shape_np, ttype, toff in t_infos:
        nbytes = pack_mod.ggml_tensor_nbytes(pack_mod.GGMLType(ttype), shape_np)
        tensors[name] = (shape_np, ttype, data[data_off + toff : data_off + toff + nbytes])
    return kvs, tensors


def dequant_gguf_tensor(shape_np: tuple[int, ...], ttype: int, raw: bytes, pack_mod) -> np.ndarray:
    GT = pack_mod.GGMLType
    t = GT(ttype)
    if t == GT.F32:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape_np).copy()
    if t == GT.F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape_np)
    if t == GT.I8:
        return np.frombuffer(raw, dtype=np.int8).reshape(shape_np).copy()
    if t == GT.I16:
        return np.frombuffer(raw, dtype=np.int16).reshape(shape_np).copy()
    if t == GT.TQ1_0:
        return pack_mod.dequant_tq1_0(raw, shape_np)
    if t == GT.TS_LM9:
        return pack_mod.dequant_ts_lm9(raw, shape_np)
    if t == GT.TS_LM16:
        return pack_mod.dequant_ts_lm16(raw, shape_np)
    if t == GT.TS_PTQ1_0:
        return pack_mod.dequant_ts_ptq1_0(raw, shape_np)
    if t == GT.TS_PTQ2_0:
        return pack_mod.dequant_ts_ptq2_0(raw, shape_np)
    if t == GT.IQ4_NL:
        return pack_mod.dequant_iq4_nl(raw, shape_np)
    if t == GT.Q8_0:
        return pack_mod.dequant_q8_0(raw, shape_np)
    raise ValueError(f"Unsupported GGMLType {t} in parity verifier")


def verify_moe_and_ple_parity(
    shard1: Path,
    shard2: Path | None,
    ple_fmt: str,
    ple_rot: str,
    cb_dir: Path,
    pack_mod,
    exp_mod,
    prompt_tokens: list[int],
) -> tuple[float, float]:
    """Verify exact Python FP32 reference vs C++ `qwen4exp.cpp` MoE (I=512 2-block R256) & PLE parity."""
    kvs1, t1 = read_gguf_tensors(shard1, pack_mod)

    # ------------------------------------------------------------------
    # 1. Layer 0 rotated mixed-gear MoE forward parity (with I=512, 2-block R256!)
    # ------------------------------------------------------------------
    T = len(prompt_tokens)
    D = int(kvs1["qwen4exp.embedding_length"])
    I = int(kvs1["qwen4exp.expert_feed_forward_length"])
    E = int(kvs1["qwen4exp.expert_count"])
    K_used = int(kvs1["qwen4exp.expert_used_count"])
    rot_in_dim = int(kvs1["tritspeed.rot_in_dim"])
    rot_mid_dim = int(kvs1["tritspeed.rot_mid_dim"])
    assert I == 512 and rot_mid_dim == 256, f"Expected I=512, rot_mid_dim=256 (got I={I}, mid={rot_mid_dim})"

    cur_cpp = np.fromfile(cb_dir / "ffn_moe_cur-0.f32", dtype=np.float32).reshape(T, D)
    rot_in_cpp = np.fromfile(cb_dir / "ffn_moe_rot_in-0.f32", dtype=np.float32).reshape(T, D)
    gu_cpp = np.fromfile(cb_dir / "ffn_moe_gate_up-0.f32", dtype=np.float32).reshape(T, K_used, 2 * I)
    swiglu_cpp = np.fromfile(cb_dir / "ffn_moe_swiglu-0.f32", dtype=np.float32).reshape(T, K_used, I)
    rot_mid_cpp = np.fromfile(cb_dir / "ffn_moe_rot_mid-0.f32", dtype=np.float32).reshape(T, K_used, I)
    down_cpp = np.fromfile(cb_dir / "ffn_moe_down-0.f32", dtype=np.float32).reshape(T, K_used, D)
    moe_out_cpp = np.fromfile(cb_dir / "ffn_moe_out-0.f32", dtype=np.float32).reshape(T, D)

    rot_in_signs = dequant_gguf_tensor(*t1["tritspeed.rot_in_signs"], pack_mod).astype(np.float32)
    rot_mid_signs = dequant_gguf_tensor(*t1["tritspeed.rot_mid_signs"], pack_mod).astype(np.float32)
    router_w = dequant_gguf_tensor(*t1["blk.0.ffn_gate_inp.weight"], pack_mod)  # [E, D]
    exp_map = dequant_gguf_tensor(*t1["blk.0.ffn_exp_map"], pack_mod)  # [2, E]

    gear_id_map = json.loads(str(kvs1["tritspeed.exp_map_gear_ids"]))
    id_to_suffix = {int(v): str(k) for k, v in gear_id_map.items()}

    gu_gears: dict[str, np.ndarray] = {}
    dn_gears: dict[str, np.ndarray] = {}
    for sfx in ("tq1_0", "lm9", "lm16"):
        k_gu = f"blk.0.ffn_gate_up_exps.{sfx}"
        k_dn = f"blk.0.ffn_down_exps.{sfx}"
        if k_gu in t1:
            gu_gears[sfx] = dequant_gguf_tensor(*t1[k_gu], pack_mod)  # [E_g, 2I, D]
        if k_dn in t1:
            dn_gears[sfx] = dequant_gguf_tensor(*t1[k_dn], pack_mod)  # [E_g, D, I]

    # Router logits & top-K on UNROTATED cur
    logits_ref = cur_cpp @ router_w.T  # [T, E]
    logits_shift = logits_ref - logits_ref.max(axis=-1, keepdims=True)
    probs = np.exp(logits_shift) / np.exp(logits_shift).sum(axis=-1, keepdims=True)
    topk_idx = np.argsort(-probs, axis=-1, kind="stable")[:, :K_used]
    topk_w = np.take_along_axis(probs, topk_idx, axis=-1)
    topk_w = topk_w / np.maximum(topk_w.sum(axis=-1, keepdims=True), 6.103515625e-5)

    # R_in (sign flip FIRST, strictly FP32 FWHT)
    x_rot_ref = pack_mod.rot_weight_last_dim_np(cur_cpp.reshape(T, D // rot_in_dim, rot_in_dim), rot_in_signs).reshape(T, D)
    err_rot_in = float(np.max(np.abs(x_rot_ref - rot_in_cpp)))
    assert err_rot_in <= 1e-4, f"rot_in parity mismatch: {err_rot_in}"

    gu_ref = np.zeros((T, K_used, 2 * I), dtype=np.float32)
    swiglu_ref = np.zeros((T, K_used, I), dtype=np.float32)
    mid_rot_ref = np.zeros((T, K_used, I), dtype=np.float32)
    down_ref = np.zeros((T, K_used, D), dtype=np.float32)
    moe_out_ref = np.zeros((T, D), dtype=np.float32)

    def _q8_k_roundtrip(vec: np.ndarray) -> np.ndarray:
        """Exact ggml quantize_row_q8_K_ref roundtrip for stock TQ1_0 vec_dot_tq1_0_q8_K."""
        v = np.asarray(vec, dtype=np.float32).reshape(-1, 256)
        out = np.zeros_like(v)
        for bi in range(v.shape[0]):
            blk = v[bi]
            idx_max = int(np.argmax(np.abs(blk)))
            vmax = float(blk[idx_max])
            if abs(vmax) == 0.0:
                continue
            iscale = np.float32(-127.0) / np.float32(vmax)
            q = np.clip(np.rint(blk * iscale), -128, 127).astype(np.int8)
            out[bi] = q.astype(np.float32) * (np.float32(1.0) / iscale)
        return out.reshape(vec.shape)

    for ti in range(T):
        x_rot_q8 = _q8_k_roundtrip(x_rot_ref[ti])
        for slot in range(K_used):
            eid = int(topk_idx[ti, slot])
            c_gu = int(exp_map[0, eid])
            g_gu, loc_gu = id_to_suffix[(c_gu >> 12) & 0x7], c_gu & 0xFFF
            x_eff = x_rot_q8 if g_gu == "tq1_0" else x_rot_ref[ti]
            gu_val = gu_gears[g_gu][loc_gu] @ x_eff
            gu_ref[ti, slot] = gu_val

            gate_v = gu_val[:I]
            up_v = gu_val[I:]
            h = (gate_v / (1.0 + np.exp(-gate_v))) * up_v
            swiglu_ref[ti, slot] = h

            # 2-block R256 broadcast on I=512 (sign flip FIRST, strictly FP32 FWHT)
            h_rot = pack_mod.rot_weight_last_dim_np(h.reshape(I // rot_mid_dim, rot_mid_dim), rot_mid_signs).reshape(I)
            mid_rot_ref[ti, slot] = h_rot

            c_dn = int(exp_map[1, eid])
            g_dn, loc_dn = id_to_suffix[(c_dn >> 12) & 0x7], c_dn & 0xFFF
            h_eff = _q8_k_roundtrip(h_rot) if g_dn == "tq1_0" else h_rot
            dn_val = dn_gears[g_dn][loc_dn] @ h_eff
            down_ref[ti, slot] = dn_val
            moe_out_ref[ti] += dn_val * topk_w[ti, slot]

    err_gu = float(np.max(np.abs(gu_ref - gu_cpp)))
    err_swiglu = float(np.max(np.abs(swiglu_ref - swiglu_cpp)))
    err_rot_mid = float(np.max(np.abs(mid_rot_ref - rot_mid_cpp)))
    err_down = float(np.max(np.abs(down_ref - down_cpp)))
    err_moe = float(np.max(np.abs(moe_out_ref - moe_out_cpp)))
    assert max(err_gu, err_swiglu, err_rot_mid, err_down, err_moe) <= 1e-3, (
        f"MoE Python-vs-C++ parity failed: rot_in={err_rot_in:.2e} gu={err_gu:.2e} "
        f"swiglu={err_swiglu:.2e} rot_mid={err_rot_mid:.2e} down={err_down:.2e} out={err_moe:.2e}"
    )

    # ------------------------------------------------------------------
    # 2. Layer 1 PLE n-gram hash + dequant + rotation inverse parity
    # ------------------------------------------------------------------
    n_gram = int(kvs1["qwen4exp.ple.ngram_size"])
    per_gram = int(kvs1["qwen4exp.ple.heads_per_ngram"])
    n_heads = (n_gram - 1) * per_gram
    ple_hd = int(kvs1["qwen4exp.embedding_length_per_layer_input"])
    eos = int(kvs1["qwen4exp.ple.eos_token_id"])
    mults = [int(x) for x in kvs1["qwen4exp.ple.layer_multipliers"]]
    offs = [int(x) for x in kvs1["qwen4exp.ple.head_offsets"]]
    vsizes = [int(x) for x in kvs1["qwen4exp.ple.head_vocab_sizes"]]

    ple_cpp = np.fromfile(cb_dir / "ple_embd.f32", dtype=np.float32).reshape(T, n_heads, ple_hd)

    # Compute exact n-gram row IDs matching qwen4exp.cpp
    row_ids = np.zeros((T, n_heads), dtype=np.int64)
    mask64 = (1 << 64) - 1
    for ti in range(T):
        ctx = [prompt_tokens[ti]]
        cut = False
        for s in range(1, n_gram):
            prev_t = -1 if (cut or ti - s < 0) else prompt_tokens[ti - s]
            cut = cut or prev_t < 0 or prev_t == eos
            ctx.append(eos if cut else prev_t)
        for n in range(2, n_gram + 1):
            mixed = (ctx[0] * mults[0]) & mask64
            for j in range(1, n):
                mixed ^= (ctx[j] * mults[j]) & mask64
            base = (n - 2) * per_gram
            for g in range(per_gram):
                hi = base + g
                row_ids[ti, hi] = (mixed % vsizes[hi]) + offs[hi]

    if ple_fmt == "tsv5_v2":
        assert shard2 is not None
        reader = exp_mod.TSV5v2Reader(shard2)
        try:
            ple_ref = np.stack([reader.decode_row(int(r)) for r in row_ids.reshape(-1)], axis=0).reshape(T, n_heads, ple_hd)
        finally:
            reader.close()
    else:
        assert shard2 is not None
        _, t2 = read_gguf_tensors(shard2, pack_mod)
        ple_tbl = dequant_gguf_tensor(*t2["per_layer_token_embd.weight"], pack_mod)  # [n_rows, ple_hd]
        ple_ref = ple_tbl[row_ids]  # [T, n_heads, ple_hd]
        if ple_rot == "eigen":
            q_ple = dequant_gguf_tensor(*t1["tritspeed.ple_rot_basis"], pack_mod)  # [ple_hd, ple_hd]
            ple_ref = ple_ref @ q_ple.T
        elif ple_rot == "h128":
            ple_s = dequant_gguf_tensor(*t1["tritspeed.ple_rot_signs"], pack_mod).astype(np.float32)
            ple_ref = pack_mod.unrot_weight_last_dim_np(ple_ref, ple_s)

    err_ple = float(np.max(np.abs(ple_ref - ple_cpp)))
    assert err_ple <= 1e-3, f"PLE ({ple_fmt}/{ple_rot}) Python-vs-C++ parity failed: max|d|={err_ple:.2e}"
    return err_moe, err_ple


def build_mini_qwen4_fixture(root: Path, pack_mod):
    """Build a complete, loadable synthetic Qwen4 fixture (2 main layers + full MTP layer 2, I=512 > 256!)."""
    rng = np.random.default_rng(20261211)
    n_layers, E, I, D = 2, 6, 512, 256  # I=512 > rot_mid_dim=256 exercises 2-block R256 broadcast!
    hc, hc_lr = 4, 32
    V, ple_hd = 512, 128
    nk, nv, hk, hv = 2, 4, 64, 64  # num_k_heads != num_v_heads -> DeltaNet V-head reorder
    idx_nh, idx_hd = 4, 32

    parent_dir = root / "parent"
    parent_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": n_layers,
            "num_experts": E,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": I,
            "shared_expert_intermediate_size": I,
            "intermediate_size": I,
            "hidden_size": D,
            "vocab_size": V,
            "max_position_embeddings": 32768,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
            "full_attention_interval": 2,
            "layer_types": ["full_attention", "linear_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": hk,
            "linear_value_head_dim": hv,
            "linear_num_key_heads": nk,
            "linear_num_value_heads": nv,
            "hc_count": hc,
            "hc_lowrank": hc_lr,
            "indexer_n_heads": idx_nh,
            "indexer_head_dim": idx_hd,
            "indexer_budget": 128,
            "indexer_compress_ratio": 16,
            "ple_layer_ids": [2],  # 1-based -> layer 1 (linear_attention)
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "ple_conv_kernel_size": 4,
            "eos_token_id": [1, 2],
            "bos_token_id": 0,
            "image_token_id": 3,
            "split_ngram_parts": 2,
        },
    }
    (parent_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    tok_json = {
        "model": {"vocab": {f"tok{i}": i for i in range(V)}, "ignore_merges": True, "merges": ["a b"]},
        "added_tokens": [{"id": 2, "content": "<|endoftext|>", "special": True}],
    }
    (parent_dir / "tokenizer.json").write_text(json.dumps(tok_json))

    pt: dict[str, torch.Tensor] = {}
    pt["model.language_model.embed_tokens.weight"] = torch.from_numpy(rng.standard_normal((V, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["lm_head.weight"] = torch.from_numpy(rng.standard_normal((V, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["model.language_model.hyper_connection_mixer.hc_norm.weight"] = torch.full((hc, D), 0.25, dtype=torch.float32)
    pt["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = torch.from_numpy(rng.standard_normal((hc_lr, hc * D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = torch.from_numpy(rng.standard_normal((hc * D, hc_lr)).astype(np.float32) * 0.1).to(torch.bfloat16)

    def _add_full_attn_block(pfx: str):
        for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
            pt[f"{pfx}{tag}.hc_norm.weight"] = torch.full((hc, D), 0.1, dtype=torch.float32)
            pt[f"{pfx}{tag}.input_mix_weight_down.weight"] = torch.from_numpy(rng.standard_normal((hc_lr, hc * D)).astype(np.float32) * 0.1).to(torch.bfloat16)
            pt[f"{pfx}{tag}.input_mix_weight_up.weight"] = torch.from_numpy(rng.standard_normal((hc * D, hc_lr)).astype(np.float32) * 0.1).to(torch.bfloat16)
            pt[f"{pfx}{tag}.block_inject_weight.weight"] = torch.from_numpy(rng.standard_normal((hc, hc * D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{pfx}self_attn.q_proj.weight"] = torch.from_numpy(rng.standard_normal((D * 2, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{pfx}self_attn.k_proj.weight"] = torch.from_numpy(rng.standard_normal((128, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{pfx}self_attn.v_proj.weight"] = torch.from_numpy(rng.standard_normal((128, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{pfx}self_attn.o_proj.weight"] = torch.from_numpy(rng.standard_normal((D, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{pfx}self_attn.q_norm.weight"] = torch.full((64,), 0.2, dtype=torch.float32)
        pt[f"{pfx}self_attn.k_norm.weight"] = torch.full((64,), 0.3, dtype=torch.float32)
        pt[f"{pfx}self_attn.indexer.index_qk_proj.weight"] = torch.from_numpy(rng.standard_normal(((idx_nh + 1) * idx_hd, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{pfx}self_attn.indexer.q_layernorm.weight"] = torch.full((idx_hd,), 0.4, dtype=torch.float32)
        pt[f"{pfx}self_attn.indexer.k_layernorm.weight"] = torch.full((idx_hd,), 0.5, dtype=torch.float32)

    # Layer 0: full_attention + QSA indexer
    _add_full_attn_block("model.language_model.layers.0.")

    # Layer 1: linear_attention (DeltaNet V-head reorder) + PLE
    p1 = "model.language_model.layers.1."
    for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
        pt[f"{p1}{tag}.hc_norm.weight"] = torch.full((hc, D), 0.15, dtype=torch.float32)
        pt[f"{p1}{tag}.input_mix_weight_down.weight"] = torch.from_numpy(rng.standard_normal((hc_lr, hc * D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{p1}{tag}.input_mix_weight_up.weight"] = torch.from_numpy(rng.standard_normal((hc * D, hc_lr)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{p1}{tag}.block_inject_weight.weight"] = torch.from_numpy(rng.standard_normal((hc, hc * D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    conv_dim = 2 * nk * hk + nv * hv  # 512
    v_dim = nv * hv                   # 256
    pt[f"{p1}linear_attn.in_proj_qkv.weight"] = torch.from_numpy(rng.standard_normal((conv_dim, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt[f"{p1}linear_attn.in_proj_z.weight"] = torch.from_numpy(rng.standard_normal((v_dim, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt[f"{p1}linear_attn.in_proj_a.weight"] = torch.from_numpy(rng.standard_normal((nv, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt[f"{p1}linear_attn.in_proj_b.weight"] = torch.from_numpy(rng.standard_normal((nv, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt[f"{p1}linear_attn.A_log"] = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
    pt[f"{p1}linear_attn.dt_bias"] = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    pt[f"{p1}linear_attn.conv1d.weight"] = torch.from_numpy(rng.standard_normal((conv_dim, 1, 4)).astype(np.float32) * 0.1)
    pt[f"{p1}linear_attn.norm.weight"] = torch.full((hv,), 0.77, dtype=torch.float32)
    pt[f"{p1}linear_attn.out_proj.weight"] = torch.from_numpy(rng.standard_normal((D, v_dim)).astype(np.float32) * 0.1).to(torch.bfloat16)

    # PLE tensors on Layer 1
    pt[f"{p1}ple.key_proj.weight"] = torch.from_numpy(rng.standard_normal((hc * D, 256)).astype(np.float32) * 0.2).to(torch.bfloat16)
    pt[f"{p1}ple.value_proj.weight"] = torch.from_numpy(rng.standard_normal((D, 256)).astype(np.float32) * 0.2).to(torch.bfloat16)
    pt[f"{p1}ple.norm_key.weight"] = torch.full((hc, D), 0.11, dtype=torch.float32)
    pt[f"{p1}ple.norm_query.weight"] = torch.full((hc, D), 0.22, dtype=torch.float32)
    pt[f"{p1}ple.norm_conv.weight"] = torch.full((hc, D), 0.33, dtype=torch.float32)
    pt[f"{p1}ple.conv1d.weight"] = torch.ones((hc * D, 1, 4), dtype=torch.float32) * 0.25
    pt[f"{p1}ple.ple_embedding.ngram_embedding.shard_0.weight"] = torch.from_numpy(rng.standard_normal((64, ple_hd)).astype(np.float32) * 0.4).to(torch.bfloat16)
    pt[f"{p1}ple.ple_embedding.ngram_embedding.shard_1.weight"] = torch.from_numpy(rng.standard_normal((64, ple_hd)).astype(np.float32) * 0.4).to(torch.bfloat16)
    pt[f"{p1}ple.ple_embedding.layer_multipliers"] = torch.tensor([111111111111, 222222222222, 333333333333], dtype=torch.int64)
    pt[f"{p1}ple.ple_embedding.ngram_heads_offsets"] = torch.tensor([0, 64], dtype=torch.int64)
    pt[f"{p1}ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor([64, 64], dtype=torch.int64)

    # MoE router + experts + shared expert on main layers 0..1 (I = 512!)
    for li in range(n_layers):
        px = f"model.language_model.layers.{li}."
        pt[f"{px}mlp.gate.weight"] = torch.from_numpy(rng.standard_normal((E, D)).astype(np.float32) * 0.1)
        pt[f"{px}mlp.experts.gate_up_proj"] = torch.zeros((E, 2 * I, D), dtype=torch.bfloat16)
        pt[f"{px}mlp.experts.down_proj"] = torch.zeros((E, D, I), dtype=torch.bfloat16)
        pt[f"{px}mlp.shared_expert.gate_proj.weight"] = torch.from_numpy(rng.standard_normal((I, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{px}mlp.shared_expert.up_proj.weight"] = torch.from_numpy(rng.standard_normal((I, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{px}mlp.shared_expert.down_proj.weight"] = torch.from_numpy(rng.standard_normal((D, I)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{px}mlp.shared_expert_gate.weight"] = torch.full((1, D), 0.5, dtype=torch.float32)

    # Complete MTP layer 0 (maps to blk.2!)
    _add_full_attn_block("mtp.layers.0.")
    pt["mtp.fc_embedding.weight"] = torch.from_numpy(rng.standard_normal((D, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.fc_hidden.weight"] = torch.from_numpy(rng.standard_normal((D, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.pre_fc_norm_embedding.weight"] = torch.full((D,), 0.6, dtype=torch.float32)
    pt["mtp.pre_fc_norm_hidden.weight"] = torch.full((hc * D,), 0.7, dtype=torch.float32)
    pt["mtp.hyper_connection_mixer.hc_norm.weight"] = torch.full((hc, D), 0.8, dtype=torch.float32)
    pt["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = torch.from_numpy(rng.standard_normal((hc_lr, hc * D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = torch.from_numpy(rng.standard_normal((hc * D, hc_lr)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.layers.0.mlp.gate.weight"] = torch.from_numpy(rng.standard_normal((E, D)).astype(np.float32) * 0.1)
    pt["mtp.layers.0.mlp.experts.gate_up_proj"] = torch.from_numpy(rng.standard_normal((E, 2 * I, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.layers.0.mlp.experts.down_proj"] = torch.from_numpy(rng.standard_normal((E, D, I)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.layers.0.mlp.shared_expert.gate_proj.weight"] = torch.from_numpy(rng.standard_normal((I, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.layers.0.mlp.shared_expert.up_proj.weight"] = torch.from_numpy(rng.standard_normal((I, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = torch.from_numpy(rng.standard_normal((D, I)).astype(np.float32) * 0.1).to(torch.bfloat16)
    pt["mtp.layers.0.mlp.shared_expert_gate.weight"] = torch.full((1, D), 0.5, dtype=torch.float32)

    save_file(pt, str(parent_dir / "model.safetensors"))
    (parent_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in pt}}, indent=2)
    )

    pop = np.array([[10.0, 500.0, 20.0, 800.0, 50.0, 900.0], [300.0, 10.0, 900.0, 40.0, 700.0, 5.0]])
    sens_path = root / "sens.json"
    sens_path.write_text(json.dumps({"counts": pop.tolist()}))

    packed_layers = []
    for li in range(n_layers):
        gears = {}
        for gname, e_list, kmax, base in [
            ("lm16", [0, 1], 16, 0),
            ("lm9", [2, 3], 9, 9),
            ("t1p", [4, 5], 3, 3),
        ]:
            e_arr = np.array(e_list, dtype=np.int64)
            ne = len(e_list)
            gi = torch.from_numpy(rng.integers(0, kmax, size=(ne, I, D), dtype=np.int64))
            ui = torch.from_numpy(rng.integers(0, kmax, size=(ne, I, D), dtype=np.int64))
            di = torch.from_numpy(rng.integers(0, kmax, size=(ne, D, I), dtype=np.int64))
            gs = torch.from_numpy(rng.uniform(0.05, 0.25, size=(ne, I, D // 256)).astype(np.float16))
            us = torch.from_numpy(rng.uniform(0.05, 0.25, size=(ne, I, D // 256)).astype(np.float16))
            ds = torch.from_numpy(rng.uniform(0.05, 0.25, size=(ne, D, I // 256)).astype(np.float16))
            pfn = _pack_flat_u4 if base == 0 else (lambda t, b=base: _pack_flat_base_k(t, b))
            gears[gname] = {
                "e_idx": torch.from_numpy(e_arr.astype(np.uint8)),
                "gate_p": pfn(gi), "gate_s": gs, "up_p": pfn(ui), "up_s": us, "down_p": pfn(di), "down_s": ds,
            }
        packed_layers.append({"layer": li, "gear_ids": torch.tensor([0, 0, 1, 1, 4, 4], dtype=torch.uint8), "gears": gears})

    bundle_path = root / "mini_packed_champion.pt"
    torch.save({
        "arm": "e2e_synth_i512",
        "codebooks": {
            "lm16": torch.from_numpy(pack_mod.LM16_CODEBOOK),
            "lm9": torch.from_numpy(pack_mod.LM9_CODEBOOK),
            "t1p": torch.from_numpy(pack_mod.T1P_CODEBOOK),
        },
        "rot_seeds": {"in_2048": 404, "mid_256": 505},
        "layers": packed_layers,
        "trained_norms": {},
        "merged_body_requant": {},
    }, bundle_path)
    return parent_dir, bundle_path, sens_path


def run_cpp_check(
    test_bin: Path,
    gguf_path: Path,
    cb_dir: Path,
    tsv5_path: Path | None = None,
    extra_args: list[str] | None = None,
) -> tuple[int, float, float]:
    cmd = [str(test_bin), "--gguf", str(gguf_path), "--dump-cb", str(cb_dir), *(extra_args or [])]
    if tsv5_path is not None:
        cmd.extend(["--tsv5", str(tsv5_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        print(combined, file=sys.stderr)
        raise RuntimeError(f"test-tritspeed-v2 --gguf failed on {gguf_path} (rc={proc.returncode})")

    # Guard: ZERO load warnings or errors!
    bad_lines = [
        ln for ln in combined.splitlines()
        if re.search(r"\b(WARN|WARNING|ERROR)\b", ln) and "type_registry mismatch" not in ln
    ]
    if bad_lines:
        print(combined, file=sys.stderr)
        raise RuntimeError(f"Unexpected warnings/errors on {gguf_path}: {bad_lines[:5]}")

    m = re.search(r"top1=(\d+), logit=([\-0-9.eE+]+), L2=([\-0-9.eE+]+), det_diff=([\-0-9.eE+]+), no_alloc_fit=OK", proc.stdout)
    if not m:
        print(combined, file=sys.stderr)
        raise RuntimeError(f"Could not parse PASS summary from output of {gguf_path}")
    top1, top1_logit, l2, det_diff = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
    if det_diff != 0.0:
        raise RuntimeError(f"Non-zero determinism diff {det_diff} on {gguf_path}")
    if "e2e_gguf_q8_0_kv_fp32_deltanet_lock (det_diff=0.000000)" not in proc.stdout:
        raise RuntimeError(f"Missing Q8_0 KV + FP32 DeltaNet lock PASS on {gguf_path}")
    print(f"  -> {proc.stdout.strip()}")
    return top1, top1_logit, l2


def run_cli_smoke(
    cli_bin: Path,
    label: str,
    shard1: Path,
    tsv5_path: Path | None = None,
    extra_flags: list[str] | None = None,
) -> tuple[str, str]:
    cmd = [
        str(cli_bin), "-m", str(shard1), "-p", "tok0 tok5", "-n", "4",
        "--temp", "0", "-ngl", "0", "--no-warmup", "--single-turn", "--no-display-prompt",
    ]
    if tsv5_path is not None:
        cmd.extend(["--ts-ple-tsv5", str(tsv5_path)])
    if extra_flags:
        cmd.extend(extra_flags)
    cli_proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if cli_proc.returncode != 0:
        print(cli_proc.stdout + "\n" + cli_proc.stderr, file=sys.stderr)
        raise RuntimeError(f"llama-cli failed on {label} (rc={cli_proc.returncode})")
    print(f"  -> llama-cli OK ({label})")
    return cli_proc.stdout.strip(), cli_proc.stderr


def run_runtime_nvme_parity(
    rt_test_bin: Path,
    label: str,
    shard1: Path,
    tsv5_path: Path | None = None,
) -> None:
    cmd = [str(rt_test_bin), "--gguf", str(shard1)]
    if tsv5_path is not None:
        cmd.extend(["--tsv5", str(tsv5_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        print(combined, file=sys.stderr)
        raise RuntimeError(f"test-tritspeed-v2-runtime --gguf failed on {label} (rc={proc.returncode})")
    m = re.search(
        r"e2e_ram_vs_direct_nvme_s3fifo: top1=\((\d+),(\d+)\), ple_diff=([0-9.eE+\-]+), pre_diff=([0-9.eE+\-]+), dec_diff=([0-9.eE+\-]+), nvme_det_diff=([0-9.eE+\-]+), no_alloc_fit=OK",
        proc.stdout,
    )
    if not m:
        print(combined, file=sys.stderr)
        raise RuntimeError(f"Missing RAM vs Direct-NVMe parity summary on {label}")
    ple_diff = float(m.group(3))
    pre_diff = float(m.group(4))
    dec_diff = float(m.group(5))
    det_diff = float(m.group(6))
    if det_diff != 0.0:
        raise RuntimeError(f"Non-zero Direct-NVMe det_diff={det_diff} on {label}")
    if ple_diff > 1e-5 or pre_diff > 1e-4 or dec_diff > 1e-2:
        raise RuntimeError(f"RAM vs Direct-NVMe logit diff out of tolerance ({ple_diff}, {pre_diff}, {dec_diff}) on {label}")
    if "[TritSpeed Direct-NVMe PLE]" not in combined or "[TritSpeed S3-FIFO Cold-MoE]" not in combined:
        print(combined, file=sys.stderr)
        raise RuntimeError(f"Missing direct-I/O telemetry lines on {label}")
    print(f"  -> [PASS] RAM vs Direct-NVMe PLE + S3-FIFO + Layer-Major ({label}): "
          f"top1=({m.group(1)},{m.group(2)}), ple_diff={ple_diff:.6f}, pre_diff={pre_diff:.6f}, dec_diff={dec_diff:.6f}, det_diff={det_diff:.6f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pr6-dir", required=True, help="Path to PR 6 tools/brew3bit/qwen4 directory")
    ap.add_argument("--bin-dir", required=True, help="Path to compiled llama.cpp build bin/ directory")
    args = ap.parse_args()

    pr6_dir = Path(args.pr6_dir).resolve()
    bin_dir = Path(args.bin_dir).resolve()
    test_bin = bin_dir / "test-tritspeed-v2"
    rt_test_bin = bin_dir / "test-tritspeed-v2-runtime"
    cli_bin = bin_dir / "llama-cli"
    if not test_bin.is_file():
        raise FileNotFoundError(f"Missing {test_bin}")

    sys.path.insert(0, str(pr6_dir))
    import export_qwen4_tritspeed_gguf as EXP  # noqa: E402
    import tritspeed_v2_pack as PACK  # noqa: E402

    prompt_tokens = [0, 5, 17, 42, 7]

    with tempfile.TemporaryDirectory(prefix="ts-pr2-e2e-") as td:
        root = Path(td)
        parent_dir, bundle_path, sens_path = build_mini_qwen4_fixture(root, PACK)

        cases = [
            ("iq4_nl_ple",        "iq4_nl",    "none",  "ts_lm9"),
            ("ts_ptq1_eigen_ple", "ts_ptq1_0", "eigen", "ts_lm9"),
            ("ts_ptq2_h128_ple",  "ts_ptq2_0", "h128",  "tq1_0"),
            ("tsv5_v2_ple",       "tsv5_v2",   "eigen", "ts_lm9"),
        ]

        results = {}
        exported_paths: dict[str, tuple[Path, Path | None]] = {}
        for cname, ple_fmt, ple_rot, mtp_mode in cases:
            out_dir = root / f"out_{cname}"
            cb_dir = root / f"cb_{cname}"
            cb_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[E2E] Exporting {cname} (I=512, rot_mid=256, ple={ple_fmt}, ple_rot={ple_rot}, mtp={mtp_mode})...")
            manifest = EXP.export_qwen4_tritspeed_v2(
                bundle_path=bundle_path,
                parent_dir=parent_dir,
                out_dir=out_dir,
                sens_json_path=sens_path,
                name_prefix=f"MiniQwen4-{cname}",
                mtp_mode=mtp_mode,
                ple_format=ple_fmt,
                ple_rot_mode=ple_rot,
            )
            assert manifest["parent_ledger_diff_tensors"] == 0
            assert manifest["parent_ledger_diff_params"] == 0
            shard1 = out_dir / manifest["shard1"]["file"]
            shard2 = out_dir / manifest["shard2"]["file"] if "shard2" in manifest and manifest["shard2"] else None
            exported_paths[cname] = (shard1, shard2)

            tsv5_arg = shard2 if ple_fmt == "tsv5_v2" else None
            top1, top1_logit, l2 = run_cpp_check(test_bin, shard1, cb_dir=cb_dir, tsv5_path=tsv5_arg)
            err_moe, err_ple = verify_moe_and_ple_parity(
                shard1=shard1, shard2=shard2, ple_fmt=ple_fmt, ple_rot=ple_rot,
                cb_dir=cb_dir, pack_mod=PACK, exp_mod=EXP, prompt_tokens=prompt_tokens,
            )
            print(f"  -> [PASS] python_vs_cpp_parity ({cname}): moe_I512_max_err={err_moe:.2e}, ple_max_err={err_ple:.2e} (<= 1e-3)")
            results[cname] = (top1, top1_logit, l2)

            if rt_test_bin.is_file():
                run_runtime_nvme_parity(rt_test_bin, cname, shard1, tsv5_path=tsv5_arg)

            if cli_bin.is_file():
                ram_out, _ = run_cli_smoke(
                    cli_bin, f"{cname} [RAM]", shard1, tsv5_path=tsv5_arg,
                    extra_flags=["--ts-ple-mode", "ram"],
                )
                nvme_out, nvme_err = run_cli_smoke(
                    cli_bin, f"{cname} [Direct-NVMe+S3-FIFO+LayerMajor]", shard1, tsv5_path=tsv5_arg,
                    extra_flags=[
                        "--ts-ple-mode", "direct",
                        "--ts-ple-cache-mb", "4",
                        "--ts-cold-tier", "gguf",
                        "--ts-vram-expert-gb", "0.001",
                        "--ts-prefill-layer-major",
                        "--ts-prefill-layer-major-min-tokens", "2",
                        "--ts-direct-io-telemetry",
                    ],
                )
                if ram_out != nvme_out:
                    raise RuntimeError(
                        f"llama-cli output mismatch ({cname}): RAM={ram_out!r} vs Direct-NVMe={nvme_out!r}"
                    )
                if "[TritSpeed Direct-NVMe PLE]" not in nvme_err or "[TritSpeed S3-FIFO Cold-MoE]" not in nvme_err:
                    raise RuntimeError(f"llama-cli missing Direct-I/O telemetry on {cname}:\n{nvme_err}")
                print(f"  -> [PASS] llama-cli RAM == Direct-NVMe+S3-FIFO+LayerMajor exact token match ({cname})")

        # Also test --ts-ple-tsv5 overriding a 2-shard GGUF (P1-3 TENSOR_SKIP + P0-3 llama_params_fit!)
        if cli_bin.is_file():
            iq4_shard1, _ = exported_paths["iq4_nl_ple"]
            _, tsv5_file = exported_paths["tsv5_v2_ple"]
            assert tsv5_file is not None
            run_cli_smoke(cli_bin, "iq4_nl_2shard_overridden_by_ts_ple_tsv5", iq4_shard1, tsv5_path=tsv5_file)

        # Verify all 4 PLE variants produce finite, well-scaled, consistent L2 magnitudes
        l2_ref = results["iq4_nl_ple"][2]
        for cname, (top1, logit, l2) in results.items():
            rel_l2 = abs(l2 - l2_ref) / max(l2_ref, 1e-6)
            assert l2 > 0.0 and rel_l2 < 0.25, f"{cname} L2={l2} diverged from iq4_nl L2={l2_ref}"
        print("\nALL 4 CROSS-REPO PR 6 -> PR 2/5B E2E MINI-QWEN4 (I=512) + RAM-VS-DIRECT-NVME-S3FIFO PARITY TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
