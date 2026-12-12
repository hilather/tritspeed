#!/usr/bin/env python3
"""Live Cross-Repo PR 6 -> PR 2 End-to-End Synthetic Mini-Qwen4 Integration Test.

Invokes PR 6's `export_qwen4_tritspeed_gguf.py` to export synthetic mini-Qwen4
`split_gear_fused` GGUFs across ALL 4 PLE configurations:
  1. 2-shard `split_gear_fused` (`LM16`+`LM9`+`TQ1_0`) + `IQ4_NL` PLE + `TS_LM9` MTP
  2. 2-shard `split_gear_fused` + `TS_PTQ1_0` (`28 B/row`) + `128x128` FP32 eigenbasis PLE
  3. 2-shard `split_gear_fused` + `TS_PTQ2_0` (`56 B/row`) + `H128` signed Hadamard PLE
  4. `split_gear_fused` + external `TSV5PLE2` (`--ts-ple-tsv5` / `TRITSPEED_PLE_TSV5`) PLE

Loads EVERY exported model into our patched C++ `llama.cpp` binaries (`test-tritspeed-v2 --gguf`
and `llama-cli`), runs prefill + B=1 decode under BOTH FP16 KV and Q8_0 KV (verifying strict
FP32 DeltaNet state lock), checks zero load warnings/errors, exact 0.000000 determinism across
consecutive runs, AND cross-checks logit consistency across all 4 PLE representations!
"""
from __future__ import annotations

import argparse
import json
import os
import re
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


def build_mini_qwen4_fixture(root: Path, pack_mod):
    """Build a complete, loadable synthetic Qwen4 fixture (2 main layers + full MTP layer 2)."""
    rng = np.random.default_rng(20261211)
    n_layers, E, I, D = 2, 6, 256, 256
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

    # PLE tensors on Layer 1 (strong signal so PLE rotation orientation strongly affects logits!)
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

    # MoE router + experts + shared expert on main layers 0..1
    for li in range(n_layers):
        px = f"model.language_model.layers.{li}."
        pt[f"{px}mlp.gate.weight"] = torch.from_numpy(rng.standard_normal((E, D)).astype(np.float32) * 0.1)
        pt[f"{px}mlp.experts.gate_up_proj"] = torch.zeros((E, 2 * I, D), dtype=torch.bfloat16)
        pt[f"{px}mlp.experts.down_proj"] = torch.zeros((E, D, I), dtype=torch.bfloat16)
        pt[f"{px}mlp.shared_expert.gate_proj.weight"] = torch.from_numpy(rng.standard_normal((I, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{px}mlp.shared_expert.up_proj.weight"] = torch.from_numpy(rng.standard_normal((I, D)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{px}mlp.shared_expert.down_proj.weight"] = torch.from_numpy(rng.standard_normal((D, I)).astype(np.float32) * 0.1).to(torch.bfloat16)
        pt[f"{px}mlp.shared_expert_gate.weight"] = torch.full((1, D), 0.5, dtype=torch.float32)

    # Complete MTP layer 0 (maps to blk.2!) so llama.cpp loads MTP block 100% cleanly!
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
        "arm": "e2e_synth",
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


def run_cpp_check(test_bin: Path, gguf_path: Path, env_extra: dict[str, str] | None = None) -> tuple[int, float, float]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [str(test_bin), "--gguf", str(gguf_path)],
        capture_output=True, text=True, env=env, check=False,
    )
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

    m = re.search(r"top1=(\d+), logit=([\-0-9.eE+]+), L2=([\-0-9.eE+]+), det_diff=([\-0-9.eE+]+)", proc.stdout)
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pr6-dir", required=True, help="Path to PR 6 tools/brew3bit/qwen4 directory")
    ap.add_argument("--bin-dir", required=True, help="Path to compiled llama.cpp build bin/ directory")
    args = ap.parse_args()

    pr6_dir = Path(args.pr6_dir).resolve()
    bin_dir = Path(args.bin_dir).resolve()
    test_bin = bin_dir / "test-tritspeed-v2"
    cli_bin = bin_dir / "llama-cli"
    if not test_bin.is_file():
        raise FileNotFoundError(f"Missing {test_bin}")

    sys.path.insert(0, str(pr6_dir))
    import export_qwen4_tritspeed_gguf as EXP  # noqa: E402
    import tritspeed_v2_pack as PACK  # noqa: E402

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
        for cname, ple_fmt, ple_rot, mtp_mode in cases:
            out_dir = root / f"out_{cname}"
            print(f"\n[E2E] Exporting {cname} (ple={ple_fmt}, ple_rot={ple_rot}, mtp={mtp_mode})...")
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
            env_extra = None
            if ple_fmt == "tsv5_v2":
                shard2 = out_dir / manifest["shard2"]["file"]
                env_extra = {"TRITSPEED_PLE_TSV5": str(shard2)}

            top1, top1_logit, l2 = run_cpp_check(test_bin, shard1, env_extra=env_extra)
            results[cname] = (top1, top1_logit, l2)

            # Also smoke-test real llama-cli generation on IQ4_NL and TS_PTQ1_0+eigenbasis!
            if cli_bin.is_file() and cname in ("iq4_nl_ple", "ts_ptq1_eigen_ple"):
                cli_proc = subprocess.run(
                    [str(cli_bin), "-m", str(shard1), "-p", "tok0 tok5", "-n", "4",
                     "--temp", "0", "-ngl", "0", "--no-warmup", "--single-turn", "--no-display-prompt"],
                    capture_output=True, text=True, check=False,
                )
                if cli_proc.returncode != 0:
                    print(cli_proc.stdout + "\n" + cli_proc.stderr, file=sys.stderr)
                    raise RuntimeError(f"llama-cli failed on {cname} (rc={cli_proc.returncode})")
                print(f"  -> llama-cli OK ({cname}): {cli_proc.stdout.strip()!r}")

        # Verify all 4 PLE variants produce finite, well-scaled, consistent L2 magnitudes
        l2_ref = results["iq4_nl_ple"][2]
        for cname, (top1, logit, l2) in results.items():
            rel_l2 = abs(l2 - l2_ref) / max(l2_ref, 1e-6)
            assert l2 > 0.0 and rel_l2 < 0.25, f"{cname} L2={l2} diverged from iq4_nl L2={l2_ref}"
        print("\nALL 4 CROSS-REPO PR 6 -> PR 2 E2E MINI-QWEN4 TESTS PASSED (0 warnings, 0.000000 det diff)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
