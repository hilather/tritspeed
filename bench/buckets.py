#!/usr/bin/env python3
"""Bucket a `perf report --sort symbol --stdio` listing into the spec §7 M0 split."""
import re, sys
B = [
 ("matmul (Q2_0 dot + mul_mat driver)", r"vec_dot_q2_0|vec_dot_pq2|vec_dot_ptq1|gemv_|gemm_|forward_mul_mat|mul_mat_one_chunk|ptq1_0_decode|llamafile_sgemm|vec_dot_q8_0|vec_dot_tq"),
 ("activation quantize", r"quantize_row_q8|quantize_row_q8_K|quantize_mat|from_float"),
 ("FWHT (Hadamard)", r"fwht"),
 ("attention (flash-attn/softmax/rope/f16 dots)", r"flash_attn|soft_max|rope|vec_dot_f16|vec_mad_f16|vec_dot_bf16|fp16_to_fp32_row|cpy_f32_f16|forward_dup|forward_cpy"),
 ("recurrence (gated delta net / ssm conv)", r"gated_delta|ssm_conv|ssm_scan|gla|rwkv|l2_norm"),
 ("other ggml ops (norm, elementwise, get_rows)", r"ggml_compute_forward_|rms_norm|ggml_vec_|silu|gelu|get_rows|binary|unary|ggml_v_"),
 ("threading / sync", r"ggml_barrier|graph_compute_thread|sched_yield|ggml_graph_compute|omp|pthread|futex"),
]
tot = {n: 0.0 for n, _ in B}; tot["other / unresolved"] = 0.0; top = []
for line in open(sys.argv[1]):
    m = re.match(r"\s*([\d.]+)%\s+\[\.\]\s+(\S+)", line)
    if not m: continue
    p, sym = float(m.group(1)), m.group(2); top.append((p, sym))
    for n, rx in B:
        if re.search(rx, sym): tot[n] += p; break
    else: tot["other / unresolved"] += p
print(f"## {sys.argv[1].rsplit('/',1)[-1]}\n\n| bucket | % of user cycles |\n|---|---|")
for n, v in tot.items(): print(f"| {n} | {v:.1f} |")
print("\nTop symbols: " + ", ".join(f"{s} {p:.1f}%" for p, s in sorted(top, reverse=True)[:8]) + "\n")
