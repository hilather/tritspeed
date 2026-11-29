# x86 AVX2 Benchmark & Optimization Report (`brewtop`)

*Model evaluated: `Ternary-Bonsai-2.5-27B-Q2_0.gguf` (`26.90B` parameters, `7.14 GiB`, 48 Gated DeltaNet + 16 full-attention layers, 64 SwiGLU MLPs). Created using Bonsai by Prism ML.*

## Test Environment

- **CPU:** Intel Core i7-8750H (Coffee Lake, 6 physical cores / 12 threads, AVX2 + FMA + F16C, no VNNI, no AVX-512)
- **Sustained all-core clock:** `3.00 GHz` (`81 °C`)
- **Caches:** `32 KB` L1d/core, `256 KB` L2/core, `9 MB` shared L3
- **Memory:** `62 GiB` DDR4, measured STREAM 5.10 Copy = **`28.8 GB/s`**, Triad = **`21.3 GB/s`** (`~30–32 GB/s` quiet read-only ceiling)
- **Compiler & Flags:** GCC 16.2.1, `-O3 -march=native` (`-DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF`)
- **Pinning:** `OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0-5 -t 6` (SMT `-t 12` degraded `tg64` by ~10× on this CPU)
- **Apply Receipt (`scripts/apply.sh` on stock pin `e087c6c4e7bf6b773a6d3cf6c5bdd41fa6d9e2c1`, patches `0001–0028`):**
  - `head tree`: `56b784e69789ba84bff4c719bdbbda8e9615513a`
  - `receipt`: `cd71bbf9e72d3df2808031a1fb0cb6eb52f5a26a4ff0dce5b9a310138caad6a6`

---

## Patch Series Summary (`0018–0028`)

| Patch | Mode | Description |
|---|---|---|
| `0018` | `TRITSPEED_FAST=0` (default) | **Tier 1 (100% Bit-Exact):** Bit-permuted `block_q2_0x4` layout (`byte=e, shift=2*r`), hoisted `ysum32`, `_mm_cvtph_ps` (`vcvtph2ps`) eliminating the 256 KB `ggml_table_f32_f16` LUT, L2-blocked `vpbroadcastq` GEMM (`0 vpermq`), `madvise(MADV_HUGEPAGE)` on `CPU_REPACK` buffers. |
| `0019` | `TRITSPEED_FAST=1, 2` | **Tier 2a (`Fast=1`):** Opt-in `Q8_K + g128` scale-dedup (`2.125 bpw`, `int16` inner acc). **Tier 2b (`Fast=2`):** `TL2` `g=3` sign-magnitude `vpshufb` LUT (`1.797 bpw`). |
| `0020` | `TRITSPEED_FAST=1, 3` | Spill-free 4-row `Fast=1` GEMV (`46` vs `116` stack ops) + **Tier 2c (`Fast=3`):** `TL1` `g=2` zero-sign-bit L1 K-tiled `vpshufb` LUT (`2.125 bpw`, `[-63, +63]`). |
| `0021` | `TRITSPEED_FAST=4` | **Breakthrough A (`Fast=4`):** Branchless Method of Four Russians / Mailman `g=5` (`1.750 bpw`, `block_q2_0_m5x128`, 100% coverage of all 402 `Q2_0` tensors, full `[-127,+127]` activations). |
| `0022` | `TRITSPEED_FAST=4` | Shared L1 `M=1` Mailman tables + L2-table GEMM experiment (demonstrated that keeping tables inside `32 KB` L1d is strictly faster than `195 KB` L2 tables on Coffee Lake). |
| `0023` | **`TRITSPEED_FAST=5`** | **Breakthrough B (`Fast=5`, Champion `pp`):** Unified `block_q2_0_nib4x128` (`2.125 bpw`) combining AVX2 `TL1` `vpshufb` (`M=1..4`), L1d Direct Nibble-Mailman `g=4` `int16` (`M=5..16`, `[-127,+127]`, `1024`-row amortization), L1d `M=32` `int8` (`[-31,+31]`) `unpack+vpmaddubsw` Mailman (`M≥17`), AVX2-vectorized `ggml_tl1_build_lut`, and 2D `(N_tile × M_strip)` dynamic work-stealing. |
| `0024` | **`TRITSPEED_FAST=6`** | **Base-9 Packed Ternary (`q2_0_ptq1a`, `1.60 bpw`):** 10-trit/`u16` base-9 AVX2 repack + GEMV/GEMM kernel (`arch/x86/q2_0_ptq1a.h`), zero heap gather (`float blk[32]`), and `no_alloc` sizing trait support. |
| `0025` | All modes | **Fused GQA Attention + `Q8_K` KV + `K6`/`GGML_ROWSPLIT`:** `attn-fast.inc` (AVX2+FMA+F16C and AVX-512 online-softmax GQA, `params->wdata`-backed scratch with `ggml_attnf_work_size()`), `GGML_TYPE_Q8_K` KV cache + `ggml_quantize_chunk(Q8_K)`, `GGML_ROWSPLIT` work partitioning, `K6` fusion, `X1` AVX2 `PAD`/`FILL`, and exact CPU graph-plan workspace accounting (`ggml_backend_cpu_node_work_size` / `ggml_backend_cpu_get_work_size`). |
| `0026` | MTP / KV / `no_alloc` | **`X1` MTP Vocab Shortlist + Q8_K KV Validation + Workspace Accounting:** `X1_DRAFT_VOCAB` shortlist (`x1_dh.{weight,ids,src}`) with `USAGE_WEIGHTS` `no_alloc` accounting, `X1_MTP_ANCHOR_ONLY`, `Q8_K` KV checks, cached `cpu_ws_probe_nodes`, `init_full_single()` multi-slot `--no-kv-unified` reserve, and `visit_shift_graphs()` K-shift buffer sizing. |
| `0027` | CLI / Server / Bench | **CLI, Server & Adaptive Speculative Decoding:** `-ctk q8_K` / `q8_k` CLI support, `common/fit.cpp` host-bucket accounting for `CPU_REPACK`/`AMX`, `X1` fallback, and `LLAMA_SPEC_ADAPT=1` adaptive draft length in `llama-server`. |
| `0028` | Tests / Licences | **Verification & Attribution:** `licenses/LICENSE-openset-llm` (MIT, `Copyright (c) 2026 Open Set Labs`) and `tests/test-openset-opt.cpp` (`81,976` checks including multi-chunk NaN-poisoned `attn-fast` F16/`Q8_K` and two-slot `--no-kv-unified` context init/decode tests, plus `test-openset-opt-fast6` CTest). |

---

## End-to-End `llama-bench` Progression (Live 27B)

All runs use `-m Ternary-Bonsai-2.5-27B-Q2_0.gguf -ngl 0 -t 6 -r 2`. Note that `brewtop` ran concurrent background jobs during several measurements (`load average` recorded per run).

| Build / Mode | `pp8` (t/s) | `pp16` (t/s) | `pp32` (t/s) | `pp128` (t/s) | `tg64` (t/s) | Load Avg |
|---|---:|---:|---:|---:|---:|---|
| Stock `e087c6c` (initial busy run) | — | — | — | 1.50 | 0.98 | Busy |
| Stock `e087c6c` (clean re-run) | — | — | — | 1.80 | 1.36 | Low |
| M3 `0012–0017` (`25b45b5`) | — | — | — | 1.78 | 1.28 | Low |
| Tier 1 (`TRITSPEED_FAST=0`, default, unpinned) | — | — | — | 2.08 | 1.71 | Low |
| **Tier 1 (`TRITSPEED_FAST=0`, default, pinned)** | — | — | — | **2.51** | **1.85** | Low |
| `TRITSPEED_FAST=1` (`Q8_K+g128` v2) | — | — | — | 6.35 ± 0.08 | 2.22 ± 0.37 | Moderate |
| `TRITSPEED_FAST=2` (`TL2 g=3`) | — | — | — | 6.52 | 1.20 | Moderate |
| `TRITSPEED_FAST=3` (`TL1 g=2`) | — | — | — | 5.81 | 1.73 | Moderate |
| `TRITSPEED_FAST=4` (Mailman `g=5` v1, L1d) | 4.89 | 8.49 ± 0.04 | — | 7.09 | 0.61 | Moderate |
| `TRITSPEED_FAST=4` (Mailman `g=5` v2, L2) | 2.83 | 5.76 | — | 5.93 | 0.98 | Moderate |
| `TRITSPEED_FAST=5` v1 (`nib4x256`, `M=16` max) | 4.72 ± 0.91 | 6.64 ± 0.30 | — | 7.87 ± 1.55 (9.66 in perf) | **2.41 ± 0.16** (2.57 peak) | 2.6 → 8.9 |
| `TRITSPEED_FAST=5` v2 (`nib4x128` + 2D work-stealing) | 3.78 ± 0.53 | 5.46 ± 0.77 | — | 8.45 ± 0.10 | 1.94 ± 0.39 | 11.1 → 13.9 |
| **`TRITSPEED_FAST=5` v3 (`+ M=32 int8 maddubs`)** | — | **9.68 ± 0.03** | **11.93 ± 0.52** | **11.11 ± 2.80 (13.91 peak)** | **2.37 ± 0.00** | 5.3 → 10.5 |

---

## Microbenchmark & Quiet-Machine Roofline Projections

Measured on `5120 × 17408` (Bonsai 2.5 `ffn_gate`/`ffn_up`) and `17408 × 5120` (`ffn_down`) matrices via real `ggml_mul_mat` (`microbench`, 6 threads) and isolated single-core kernel lab (`kernellab4`, 1 core):

| Kernel | Shape & Batch | Throughput | Projected 27B (6 quiet cores) |
|---|---|---:|---:|
| `TRITSPEED_FAST=0` (bit-exact `4×8`) | `5120×17408`, `M=1` / `M=128` (6T) | `84.0` / `54.4 GMAC/s` | `3.12` / `2.02 t/s` |
| `TRITSPEED_FAST=1` (`Q8_K+g128`) | `5120×17408`, `M=1` / `M=16` / `M=128` (6T) | `75.5` / `160.6` / `142.7 GMAC/s` | `2.81` / `5.97` / `5.30 t/s` |
| `TRITSPEED_FAST=3` (`TL1`) | `5120×17408`, `M=1` / `M=16` / `M=128` (6T) | `80.8` / `268.0` / `195.8 GMAC/s` | `3.00` / `9.96` / `7.28 t/s` |
| **`TRITSPEED_FAST=5` (`M=1` `TL1`)** | `5120×17408`, `M=1` (6T, load 3.0) | **`105.6 GMAC/s`** (`29.7 GB/s` eff. `Q2_0` BW) | **`3.92 t/s`** (DDR4 saturated) |
| **`TRITSPEED_FAST=5` (`M=16` `int16` Mailman)** | `5120×17408`, `M=16` (1T / 6T load 3.0) | `100.7` / `357.9 GMAC/s` | **`~18–22.5 t/s`** |
| **`TRITSPEED_FAST=5` (`M=32` `int8` `maddubs` Mailman)** | `5120×17408`, `M=32` (1T noiseless) | **`120.4 GMAC/s`** (`40.1 MACs/cycle/core`) | **`~26.9 t/s`** (`722 GMAC/s`) |

---

## Accuracy & Wikitext-2 Perplexity Verification

- **Default `TRITSPEED_FAST=0`:** `test-q2_0-repack` passed **`138,533 / 138,533`** checks (`0 failed`, `cos = 1.000000`, `max_abs = 0.0000`).
- **Patches `0024–0028` unit & integration suite:** `test-openset-opt` passed **`81,976 / 81,976`** checks (`0 failed`), covering `q2_0_ptq1a` (`FAST=6`), multi-chunk (`n_kv=1100`, NaN-poisoned, `ggml_quantize_chunk(Q8_K)`) fused GQA attention (`F16` + `Q8_K`), `GGML_ROWSPLIT`/`K6`/`X1` AVX2 `PAD`/`FILL`, and two-slot `--no-kv-unified` context init/decode/workspace accounting; `test-openset-opt-fast6` also passed (`3/3` CTests green on clean `scripts/apply.sh` build).
- **`TRITSPEED_FAST=5` unit accuracy (`verify_fast`, 12 shapes up to `K=5120, N=1280`):**
  - `M=1..4` (`TL1`, `[-63,+63]`): `cos = 0.999882–0.999909`, `rel_l2 = 0.0135–0.0154`
  - `M=8..16` (Mailman `int16`, `[-127,+127]`): `cos = 0.999975–0.999976`, `rel_l2 = 0.0070–0.0071`
  - `M=21..45` (Mailman `M=32 int8`, `[-31,+31]`): `cos = 0.999634–0.999641`, `rel_l2 = 0.0268–0.0271`
- **Wikitext-2 Perplexity (`llama-perplexity -f wiki.test.raw -ngl 0 -t 6 -c 512 --chunks 2`):**

| Mode | Wikitext-2 PPL | ΔPPL vs Bit-Exact | Wall Time (1,024 tok) |
|---|---:|---:|---:|
| `TRITSPEED_FAST=0` (bit-exact) | `11.4452 ± 1.686` | `0.00%` | `6m 35s` |
| `TRITSPEED_FAST=1` (`Q8_K+g128`) | `11.4503 ± 1.686` | `+0.04%` | `2m 55s` |
| `TRITSPEED_FAST=3` (`TL1`) | `11.3763 ± 1.670` | `-0.60%` | `2m 57s` |
| **`TRITSPEED_FAST=5` (`M=32 int8` Mailman)** | **`11.5272 ± 1.702`** | **`+0.72%`** | **`1m 47s`** (`9.54 t/s` under load `31.6`!) |

---

## Live Speculative Decoding (`llama-cli`, `TRITSPEED_FAST=5`)

Python code-refactoring prompt (`-n 160 --temp 0 --reasoning-budget 0 -st`), measured under heavy background load (`13.5–16.7`):

| Speculative Config | Prompt (t/s) | Generation (t/s) | Speedup vs No Spec |
|---|---:|---:|---:|
| No speculation | 10.8 | 1.5 | `1.00×` |
| `--spec-type ngram-mod --spec-ngram-mod-n-max 16` | 7.6 | 1.8 | `1.20×` |
| **`--spec-type ngram-mod --spec-ngram-mod-n-max 32`** | **12.5** | **2.2** | **`1.47×`** |
| `--spec-type ngram-simple -n 4 -m 16` | **14.4** | 1.4 | `0.93×` |

---

## Patches `0024–0028`: `TRITSPEED_FAST=6`, `K6`/`ROWSPLIT`, and MTP Speculative Decoding

Ported and adapted from [opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm) (MIT License, `Copyright (c) 2026 Open Set Labs`):

### Kernel & Runtime Decode Gains (`tg64`, 6 physical cores)

| Optimization | `tg64` (t/s) | Gain | Notes |
|---|---:|---:|---|
| `TRITSPEED_FAST=5` vs **`TRITSPEED_FAST=6`** (`1.60 bpw` base-9 `q2_0_ptq1a`) | `2.21 → 2.43` | **`+10.0%`** | Measured under host load `~6` |
| `GGML_ROWSPLIT` + `K6` + `X1` AVX2 `PAD`/`FILL` (on `FAST=6`) | `3.06 → 3.26` | **`+6.5%`** | Byte-exact vs unfused baseline |
| `X1_DRAFT_VOCAB=65536` shortlist (`d=2` MTP step latency) | `990 → 679 ms` | **`-31%` latency** | `USAGE_WEIGHTS` `no_alloc` accounted |

### End-to-End `llama-server` with Grafted Qwen3.5-27B MTP Head (`host load 5.5–9.0`)

Configuration: `X1_DRAFT_VOCAB=65536` + `X1_MTP_ANCHOR_ONLY=1` + `LLAMA_SPEC_ADAPT=1` (+ fused GQA attention & `Q8_K` KV cache support):

| Workload | Baseline (t/s) | With MTP + Adaptive Spec (t/s) | Speedup | Accept Rate | Exact Token Match |
|---|---:|---:|---:|---:|---:|
| Code | 2.66 | **3.15** (peak **4.16**) | **`+18.4%`** | `73.9%` | `635 / 635` (100%) |
| JSON | 2.31 | **3.43** | **`+48.5%`** | `75.0%` | `343 / 343` (100%) |
| Math | 2.68 | **2.98** | **`+11.2%`** | `57.5%` | `608 / 608` (100%) |

---

## Profiling & Model Forensics Notes

1. **Bonsai 2.5 27B weight entropy:** Measured directly on `Ternary-Bonsai-2.5-27B-Q2_0.gguf`: `-1 = 33.7%`, `0 = 32.7%`, `+1 = 33.6%`, `H1 = 1.5848 bpw` (`99.99%` of `log2(3) = 1.5850`). All `209.9M` adjacent `Q2_0` block pairs share identical FP16 scales (`g128`), `0` `code_11` weights exist, and 100% of all 402 tensors satisfy `N % 256 == 0` and `K % 128 == 0`.
2. **Batch=1 DDR4 roofline:** At `~30–32 GB/s` quiet DDR4 bandwidth and `6.74 GB` (`2.125 bpw`) to `5.61 GB` (`1.750 bpw`), dense `M=1` decode is physically capped at `~4.4–5.7 t/s`. Reaching `10–20 t/s` lossless interactive generation on this laptop requires pairing our `18–27 t/s` `M=16/32` Mailman verification kernel with a fast small draft model (`0.8B`–`2B` Qwen3.5) or built-in MTP head.
3. **`ts-perf` hotspot breakdown (`TRITSPEED_FAST=5` v1 before 2D work-stealing):** Excluding one-time model load `repack()`, `ggml_gemm_q2_0_nib4_mailman` took `66.0%`, `libgomp` spin-barrier imbalance took `23.8%` (fixed in v2 via `128`-row blocks + 2D `(N, M)` work-stealing), `gated_delta_net` `2.0%`, `ggml_vec_dot_f32` `1.7%`, and `fwht` `1.3%`.
4. **Live TEAL SwiGLU sparsity:** Instrumented across all 64 layers (`4.46M` neurons): `61.2%` of `ffn_up` rows have `|SiLU(gate)| < 0.20` (`4.44%` energy dropped) and `76.1%` at `tau = 0.25` (`9.91%` energy dropped). Row-major skipping was prototyped and reverted because per-row execution lost 128-row SIMD amortization on AVX2.
