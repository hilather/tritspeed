# Fast CPU kernels for ternary Q2_0 models in llama.cpp: project spec and architecture

Version 1, Nov 26, 2026. Status: **open for a builder**. Needs no GPU at any step.

This spec stands alone: a builder should be able to start from it.

> **Public copy.** This is spec v1 as written in a private project repository (revision `620a11d8`, source file sha256 `3367a05c`, Nov 26, 2026).
> References to that private repository were removed or summarized; each change is listed under
> *Redactions* at the end, and factual corrections are under *Errata*. Nothing else was edited.

**Labels used below.** *[read]* = read in the named source at the named commit, on Nov 26, 2026 unless another date
is given. Commits read: stock llama.cpp tag `b11556` = `a9d27ac693ff0a1d3cba449c912c2b891904a4c7` (`git ls-remote` of ggml-org/llama.cpp, Nov 26) and master
`e087c6c4e7bf6b773a6d3cf6c5bdd41fa6d9e2c1` (Nov 26); PrismML-Eng/llama.cpp `af30f919719e24a23334be39792e17d6cc9ac2b4`
(Nov 26). A pre-push review could check only `a9d27ac` and an older fork commit `0082ac24` (Oct 16); where it found
something different there, the row says so. *[est]* = an estimate, never measured; the same sentence gives its basis.
Every speed figure is an estimate until M0 replaces it. *[unverified]* = not checked by anyone; do not treat it as fact.
A builder should re-check every [read] line at the commit they build on: line numbers move.

## 1. Goal and non-goals

**Goal.** Make **stock llama.cpp's CPU backend** faster on ternary models stored as `Q2_0`, with output that matches
the unpatched build, and publish a benchmark anyone can rerun. The first target model is PrismML's
**Ternary Bonsai 2.5 27B**. The same kernels then serve every Bonsai 2 / 2.5 size and the project's own ternary
packs (§8, summarized).

Why this is worth doing:
- PrismML's model card has an "Inference Speed" section with GPU and Apple Metal rows only: no CPU row [read: model
  card README.md at the §2 commit].
- In stock llama.cpp, `Q2_0` on CPU is a one-row dot (`nrows = 1` in `type_traits_cpu`, `ggml-cpu.c` lines 234-238
  at `a9d27ac`) with no repack: a case-insensitive search for `q2_0` in `repack.cpp`, every `arch/*/repack.cpp` (arm, riscv,
  s390, x86) and `spacemit/` is empty at `a9d27ac` and at master `e087c6c` [read: both]. Prompt processing therefore runs as many small dot products.

**Non-goals.**
- No GPU code (CUDA, Metal, Vulkan).
- No new file format and no change to `Q2_0`'s on-disk layout. Files produced today must load unchanged.
- No standalone inference engine. The kernels live inside llama.cpp; the rest of the model (attention, the linear
  attention recurrence, sampling) stays llama.cpp's.
- No change to model quality: no re-quantization, no approximation of the math.
- No speculative decoding or MTP work (the draft-head `-mtp` files are out of scope).

## 2. Target model and files

Sources: the Hugging Face API (`/api/models/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/revision/main?blobs=true`) and the
repo's README.md and LICENSE, fetched Nov 26 [read]; the GGUF header of the Q2_0 file at that commit, read by an HTTP range
request of its first 16 MiB and parsed on Nov 26 (also read Nov 25) [read: header]. M0 re-checks all of it against the downloaded files.

| Item | Value |
|---|---|
| Repo | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` on Hugging Face; API reports not gated, not private [read] |
| Commit | `28a7093cc25bc151cc2b284c5570f12ce343fdcf` (main on Nov 26, 2026; last modified Nov 24 21:12Z) [read: API] |
| Primary file | `Ternary-Bonsai-2.5-27B-Q2_0.gguf`, 7,673,194,848 B, LFS sha256 `84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa` [read: API]. The card says Q2_0 runs on stock llama.cpp "from release b11556 onward" [read: card]; loading on `a9d27ac` is to be confirmed in M0 |
| Second file | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, 5,993,834,848 B, LFS sha256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` [read: API]. The card says PTQ1_0 runs on PrismML's fork and is "under upstream review (#29672 for the format and CPU, #29676 for CUDA)" [read: card]; the PR states themselves are [unverified] |
| Licence | Apache-2.0: card front matter `license: apache-2.0`, and LICENSE is the Apache License 2.0 text; `NOTICE.txt` (665 B, sha256 `b0b9b627d531fbd3d9d39946ffa61dd386d94878dac8f809daacb8c1d6227196`) carries the Prism ML and Qwen attribution. Anyone redistributing the weights keeps it [read] |
| Base model | Qwen3.8-27B (card front matter `base_model`); GGUF `general.architecture` = `qwen35` [read: header] |

**Model shape** [read: header]: 64 layers (`qwen35.block_count`); every 4th is full attention
(`full_attention_interval` 4: 16 layers, 4 KV heads, key/value length 256); the other 48 are Gated DeltaNet linear
attention (`ssm.conv_kernel` 4, `ssm.state_size` 128, `ssm.inner_size` 6144). 402 tensors are Q2_0
(type 42), 449 are F32. `prism.hadamard`: `version` 1, `block_size` 1024, `sign_mode` explicit, `sign_widths`
[5120, 6144, 17408], 401 names in `weight_names` (`output.weight` among them), `inverse_weight_names`
[`token_embd.weight`], `gdn_v_grouped` true. `token_embd.weight` and `output.weight` are both Q2_0, 5120 x 248320
[read: header]; the card says "The released weights are exactly ternary" [read: card].

**Weight format.**

- `Q2_0` block = 64 weights: one fp16 scale `d` and 16 bytes of 2-bit codes, value = (code - 1) * d, codes 00 = -1, 01 = 0, 10 = +1, 11 = +2 [read: `a9d27ac` `ggml/src/ggml-common.h` `block_q2_0` lines 187-192, `ggml-quants.c` `dequantize_row_q2_0` lines 439-455]. A ternary model should never use code 11 (to be confirmed on this file in M0). **The kernel must stay correct for code 11**, since Q2_0 is a general type.
- The card describes the weights as "Ternary g128 (FP16 group-wise scaling) in a blockwise Hadamard basis" [read: card]. In a g64 Q2_0 file each 128-group's scale should then appear in both of its 64-blocks [est; M0 checks how often adjacent scales are equal].
- Activation transform, from the header keys and the loader in §3: for each listed weight the graph computes `x <- s odot x` (explicit +/-1 signs per input width), then a normalized 1024-point Walsh-Hadamard transform blockwise along the input, before the matmul. The token table is stored rotated and un-rotated after lookup (`inverse_weight_names`).

## 3. What exists today

Read on the commits named in each row. Stock behaviour below is `a9d27ac` unless a row says otherwise.

`LICENSE` at `a9d27ac`, at master `e087c6c` and at the fork's `af30f91` (and `0082ac24`) is the MIT licence,
copyright 2023-2026 The ggml authors [read].

### Stock llama.cpp (`a9d27ac`)

| Piece | Where | What it does |
|---|---|---|
| Q2_0 type traits (CPU) | `ggml/src/ggml-cpu/ggml-cpu.c` `type_traits_cpu[GGML_TYPE_Q2_0]` lines 234-238 | `from_float = quantize_row_q2_0` (which calls `quantize_row_q2_0_ref`, `quants.c` lines 29-30), `vec_dot = ggml_vec_dot_q2_0_q8_0`, `vec_dot_type = GGML_TYPE_Q8_0`, `nrows = 1` [read] |
| Q2_0 dot, generic | `ggml/src/ggml-cpu/quants.c` `ggml_vec_dot_q2_0_q8_0_generic` lines 177-222 | One Q2_0 block (64) against two Q8_0 blocks. Per 32-block: integer sum, then `sumi += d1 * (float)sumi_block`. Once per 64-block: `sumf += d0 * sumi`. `assert(nrc == 1)`. On x86 this is the kernel that runs: `arch/x86/quants.c` has no `ggml_vec_dot_q2_0_q8_0`, and `arch-fallback.h` line 90 aliases the generic to the public symbol [read] |
| Q2_0 dot, Arm | `ggml/src/ggml-cpu/arch/arm/quants.c` `ggml_vec_dot_q2_0_q8_0` lines 222-294 | NEON table-lookup, shift, mask `0x03`, subtract 1, `ggml_vdotq_s32`, then `vmlaq_n_f32` of the four lanes by `d0 * d1` per Q8_0 block, and `vaddvq_f32` once at the end of the row. `assert(nrc == 1)`. Without `__ARM_FEATURE_DOTPROD`, `ggml_vdotq_s32` (`ggml-cpu-impl.h` lines 309-314) keeps the same total integer sum and uses a different per-lane grouping, so those lane FMAs are not the `vdotq_s32` FMAs [read] |
| Q2_0 dot, x86 on master | `e087c6c` `ggml/src/ggml-cpu/arch/x86/quants.c` `ggml_vec_dot_q2_0_q8_0` line 752 | Exists on master; absent from `arch/x86/quants.c` at `a9d27ac` (b11556). `assert(nrc == 1)`; body under `#if defined(__AVX2__)`, `#else` calls `ggml_vec_dot_q2_0_q8_0_generic`. No AVX-512 or VNNI branch inside that function [read: e087c6c lines 752-781]. (A review also found a fork branch `pr/q2_0-x86` `1ab5667e`, Jun 10, with an AVX-512-VNNI Q2_0 dot; that is not stock) |
| Repack | `ggml/src/ggml-cpu/repack.cpp` lines 4241-4335 and `arch/*/repack.cpp` | Registered templates include Q4_0, Q4_K, Q5_K, Q6_K, Q2_K, Q8_0 and Q1_0. A case-insensitive search for `q2_0` in `repack.cpp`, every `arch/*/repack.cpp` (arm, riscv, s390, x86) and `spacemit/` is empty at `a9d27ac` and at master `e087c6c` [read: both]. (Master's Hexagon HTP backend has its own Q2_0 tiled repack in `ggml/src/ggml-hexagon/htp-repack.cpp`, found by a later review; that is not the CPU path) |
| FWHT | `ggml/src/ggml-cpu/ops.cpp` `ggml_compute_forward_fwht` line 12331, impl at 12255; dispatched from `ggml-cpu.c` lines 1263-1264 when the MUL_MAT hint is `GGML_HINT_SRC0_IS_HADAMARD` and `use_ref` is false. `ggml-cpu.cpp` lines 453-457 accepts F32 src0, F32 dst, src1 F32 or F16 | Copies src1 into dst scaled by `1/sqrt(n)` (line 12290), then an in-place butterfly on dst. Size must be a power of two (line 12268). Rows are a static `ceil(nr/nth)` split (lines 12271-12273). The SIMD step is an FMA with -1, not a subtract (line 12323) [read] |
| Rotation metadata | `src/llama-model.cpp` `load_hparams_hadamard` line 2026 and `load_tensors_hadamard` line 2191; key strings in `src/llama-arch.cpp` lines 444-454 | Reads `prism.hadamard.{version,tied_output,block_size,transform,axis,sign_mode,sign_widths,sign_values,weight_names,inverse_weight_names,gdn_v_grouped}`. Version is 1 or 2, and version 2 if and only if `tied_output` (lines 2034-2035): version 1 forbids `tied_output`. `tied_output` also requires `output.weight` to be absent (lines 2037-2038) and `token_embd.weight` in `inverse_weight_names` (lines 2175-2183); the loader then adds `token_embd.weight` to the forward list, so the output matmul sees D then H. Transform must be `normalized-sylvester-walsh-hadamard`, axis `input-last-dimension`. Explicit signs are +/-1, each width a multiple of `block_size`, one vector per width (lines 2069-2097). Arch allowlist (lines 2103-2110): llama, qwen3, qwen3moe, qwen35, qwen35moe, qwen3next. Not qwen2. Stored matrix entries are `(-1)^{popcount(row & col)} / sqrt(block_size)` (lines 2275-2284). Comment at lines 2117-2118: `W_f = W*D*H`, and `W*x = W_f*(H*(D*x))` [read] |
| Applying it | `src/llama-graph.cpp` `build_hadamard_input` line 1584, called from `build_lora_mm` line 1619 | Signs via `ggml_mul`, then `llama_mul_mat_hadamard` (`src/llama-impl.h` lines 57-74): reshape to the block length, MUL_MAT against the stored matrix, set the FWHT hint. The cache key is `(input, rot)` only (line 1595). Signs are one vector per width, so q/k/v that share an input tensor and a width share one transform, and gate/up share one the same way [read] |
| Activation quantize | `ggml-cpu.c` lines 1354-1372 | The F32 activation is quantized to `vec_dot_type` (Q8_0: 32 values plus an fp16 scale) split along K on block boundaries, then a barrier. Those bytes do not depend on the thread count. The dots are not split along K [read] |

### PrismML's fork at `af30f91` (Nov 26)

For comparison and ideas. See §9 before copying code. The fork moves fast: an Oct 16 commit (`0082ac24`) that a
reviewer read had no `pq2_0` in `arch/arm/repack.cpp` and no `pq2_0_4x8_q8_K` symbol, so pin the fork commit in every benchmark.

| Piece | Where at `af30f91` | What it does there |
|---|---|---|
| PQ2_0 | `ggml/src/ggml-common.h` `block_pq2_0`, `QK_PQ2_0 128` (line 214) | Same 2-bit codes as Q2_0, one fp16 scale per 128 [read] |
| PTQ1_0 | `ggml/src/ggml-common.h` `block_ptq1_0`, `QK_PTQ1_0 128` (line 239) | 24 B of 5 trits per byte (120 values), 2 B of 4 trits per byte (8 values), fp16 scale: 1.75 bpw, lossless for g128 ternary (a 256-wide scale would straddle two groups) [read] |
| PQ2_0 single-row dots | Arm `arch/arm/quants.c` `ggml_vec_dot_pq2_0_q8_0` (line 354), `ggml_vec_dot_pq2_0_q8_K` (line 425); x86 `arch/x86/quants.c` `ggml_vec_dot_pq2_0_q8_0` (line 813), `ggml_vec_dot_pq2_0_q8_K` (line 4680) | Single-row kernels against Q8_0 or Q8_K: each asserts `nrc == 1` [read] |
| PQ2_0 repack | Generic: `repack.cpp` `ggml_gemv_pq2_0_4x8_q8_0_generic` (1589), `ggml_gemv_pq2_0_4x8_q8_K_generic` (2844), `ggml_gemm_pq2_0_4x8_q8_K_generic` (2883), `ggml_gemm_pq2_0_4x8_q8_0_generic` (2923); `repack<block_pq2_0, 8, 4>` (4692); traits for Q8_0 and Q8_K activations (5360-5361); layout `block_pq2_0x4 = block<2, 4>` in `repack.h` line 51 (4 rows; `repack<block_pq2_0, 8, 4>` interleaves 8 bytes). Arm: `arch/arm/repack.cpp` `ggml_gemv_pq2_0_4x8_q8_K` (5576) and `ggml_gemm_pq2_0_4x8_q8_K` (5712), `__aarch64__ && __ARM_NEON`; their helpers `pq2_q8k_gemv_rows` (5502) and `pq2_q8k_gemm_rows` (5607) both use `vdotq_s32` under `__ARM_FEATURE_DOTPROD`. x86: `arch/x86/repack.cpp` `ggml_gemv_pq2_0_4x8_q8_0` (6864) and `ggml_gemm_pq2_0_4x8_q8_0` (6996), each with its body only under `__AVX512F__ && __AVX512BW__ && __AVX512DQ__ && __AVX512VNNI__` | 4-row interleaved GEMV and GEMM. **No i8mm for PQ2_0:** `vmmlaq_s32` (SMMLA) appears in that Arm file (33 uses, e.g. in `ggml_gemm_q1_0_4x8_q8_0`, defined at 5381) but none in lines 5502-5750, the PQ2_0 helpers and functions [read]. Without AVX-512 VNNI, both x86 functions call their `_generic` versions (lines 6934 and 7061) [read] |
| PTQ1_0 dots | Arm `arch/arm/quants.c` `ggml_ptq1_0_decode_neon` (1595), `ggml_vec_dot_ptq1_0_q8_0` (1633). x86 `arch/x86/quants.c` `ggml_vec_dot_ptq1_0_q8_0` (648) with AVX-512BW+VNNI, AVX2 and SSE2/SSSE3 branches (helpers from line 603) | Decode trits to int8, then a dot. x86 is single-row. **Arm has a 2-row i8mm path:** under `__ARM_FEATURE_MATMUL_INT8` the trait sets `nrows = 2` (`ggml-cpu.c` lines 257-261) and the dot takes `nrc == 2` with `vmmlaq_s32` (SMMLA, lines 1689-1692); otherwise single-row. No `ptq1` in `repack.cpp`, `repack.h` or any `arch/*/repack.cpp` [read]. (At `0082ac24` the x86 kernel had only the SSE2/SSSE3 branch, per the review) |

PrismML publishes no CPU numbers (§1). The fork's CPU speed is unknown until M0 measures a pinned commit.

## 4. Kernel design

### 4.1 Where the code goes
All new code is in `ggml/src/ggml-cpu/`:
- `repack.cpp` / `repack.h`: a new repacked layout for Q2_0 and its registration in the CPU "extra buffer type"
  (the mechanism that already repacks Q4_0 at load time).
- `arch/arm/repack.cpp`, `arch/x86/repack.cpp`: the GEMV / GEMM micro-kernels per instruction set, with generic C
  fallbacks in `repack.cpp`.
- Optionally `ops.cpp` for the fused transform in §4.5.
No changes in `src/` (the model graph) are needed for Bonsai.

### 4.2 Data layout
- **Interleave R rows**: `block_q2_0xR` holds R consecutive rows' 64-weight blocks for the same input range, codes
  interleaved so one vector load feeds R rows. R = 4 (dotprod/AVX2) and R = 8 (i8mm, AVX-512) are the two
  candidates; pick by measurement.
- **Scales stay fp16 per 64-block**, stored as a contiguous R-vector per block step so they load in one go.
  If each g128 scale appears in two consecutive 64-blocks (§2 marks this [est] until M0 checks), a kernel **may** detect "pairs equal" at repack time
  and use a 128-wide inner step with one scale; it must fall back when they differ.
- **Codes stay 2-bit.** Expanding to int8 happens in registers (table lookup or shift/mask, then subtract 1).
  Do not store expanded int8 weights: that quadruples weight bytes and loses the point.
- Rows whose width is not a multiple of the block step, and tensors whose row count is not a multiple of R, keep the
  existing un-repacked path.

### 4.3 Activations
- **Reference-identical mode (required, the default):** quantize activations to **Q8_0 exactly as stock does**
  (same function, same 32-value blocks). The integer products then equal stock's; only float accumulation order can
  differ.
- A Q8_K activation path (256-value super-blocks, as Prism uses) is allowed only as an opt-in experiment and must be
  reported separately, since it changes the rounding of activations.

### 4.4 Micro-kernels by instruction set
| Target | GEMV (batch 1, decode) | GEMM (prompt, batch ≥ 4) |
|---|---|---|
| aarch64 with dotprod (`asimddp`) | `SDOT` over R = 4 interleaved rows | `SDOT` tiles, 4 rows × 4 columns |
| aarch64 with i8mm | as above | `SMMLA` (int8 2×8 · 8×2 → 2×2 per instruction), R = 8 rows × 4-8 columns |
| aarch64 with SVE/SVE2 | optional, after the above | optional |
| x86-64 AVX2 | `vpmaddubsw`/`vpmaddwd` with the usual unsigned-offset trick, or sign-folding of codes | same, register-blocked |
| x86-64 AVX-512 VNNI / AVX-VNNI | `vpdpbusd` | `vpdpbusd`, register-blocked |
Feature detection at runtime through ggml's existing CPU feature checks, with a generic fallback that gives the same
results.

Per 64-block step, per row, match one of the two stock orders when the builder wants bit-identity with that binary, and write down which order was built (see §5):

- Generic, which is also the x86 kernel at `a9d27ac` (`quants.c` lines 193-219): for each of the two Q8_0 blocks, `sumi += d_x * (float)isum32`, then once per Q2_0 block `acc += d_w * sumi`. One product `(float)isum * d_w * d_x` over the whole 64, with a single `d_x`, is a different number when the two activation scales differ.
- Arm NEON (`arch/arm/quants.c` lines 281-284): four float lanes, `vmlaq_n_f32` by `d_w * d_x` per Q8_0 block, one horizontal add at the end of the row. `vdotq_s32` and the emulated `ggml_vdotq_s32` (`ggml-cpu-impl.h` line 309) do not group lanes the same way, so a dotprod build and a non-dotprod build of stock are not bit-identical with each other.

A Q8_K activation experiment (§4.3) has its own order and matches neither of these.

### 4.5 The Hadamard step (optional milestone)
Today: sign multiply (one pass), FWHT (a scaled copy into the output, then a butterfly on that output), then Q8_0 quantize (one pass) per activation row. For a
5120-wide row that is three passes over 20 KB, small next to reading the weights [est: 5120 fp32 values are 20 KB; no profile was taken]. A fused
`sign → FWHT → quantize` kernel is only worth building if M0's profile shows these passes above ~3% of decode time.

### 4.6 Threading

Thread-invariance is achievable. It is not what the generic MUL_MAT chunker does.

- Each output value is reduced by one thread, in one fixed order, so the stored result does not depend on the thread count. This is a requirement (§5).
- Do not use the generic MUL_MAT chunker for an R-row kernel. In `ggml-cpu.c` lines 1416-1440 the chunk size starts at 16, or 64 when `nr0 == 1` or `nr1 == 1`. When `nchunk0 * nchunk1 < nth * 4`, or the machine is NUMA (lines 1433-1437), it sets `nchunk0` to `nth` or to 1. `dr0` is then not a multiple of R, and it changes with `nth`. If the R-row kernel and the remainder kernel accumulate differently, the same row can take different kernels at 1, 4, 10 and 20 threads, and §5.2 fails.
- Follow the repack row split (`repack.cpp` lines 4765-4768, and the same round-up at lines 4884-4886). Round the start and the end of the row range up to `NB_COLS` (this design's R) and clamp the end to the row count. Each aligned group of R rows must be handed to the same kernel at every thread count. The tail (`nrows % R`) stays on one remainder kernel. After any write to `nchunk0`, recompute `dr0`. The clamp at lines 4741-4742 can lower `nchunk0` and does not recompute `dr0`; recompute `dr0` after that clamp in the new code.
- Quantizing the activation may stay split along K on Q8_0 block boundaries (`ggml-cpu.c` lines 1354-1372). Those ranges partition the row, so the quantized bytes do not depend on `nth`. Do not split a dot accumulator along K. Repack's own quantize (`repack.cpp` lines 4696-4705) already quantizes whole rows and splits across activation rows.
- Put the new kernels on the repack extra buffer type. Stock Q2_0 does not take the llamafile short-circuit: `GGML_LLAMAFILE` defaults on (`CMakeLists.txt` lines 165-166), and `ggml/src/ggml-cpu/llamafile` has no Q2_0 at `a9d27ac`, so `llamafile_sgemm` returns false and the generic path runs (`ggml-cpu.c` lines 1301-1326 and 1386-1407).

## 5. Correctness bar

All checks run on CPU. "Reference" = the unpatched build of the same llama.cpp commit, same file, same settings.

1. **Unit level:** `test-backend-ops -o MUL_MAT` passes for Q2_0 on every new path. The `-o` filter exists at `a9d27ac` (`tests/test-backend-ops.cpp` line 12968). Stock already builds some Q2_0 MUL_MAT cases (around lines 10717-10724) and does not build this width list. Add cases for widths 896, 4864, 5120, 6144, 17408 and batch sizes 1, 2, 3, 7, 8, 32, 512. Also a repack round-trip test (repack then
   dequantize equals plain dequantize, byte for byte) and a forced-generic-fallback test.
2. **Thread invariance:** greedy output and the logits of the first 64 positions are **bit-identical** at 1, 4, 10
   and 20 threads (or the machine's core count).
3. **Against the reference:**
   - Greedy tokens **identical** to the reference on a fixed prompt set: 32 prompts (code, tool calls, prose) x 256 new tokens, `--temp 0`, same seed, single sequence. The prompts are not part of this spec. The report must publish the prompt file and its sha256, or an outsider cannot rerun this bar. Any differing prompt is examined position by position;
     a difference is accepted only if it starts at a near-tie (top-2 logit gap below 1e-3) and is listed in the
     report.
   - `llama-perplexity --kl-divergence` against the reference's saved logits on a fixed text of at least 64 chunks of 512 tokens: mean KL <= 1e-4 and the same top token at >= 99.5% of positions. `--kl-divergence` and `--kl-divergence-base` exist at `a9d27ac` (`common/arg.cpp` lines 2508-2515). The text file is not part of this spec; the report must publish it and its sha256. For scale, the card reports stock vs PrismML's runtime on an H200 at mean KL 3.6e-4 and 99.3% same top token [read: card].
   - If the builder keeps stock's float accumulation order exactly, the bar becomes bit-identical logits; say which
     mode was built.
4. **No regression elsewhere:** the full `test-backend-ops` CPU suite passes.

## 6. Benchmark protocol (written so anyone can rerun it)

- **Builds:** the same llama.cpp commit twice, unpatched and patched, CPU-only: `cmake -B build -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release` (state the compiler and version). `CUDA_VISIBLE_DEVICES=""` does not turn off Metal or Vulkan; the cmake flags are what keep those backends out. Plus PrismML's fork at a pinned commit, CPU-only, as the second baseline. Pin the fork's commit (§3 read `af30f91`).
- **Files:** the Q2_0 file (stock and patched builds) and the PTQ1_0 file (fork only; also PQ2_0 if wanted), pinned
  by sha256 as in §2.
- **Command:** `llama-bench -m <file> -ngl 0 -t <T> -p 512 -n 128 -r 5 -o json`, plus `-p 2048` once, with
  T = all performance cores and T = all cores. GPU builds must not be used; on a machine with a GPU set
  `CUDA_VISIBLE_DEVICES=""`.
- **Order:** `-r 5` is llama-bench's own repetition count (five runs inside one process; the flag is `-r` / `--repetitions` at `a9d27ac`, `llama-bench.cpp` line 434). For each thread count, run that command once per build in the order A, B, C and then once per build in the order C, B, A. That is the order swap. It is not five further outer loops on top of `-r 5`. Report median and spread. Nothing else heavy runs on the machine (state the check used).
- **Report:** CPU model, cores, RAM size and type, OS and kernel, compiler, each commit, each file's sha256,
  `llama-bench` JSON, and a memory-bandwidth figure from a standard tool (e.g. a STREAM-style triad) so readers can
  see how close decode is to the bandwidth limit.
- **Baselines to beat:** the faster of (stock Q2_0) and (PrismML fork, best of PQ2_0 / PTQ1_0) on each measure.
- **Win condition for the PoC:** prompt processing (pp512) at least **20% faster** than that faster baseline, with
  token generation (tg128) not slower. Decode is mostly limited by memory reads, so expect smaller decode gains:
  **[est, not a measurement]** 1.1-1.5x vs stock on decode, and 1.5-3x on prompt processing. Basis: no timing was run. The decode band is a qualitative reading of a memory-bound kernel whose traffic is on the order of the weight file in §2. The prompt band is a qualitative reading of replacing `nrows = 1` dots with a GEMM. M0 replaces both numbers.
- **Hardware:** an aarch64 box with i8mm (our reference: NVIDIA GB10, 20 Arm cores, Cortex-X925 + A725 by our recollection, to be
  confirmed by `lscpu` in M0; 128 GB unified memory; any recent Arm server, Apple M2 or later, or Graviton 3/4 also fits) and one x86-64 box with
  AVX2 (AVX-512 VNNI if available). The 27B needs about 10 GB of RAM at short context **[est: the 7.67 GB file in §2 plus short-context state; not measured]**.


## 7. Milestones

| # | Milestone | Done when | Size [est] | GPU? |
|---|---|---|---|---|
| M0 | Baseline and profile | §6 benchmark of stock and the fork on the Q2_0/PTQ1_0 files, plus a `perf` profile of decode and pp512 split into matmul / FWHT / quantize / attention / recurrence | 1-2 days | No |
| M1 | Repacked Q2_0 GEMV, Arm dotprod | Unit tests and §5 checks pass; decode measured | 3-4 days | No |
| M2 | Q2_0 GEMM, Arm i8mm | Same; pp512 measured | 3-5 days | No |
| M3 | x86 AVX2 and AVX-512 VNNI | Same on x86 | 3-5 days | No |
| M4 | Fused sign + FWHT + quantize (only if M0 shows > 3%) | Same | 2-3 days | No |
| M5 | Benchmark report and upstream PR | §6 report published with the PR | 2-3 days | No |
| M6 | The project's own packs (§8, summarized) | Converter + allowlist PR; a 0.5B pack measured on CPU | 3-5 days | No |
| (later) | PTQ1_0 repack, once #29672 lands upstream | Same bars | 1 week | No |

Total for M0-M5: about 2-4 weeks for one builder [est: the day counts in the table above, not a timed build]. A standalone engine for this model instead would be 4-8
weeks, since it would have to reimplement the hybrid architecture [est: that reimplementation, not a timed build].

## 8. How the project's own models plug in later (M6) (summarized in this public copy)

The project also trains ternary versions of Qwen2.5-Coder-0.5B in a private repository. The original section
described that repository's pack format file by file; it is summarized here:

1. **Converter** to GGUF: each rotated linear becomes `Q2_0` with code = trit + 1 and the same fp16 group-128 scale bits
   copied into both 64-blocks (bit-exact dequant; do not re-quantize with `quantize_row_q2_0`, which recomputes amax
   per 64-block). `prism.hadamard` version 1, `block_size` 128, explicit signs per input width, GGUF tensor names
   (`blk.{i}.attn_q.weight` etc.) in `weight_names`; the token table is not rotated and is not in `weight_names`.
2. **Allowlist change:** add `LLM_ARCH_QWEN2` to the architecture switch in `load_hparams_hadamard`.
3. **Check:** llama.cpp CPU logits vs a dense reference scorer on fixed rows: top-1 agreement and KL.
4. **Constraint for the trainer:** rotation blocks must be a power of two that divides every input width, with one
   sign vector per width, or the stock runtime can't load the result.

## 9. Release form and licences

- **Form:** (a) a pull request to `ggml-org/llama.cpp` with the CPU kernels, tests and the benchmark table;
  (b) a separate small PR for the QWEN2 allowlist line with its test; (c) a public benchmark repo with the scripts,
  pinned commits, file digests, raw JSON and the §5 receipts.
- **Licences:** llama.cpp (`a9d27ac`, master `e087c6c`) and PrismML's fork (`af30f91`) are MIT, copyright 2023-2026
  The ggml authors [read]. The Bonsai 2.5 27B weights are Apache-2.0, with a `NOTICE.txt` to keep on redistribution (§2) [read]. New kernel code is MIT, as
  llama.cpp requires. Write it fresh against stock types; if any code is
  taken from the fork, keep its MIT notice and say so in the PR. The benchmark repo links to the model rather than
  redistributing it.
- **Before opening anything public:** check llama.cpp's open PRs for overlapping work (Q2_0 repack, #29672 PTQ1_0
  CPU) and its contribution guide. Do not open a public PR, and do not publish the benchmark repo, until the person who assigned this work has agreed to that specific release.


## 10. What a builder needs

- **No GPU, at any milestone.**
- An aarch64 machine with dotprod and i8mm, ≥ 16 GB RAM (≥ 32 GB comfortable), ~30 GB free disk, a C/C++
  toolchain and CMake; network access to clone llama.cpp and download the two GGUF files (~13.7 GB). An x86-64
  machine with AVX2 for M3.
- No internal machine pool is required. A builder with the machines in the previous bullets can run every milestone.

## 11. Risks and open questions

- **Decode is bandwidth-limited.** **[est]** If a token reads about the whole weight file, that is about 7.7 GB for the Q2_0 file and about 6.0 GB for the PTQ1_0 file, from the byte sizes in §2 (7,673,194,848 and 5,993,834,848). No bandwidth counter was read. On CPU the decode gain may be small. The headline result is likely prompt processing. That last sentence is the same qualitative reading, not a timed result.
- **Upstream overlap.** Someone may already be adding Q2_0 repacking or PTQ1_0 CPU kernels (#29672). Check first;
  build on it rather than compete.
- **Bit-identity with stock** may be impossible without copying stock's exact float order, which can cost speed.
  §5 allows near-tie differences with a written report.
- **The fork is a moving target.** Pin its commit in every benchmark.
- **Code 11 (+2) in Q2_0:** kernels that assume ternary-only codes would be wrong for general Q2_0 files. Support it,
  or detect ternary-only tensors at repack time and fall back otherwise.
- **x86 hardware:** name the x86-64 box in the M3 report. This spec does not record one.
- **Open:** is R = 4 or 8 better on GB10; does the A725 cluster help or hurt with all-core runs; is Q8_K activation
  worth an opt-in mode.

## Appendix

The scope order to build is repacked GEMV, then GEMM, then the fused transform, then the QWEN2 allowlist PR. The acceptance bars are §5 and §6.

## Errata (public copy)

1. **§3, "Q2_0 dot, x86 on master" row:** at `e087c6c`, `ggml_vec_dot_q2_0_q8_0` (`arch/x86/quants.c` line 752) has no
   VNNI `#if` in its own body, but it calls the inlined helper `q2_0_dot_32_avx2` (line 719), which uses
   `_mm256_dpbusd_epi32` under `__AVX512VNNI__ && __AVX512VL__` and `_mm256_dpbusd_avx_epi32` under `__AVXVNNI__`
   (from ggml-org/llama.cpp#26348, merged Nov 15, 2026). So VNNI is used on master; "no VNNI branch" is true of the
   function body only.

## Redactions (public copy)

- Opening paragraph: the pointer to a private scoping note was removed.
- §1, §7: "this repo's own packs" now reads "the project's own packs".
- §5: "not in this repo" now reads "not part of this spec" (two places).
- §8: file-by-file references to the private training repository were replaced by a summary.
- §10: the sentence about read access to the private repository was removed.
- Appendix: the sentence about an earlier private brief was removed.
