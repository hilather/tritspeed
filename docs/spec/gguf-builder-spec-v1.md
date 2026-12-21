# tritspeed GGUF builder: packer, converter and extras (spec v1.1, 2026-12-21)

**For Neon.** Matt asked for this. Build it in the public MIT repo github.com/hilather/tritspeed, as PRs against the
current tip (PR 53 head `d68fe66`, patch set on llama.cpp b13085 `aa16847d`). Start with Part A (the packer), and open
Part B (the converter) as a separate PR after A merges. Part C (corrections, pruning, routers and LoRA) comes after A.
Its packer-only items can go in A's follow-up PR, and its engine items are their own PRs. Commit this spec as `docs/spec/gguf-builder-spec-v1.md` in
the first PR.

Licences: tritspeed is MIT. Write everything fresh or take it from llama.cpp (MIT) or from Matt's own research repo
code named below. Do not copy code from TensorFold, tritspeed-android or anything else under AGPL. That includes
TensorFold's `ts_pack.py`, which one of our exporters uses as its decoder.

## 1. Goal

There are two tools that end in the same file:

- **`tritspeed-pack`** takes a model whose weights are already ternary and writes a GGUF that stores them in
  tritspeed's own types. The ternary sources are PrismML Ternary Bonsai, BitNet-style releases, and our own
  conversions.
- **`tritspeed-convert`** takes a normal model, makes it ternary with the no-training *twinplane* recipe, and hands
  the result to the packer.

The model architecture comes from llama.cpp in both tools, so neither has an architecture table of its own. Any
architecture the pinned llama.cpp can convert and run is in scope.

## 2. What exists today (read these first)

**Types.** These are in `patches/0010-ggml-add-TritSpeed-v2-types-...patch`, in `ggml-common.h`, `ggml-quants.c` and
`ggml.c`:

| type | id | weights per block | bytes | layout |
|---|---|---|---|---|
| `ts_ptq1_0` | 203 | 128 | 28 | `qs[26]` then fp16 `d`. `qs[0..15]`: byte m, base-3 digit n (most significant first) holds weight 16n+m. `qs[16..23]`: weight 80+8n+m. `qs[24..25]`: 4 digits, weight 120+2n+m. The code is trit+1. A byte stores `(v*256+242)/243` (the 4-digit bytes store v·3 first). Decode is `t = ((uint8)(q*3^n) * 3) >> 8` minus 1, times d |
| `ts_ptq2_0` | 204 | 128 | 56 | two `ts_ptq1_0` blocks (plane 1, then plane 2), each with its own fp16 scale. Decode is p1 written, then p2 accumulated in float32 |
| `ts_tq2_0` | 206 | 256 | 108 | two planes, TQ1-style, MiniCPM5 (patch 0032) |
| `ts_tp2_0`, `ts_lm9`, `ts_lm16`, `ts_v5_ple` | 202, 200, 201, 205 | | | legacy, 9-level, 16-level and the n-gram table. These are not ternary and are out of scope |

The reference code is `quantize_row_ts_ptq{1,2}_0_ref`, `dequantize_row_ts_ptq{1,2}_0`,
`ggml_ts_pack_ptq1_0_block` and `ggml_ts_dequant_ptq1_0_block`. The registry string that the reader validates is the
`tritspeed.type_registry` JSON. Its writer copy is `TS_GGUF_TYPE_REGISTRY_JSON` in
`tools/export_minicpm5_tritspeed_gguf.py`, and its reader is in the `gguf.cpp` hunk of patch 0010.

**Finding.** PrismML's fork (`af30f919`) has a `PTQ1_0` (id 143, group 128). Its `dequantize_row_ptq1_0` walks 16-
then 8-byte stages and then 2 `qh` bytes of 4 trits, and the fp16 `d` comes last. That reads as the same byte layout
as `ts_ptq1_0`, which would make Prism's PTQ1_0 a relabel to 203. Confirm this with a test, and do not assume it.
Prism's `PQ2_0` (id 142) is 2-bit codes with one fp16 scale per 128.

**Rotation, two mechanisms already exist:**

1. **Stock `prism.hadamard.*`** is in b13085 itself: `src/llama-model.cpp` around line 2215 and `src/llama-graph.cpp`
   `build_hadamard_input`. For every name in `weight_names`, the graph applies signs D and then a normalized
   Sylvester-Hadamard H to the matmul input, blockwise with one power-of-two `block_size` for the whole file. Sign
   mode is `identity` or `explicit`. It works through `build_lora_mm` and `build_lora_mm_id`, so it covers expert
   tensors (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, `ffn_gate_up_exps`). Archs are allowlisted: lfm3,
   llama, qwen3, qwen3moe, qwen35, qwen35moe and qwen3next. **qwen4exp, minicpm5_moe and bitnet are not on the
   list.**
2. **tritspeed `tritspeed.rot_*`** is in patch 0011. It has `rot_mode`, `rot_in_dim` and `rot_mid_dim`, and I8
   tensors `tritspeed.rot_in_signs` and `tritspeed.rot_mid_signs` with sha256 keys. Only the `split_gear_fused`
   MoE layout uses it (qwen4exp, minicpm5, glm5next), and it allows separate input and mid block sizes.

**Split-gear layout** (patches 0011, 0033 and 0045) gives each expert its own type. Per layer:
`blk.N.ffn_gate_up_exps.{ptq1_0|ptq2_0}` and `blk.N.ffn_down_exps.{...}` hold the experts of each gear stacked.
`blk.N.ffn_exp_map` is I16 [2, n_expert] with `(gear id << 12) | slot`. Row 0 is gate_up and row 1 is down. PTQ gears
need exactly one gate_up slice (`ne[1] == 2`).

**Existing writers, all model-specific and each with its own GGUF writer:**

- tritspeed `tools/export_minicpm5_tritspeed_gguf.py` (`GGUFWriter`, `verify_exported_gguf_lossless`).
- Matt's research repo (private) `tools/qwen4-ora-lab/export_ts_ptq.py`. It has `encode_ptq1_0`, `rows_to_blocks`,
  `layer_records`, `GgufIn` and `write_gguf`. It copies a body GGUF byte for byte and swaps in the expert tensors,
  and it is the twinplane Qwen4 writer.
- `tools/brew3bit/qwen4/export_qwen4_tritspeed_gguf.py` (9- and 16-level mixes, not ternary).

Matt will paste or attach `export_ts_ptq.py` and the converter files from Part B, because that repo is private.

## 3. Part A: `tritspeed-pack`

### 3.1 Inputs (three kinds, picked automatically)

1. **A float GGUF from stock `convert_hf_to_gguf.py`** (pinned b13085, `--outtype f32`, or bf16 when the source
   scales are bf16). This is how BitNet-style and other "ternary values stored as floats" releases come in. The stock
   converter has already done the architecture work: names, q/k row permutes, expert stacking, gate/up fusion. The
   packer then finds the ternary groups. A 128-group is ternary when its values are exactly in {-s, 0, +s}. Then
   s = max|w| and t = w/s, and both are exact.
2. **A GGUF already in a ternary type:** stock `Q2_0` (g64), `TQ1_0`, `TQ2_0`, Prism `PQ2_0` / `PTQ1_0`. Decode the
   trits with that type's own rules and repack. Keep every key, including `prism.hadamard.*`.
3. **A body GGUF plus a plane file** (§3.4), which is what Part B writes. Any other tool that has planes and
   scales can write one too.

### 3.2 Mapping scales onto one fp16 scale per 128

These rules are in the order the packer applies them:

- **The group is 128 and lies along the row (ggml `ne[0]`, the input dimension):** exact.
- **The group is coarser** (256 in TQ1_0/TQ2_0, per row as in BitNet per-channel, or per tensor): repeat the scale
  in every 128-block. This is exact, and it costs at most +0.06 bpw over TQ1_0.
- **The group is finer than 128** (Q2_0 g64, g32): this is exact only where the two 64-scales of each 128 are equal.
  The packer checks every pair. Bonsai's card says it is g128 stored as g64. If any pair differs, that tensor
  **keeps its source type**: it is copied byte for byte, logged, and counted in the report. Do not add a new type in
  v1. Add one only when a real model needs it, as its own patch with kernels.
- **The scale is not exactly fp16** (an fp32 or bf16 value outside fp16's grid, or under- or overflow): round to
  fp16, report the max relative error per tensor, and refuse unless `--allow-scale-rounding` is set. Never silent.
- **Anything that is not ternary:** Q2_0 code 3 (+2), more than 3 values in a group, zero points, scales along the
  output axis that are not constant per row, or a row width not a multiple of 128. That tensor keeps its source type
  and the report says so. `--strict` turns this into a refusal.

### 3.3 Output layouts

- **Uniform (default):** stock tensor names, one type per tensor. One-plane tensors are `ts_ptq1_0` and two-plane are
  `ts_ptq2_0`. If a layer mixes one- and two-plane experts and the arch has no split-gear path, pad the one-plane
  experts to `ts_ptq2_0` with an all-zero plane 2 (scale 0). The decode stays identical and it runs everywhere.
  Rotation goes in `prism.hadamard.*` (identity or explicit signs).
- **Split-gear (`--layout split-gear`, qwen4exp, minicpm5 and glm5next only):** per-expert gears as in §2, with
  rotation in `tritspeed.rot_*`. This is the layout for twinplane, where 20% of experts are one-plane and stored at
  1.75 bits. It is also required when the input and mid rotation block sizes differ (the Dec 11 r2048/r256 recipe).
- Write `tritspeed.format_version` = 2, `tritspeed.type_registry` (only the types used), and
  `tritspeed.builder` = tool name, version, git sha and source sha256s. Set `general.alignment` = 16384 by default
  (SSD offload).
- Write through stock **gguf-py** (`GGUFWriter`, `raw_dtype`), not a new writer. That needs the gguf-py patch in
  §3.6.

### 3.4 Plane file (the handoff format between B and A; `*.tsplanes.safetensors`)

One safetensors file with a JSON header `__metadata__["tritspeed.planes"]`. The header holds the version, the
source model id and revision, the rotation (`none` or `hadamard`, `block_in`, `block_mid`, signs `identity` or the
name of an I8 tensor) and the recipe record. For each converted weight, under its **GGUF** name:

- `{name}.p1`: uint8, 2-bit codes (t+1), 4 per byte, low bits first, shape `[..., rows, cols/4]`.
- `{name}.s1`: fp16 `[..., rows, cols/128]`.
- `{name}.p2` and `{name}.s2`: optional.
- `{name}.planes`: uint8 `[n_expert]`, 1 or 2, for 3D expert tensors.

Weights are stored in the rotated basis. The packer never re-solves anything. It only moves trits and scales.

### 3.5 Checks (every run, on by default)

1. **Bit-identical read-back.** Every tensor the packer writes is decoded by ggml's own `to_float` for its type. Use
   a small C tool `ts-gguf-check`, built like `tools/ts-logits.cpp` against the patched ggml (`gguf_init_from_file`
   plus `ggml_get_type_traits(t)->to_float`). The decoded floats are compared **bit for bit** with the expected
   values: trits × fp16 scale, with plane 1 then plane 2 accumulated in float32, the same order as the decoder.
   Any mismatch fails the run.
2. **Source fidelity.** The same decode is compared with the source's own decode: the source type's `to_float`, the
   float GGUF values, or the plane file's dequant. It is bit-identical unless §3.2 rounding was allowed, in which case
   the report shows the max relative error.
3. **Load and run.** The tritspeed build loads the file and greedy-decodes 32 tokens on 4 fixed public prompts. Run
   it on CPU, plus CUDA, Metal or Vulkan if present. Report top-1 agreement and KL against the float reference (the
   input float GGUF, or `--reference-out`, which writes the same model with the ternary tensors as F32). This step
   reports numbers. Only a load failure or NaNs fail it.
4. The report (JSON plus a short text) lists per-tensor type in and out, bpw, rotation, kept-as-source tensors with
   the reason, and the sha256 of the output.

### 3.6 Patches to add to the patch set

- **gguf-py:** add 200–206 to `GGMLQuantizationType` and `GGML_QUANT_SIZES`, plus numpy `quants.py` classes for
  `TS_PTQ1_0`/`TS_PTQ2_0`: dequantize, and pack-from-trits. Pack-from-float is not used by the packer.
  `GGUFReader` can then read our files.
- **llama:** add qwen4exp, minicpm5_moe and bitnet to the `prism.hadamard` allowlist. Do this only after checking
  that every weight kind listed goes through `build_lora_mm` or `build_lora_mm_id` in that arch's graph. BitNet's
  per-tensor scale tensors and qwen4exp's MTP/nextn path need the check. Add a test that a rotated and an unrotated
  tiny model give the same logits.

### 3.7 Code moves

- New `tools/ts_gguf/`. It contains `formats.py` (pack/unpack for ptq1/ptq2 and readers for Q2_0, TQ1_0, TQ2_0, PQ2_0
  and Prism PTQ1_0), `pack.py` (CLI), `planes.py`, `report.py`, and `ts-gguf-check.c`. Port `encode_ptq1_0` and
  `rows_to_blocks` from `export_ts_ptq.py`. Port the body-copy and swap idea from its `write_gguf`, rebuilt on
  gguf-py.
- `tools/export_minicpm5_tritspeed_gguf.py` stays. Switch its writer to `tools/ts_gguf` in a follow-up, so we keep
  one writer.
- Stays in the research repo: brew3bit 9/16-level exporters, n-gram table tools and anything that reads our private
  checkpoints' pickle formats. Matt's side converts those to a plane file.

### 3.8 Tests (CPU only, in CI)

These are synthetic tiny models, built in-test with no downloads:

- (a) A float GGUF with ternary groups, dense llama-arch, unrotated and rotated with block 128.
- (b) Q2_0 with equal pairs, giving ts_ptq1_0, and with one unequal pair, which keeps Q2_0.
- (c) TQ1_0 and TQ2_0 to ts_ptq1_0.
- (d) Prism-layout PTQ1_0 bytes, checking the relabel claim byte for byte.
- (e) A plane-file MoE with mixed planes, uniform (padded) and split-gear on a tiny qwen4exp.
- (f) Every refusal path.

All of them run checks 1 to 3. Reuse `tests/e2e_qwen4_synth.py` and `scripts/test-e2e-synth.sh` where they fit.

### 3.9 Real-model acceptance (we run these and report)

- Ternary Bonsai 2.5 27B: Q2_0 and PTQ1_0 files to ts_ptq1_0, with greedy output matching the source file on the
  same build.
- One BitNet b1.58 release through route 1.
- The twinplane Qwen4 plane file (Matt's side makes it) through split-gear. Its decoded experts must be bit-identical
  to the file our current exporter wrote. We score it on our side.

## 4. Part B: `tritspeed-convert` (after A)

### 4.1 Recipe (twinplane, untrained; on Qwen4 it matched the parent on our private coding benchmark at 3.15 expert bits)

- Routed experts only. The body and everything else are copied from the source GGUF at its own type.
- Rotation is an unsigned H128/√128 blockwise on the gate/up input and on the down input. That is
  `prism.hadamard` with block_size 128 and identity signs.
- Two ternary planes per row, each with its own fp16 scale per 128 weights.
- Per-expert GPTQ, with each expert's Hessian shrunk toward the layer mean (empirical Bayes, `shrink_n0` 64). Both
  planes are solved together. Init is `fit_2p_init_scales_batch`.
- Scale polish: keep both `diag_h_legacy` (the measured champion) and `full_h`. The default is the champion.
- Per-expert Bussgang gain folded into the down scales of both planes (prior 32 tokens, clamp 0.90 to 1.18).
- One-plane share: per layer, the `--one-plane-share` (default 0.20) of experts with the lowest
  `drop_sum = Σ_t w_te² ‖f_2p(x_t) − f_p1(x_t)‖²`. Their plane-1 scales are refit by weighted least squares, with
  their own Bussgang gain (clamp 0.90 to 1.30).
- Calibration: 32,768 tokens (32 × 1024) of **public** text supplied by the user. The documented default is half
  WikiText-2 train and half `iamtarun/python_code_instructions_18k_alpaca`. The tool never ships calibration text.

### 4.2 Capture without per-architecture forward code

Add a C++ tool `llama-ts-capture` (MIT, modelled on llama.cpp's `tools/imatrix` callback). It runs the float source
GGUF over the calibration tokens, and for each routed-expert `MUL_MAT_ID` it records the input rows (`src1`, the
gate/up input) and the expert ids. From one graph node it reads the final routing weights, and the per-arch file
names that node. It writes per layer X `[N, d_in]` bf16, topk ids and weights. For Qwen4 that is about 134 MB per
layer. The converter recomputes the down input from X and the float experts.

Capture is from the parent and is not sequential, the same as the measured recipe.

### 4.3 Per-architecture file (`tools/ts_convert/archs/<arch>.json`, a few lines each)

Each file holds:

- Which GGUF tensors are experts: separate gate/up or fused gate_up, and the down tensor.
- The routing-weights node name and the expert count / top-k keys.
- Whether split-gear is supported.
- The default one-plane share.

Start with qwen4exp. Then add qwen3moe/qwen35moe (uniform layout, prism.hadamard) and minicpm5_moe.

### 4.4 Code moves (Matt's research repo to tritspeed)

From `tools/qwen4-ora-lab/qwen4_convert.py`, port the arch-free math into `tools/ts_convert/recipe_twinplane.py`.
It works on `W [E, out, in]`, X and topk, and nothing else:

- `get_h128`, `apply_h128`, `rot_in` / `rot_mid`
- `fit_2p_init_scales_batch`, `cholesky_hinv_batch`
- `_polish_group_scales_h`, `_polish_group_scales_full_h`
- `block_gptq_2p_batch`
- the Bussgang fold inside `convert_and_bussgang_layer`
- `compute_rung1b_sensitivity_and_refit`
- `_sort_tokens_by_expert`

**Stays in research:** the Qwen4 forward and capture (`qwen4_data_and_capture.py`, replaced by
`llama-ts-capture`), Drive sync, neuron split (rung 2), rung 3 training, the lm9 mode, knowledge-calibration builders,
eval and scoring, `tools/moe-routed-planes/` (MiniCPM5 research).

The output is the §3.4 plane file, and then `tritspeed-pack` runs.

### 4.5 Limits to state in the README

- The architecture must be one the pinned llama.cpp converts and runs.
- The converter needs a CUDA GPU with room for one layer's experts in fp32 plus X. Qwen4 took about 2 to 4 h on an
  A100.
- Dense (non-MoE) conversion with the same math is a later option. It is untested for quality, and untrained
  one-plane dense models were weak in our tests.

### 4.6 Acceptance

- On Qwen4 with the same capture, each layer's decoded experts are within 1e-3 relative L2 of our Dec 10 checkpoint
  (`ckpt_rung1b_sensitivity_p1refit.pt`, s0.200). We score it on our side.
- There is a tiny synthetic MoE end-to-end test on CPU in CI.

## 5. Part C: corrections, pruned experts, routers and LoRA

These are the extra pieces our phone builds carry beside the ternary experts. Today we can only read those builds as
merged 8-bit files. This part makes them first-class in the ternary file. Each item says whether it is packer-only or
needs new engine code. "Engine" means the tritspeed llama.cpp patch set (CPU and GPU backends), and the phone engine
then ports it.

The plane file (§3.4) gets optional extra entries for the per-expert items, so one file carries everything from the
converter or the training side to the packer.

### 5.1 Mixed one-plane and two-plane experts per layer, including "sink" experts

This includes sink experts kept on two planes inside a mostly one-plane layer.

- **Packer-only.** This is §3.3: split-gear on qwen4exp, minicpm5 and glm5next, or uniform with zero-padded plane 2
  elsewhere. The per-expert plane count comes from `{name}.planes`.
- The padded form costs memory, because one-plane experts are stored at 3.5 bits. On the phone, use split-gear.

### 5.2 Pruned experts (keep lists)

The plane file gets `blk.N.keep`: uint8 `[n_expert]`, where 1 means kept.

- **Same kept count in every layer: packer-only.** Remove the dropped experts from every expert tensor. Remove their
  rows from the router (`ffn_gate_inp`) and from any selection bias (`exp_probs_b`). Set `<arch>.expert_count` to
  the kept count, and keep the original expert ids in `tritspeed.expert_keep.<N>` (I32 tensor) for traceability.
  - This gives the same function as masking the dropped experts before top-k when the arch renormalizes the top-k
    weights. Read the arch's own norm flag from the GGUF and test it; do not assume it for Qwen4.
  - When the arch does not renormalize, the router softmax over a subset changes the weights. Then the packer refuses
    unless `--allow-reweight` is set, and the report says so.
  - The load-and-run check (§3.5) compares against a float reference with the same experts masked.
- **Different kept counts per layer: engine code**, because `expert_count` is one value for the whole model. Add an
  optional per-layer I32 tensor `blk.N.ffn_exp_keep` (the original ids of the kept experts), and let the expert
  tensors hold only the kept experts. In the router, before top-k, the engine gathers the logits of the kept rows,
  or masks the rest to -inf.
  - The change is small and sits before top-k in `build_moe_ffn` and `build_ts_moe`.
  - Check tritspeed-android first: if its engine already masks pruned experts, port that behaviour. Do not copy its
    AGPL code.

### 5.3 Per-expert correction terms

These are small low-rank or binary corrections added to some experts' outputs: rank 32, 12 to 45 KB each, often on
one-plane experts. A correction cannot be merged into a ternary weight without breaking ternary, so it has to stay a
separate term at run time.

- **Use PR 54's names and runtime first.** PR 54 ("peel", V2-38) already adds per-expert FP16 low-rank
  correction tensors and their runtime on CUDA, CPU and Metal:
  - tensors `blk.N.ffn_{gate,up,down}_exps_lr_a` / `_lr_b`;
  - keys `tritspeed.peel.rank`, `tritspeed.peel.rotated` and `tritspeed.peel.1p_only`;
  - a packed form that holds only the one-plane experts.

  The packer writes those names. Everything below is only for what PR 54 lacks: corrections on any subset of
  experts (not just one-plane ones), and binary (`Q1_0`) factors.
- **Storage (packer), where PR 54 does not cover a case:** per corrected projection,
  - `blk.N.ffn_{gate_up|down}_exps.corr_a` with shape `[in, r, K]`, and `.corr_b` with shape `[r, out, K]`, holding
    only the K corrected experts.
  - `blk.N.ffn_exp_corr_map`: I16 `[2, n_expert]` mapping each expert to its correction slot, or -1. Row 0 is
    gate_up and row 1 is down, as `ffn_exp_map` does it.
  - A per-tensor F32 scale in the key `tritspeed.corr_scale`.
  - Types: binary factors go in `Q1_0` (stock, one fp16 scale per 128) when the row width is a multiple of 128, and
    in F16 otherwise. For example, `corr_b` rows are r = 32 wide, so they go in F16. Real-valued factors use F16 or
    Q8_0. The packer copies the factors exactly. The bit-identical check (§3.5) covers them too.
  - **Basis:** if the correction was fit against the rotated input, fold the rotation into `corr_a`, so that
    `corr_a` reads the un-rotated input `cur`. Stock LoRA reads `cur` the same way. Do the fold in float64 and store
    the result. Record which basis it is in `tritspeed.corr_basis`.
- **Engine: new code.** For each token's selected experts that have a correction slot, add `scale · B(A x)` to the
  expert output before the routing weights are applied. This is a sparse `ggml_mul_mat_id` pair over the slot ids,
  with experts that have no slot skipped. It belongs in `build_ts_moe` (split-gear) and in `build_moe_ffn`
  (uniform), and it needs CPU and CUDA first, then Metal and Vulkan. The phone engine needs the same.
- **Stopgap with no engine code, for the Dell/Mac only:** write the corrections as a stock LoRA adapter on the
  expert tensors (§5.5). Stock `build_lora_mm_id` already applies per-expert LoRA through `ggml_mul_mat_id`. Zero
  factors fill the experts that have none, so it is about 3.7 GB at F16 for Qwen4 rank 32 on both projections. That is fine on a Dell
  and not on a phone.
  - This only works on the uniform layout: tritspeed's split-gear `build_ts_moe` runs its own expert ops and applies
    no LoRA.
- **Parity check:** for 64 random tokens per layer, the engine's expert outputs with corrections must match a numpy
  reference within float tolerance, and the merged 8-bit build's logits are the end-to-end reference.

### 5.4 Replacement router

- **Packer-only.** Replace `blk.N.ffn_gate_inp.weight`, and the selection bias if there is one, with the new tensors
  from the plane file (`{gguf name}.replace`, F32 or F16), after any pruning slice from §5.2.
- The packer checks shape and finiteness. If the new router was trained on the rotated input, refuse: routers read
  the un-rotated input in both layouts.
- Router LoRA needs no new code: `build_ts_moe` already builds the router through `build_lora_mm`, so a LoRA on
  `ffn_gate_inp` works in both layouts.

### 5.5 Body LoRA, exported to an adapter GGUF

This covers adapters such as rank 32 on attention outputs and shared experts.

- **Packer-only: `tritspeed-pack lora`.** Input is a PEFT adapter folder plus the packed base GGUF. Output is a stock
  LoRA adapter GGUF: `adapter.type` = lora, `adapter.lora.alpha`, `.lora_a` / `.lora_b` pairs, and `lora_a` stored
  transposed as llama.cpp expects. Base on stock `convert_lora_to_gguf.py` (pinned b13085), which reuses
  `convert_hf_to_gguf.py`'s name mapping.
- **Head reordering:** the base converter reorders some weights. The case we know is the linear-attention
  (DeltaNet) value heads in Qwen3.5/Qwen4-style models: `ssm_out`'s input columns and the value rows that feed it.
  - The LoRA factors must get the same reorder: `lora_a`'s input columns where the base got a column reorder, and
    `lora_b`'s output rows where the base got a row reorder.
  - Do it by running the converter's own `modify_tensors` on each factor. Do not hand-code the permutation.
  - With `prism.hadamard.gdn_v_grouped`, the base matmul reads a re-permuted input but the LoRA reads `cur`.
    Confirm which order `cur` is in for `ssm_out`, with a test.
- **Parity check (required):** for every adapted weight, form the dense delta `ΔW = scale · B·A` from the PEFT
  adapter and push it through the converter's `modify_tensors` as if it were the weight. Then compare it with
  `scale · B·A` read back from the adapter GGUF, with relative error under 1e-6 in float64.
  - Then run end to end: base plus `--lora` against a merged float reference on 4 public prompts. Report top-1 and
    KL, and fail on any tensor-level mismatch.
  - This catches reorder mistakes, which change logits without crashing.
- **Optional `--merge-lora`:** merge a body LoRA into non-ternary body tensors at their own type, re-quantized.
  Ternary experts are never merged into.

### 5.6 Summary

| item | packer-only | new engine code |
|---|---|---|
| mixed one/two-plane experts, sink experts | yes | no |
| pruned experts, same count per layer | yes | no |
| pruned experts, count varies per layer | tensors only | router keep list before top-k |
| per-expert corrections | tensors, basis fold, checks | sparse correction add in both MoE paths (stopgap: stock LoRA, uniform layout, Dell only) |
| replacement router | yes | no |
| router LoRA | yes | no |
| body LoRA adapter GGUF | yes, with reorder and parity check | no |

## 6. Out of scope

Training (the tools only carry trained results), 9- and 16-level types, three or more planes (the 1.8-bit lattice is not ternary), new block
types, the n-gram table, and the phone app.
