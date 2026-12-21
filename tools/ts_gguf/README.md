# `tools/ts_gguf` — TritSpeed GGUF Packer (`tritspeed-pack`)

MIT-licensed packer for TritSpeed v2 GGUFs implementing Parts A, C-1, and C-2 of [`docs/spec/gguf-builder-spec-v1.md`](../../docs/spec/gguf-builder-spec-v1.md).

## Build Verification Tools

Apply the patch set (`scripts/apply.sh`) and build `llama.cpp-tritspeed`, then compile the C/C++ check helpers (`ts-gguf-check` and `ts-pack-eval`):

```bash
./scripts/apply.sh ./llama.cpp-tritspeed
cmake --preset x86-avx2 -S ./llama.cpp-tritspeed
cmake --build ./llama.cpp-tritspeed/build-x86-avx2 --target llama ggml -j
./tools/build-tools.sh ./llama.cpp-tritspeed ./llama.cpp-tritspeed/build-x86-avx2
```

## Usage

```bash
# Input kind 1: Float GGUF with exact ternary groups (e.g., BitNet via convert_hf_to_gguf.py)
./tools/tritspeed-pack --in model-f32.gguf --out model-ts.gguf

# Input kind 2: Existing ternary GGUF (Q2_0, TQ1_0, TQ2_0, Prism PQ2_0 / PTQ1_0)
./tools/tritspeed-pack --in bonsai-q2_0.gguf --out bonsai-ts.gguf --reference-out bonsai-ref-f32.gguf

# Input kind 3: Body GGUF + plane file (*.tsplanes.safetensors)
./tools/tritspeed-pack --in body.gguf --planes model.tsplanes.safetensors --layout uniform --out model-unif.gguf
./tools/tritspeed-pack --in body.gguf --planes model.tsplanes.safetensors --layout split-gear --out model-sg.gguf

# Part C (§5.2) uniform-count pruned experts on non-renormalizing archs:
./tools/tritspeed-pack --in body.gguf --planes pruned.tsplanes.safetensors --layout split-gear --allow-reweight --out model-pruned.gguf

# Part C (§5.5) export body LoRA PEFT adapter to a stock llama.cpp adapter GGUF (with head reorder + float64 parity + e2e check):
./tools/tritspeed-pack lora --adapter ./peft-adapter --base model-sg.gguf --out body-lora.gguf

# Part C (§5.5) optional merge of a body LoRA into non-ternary body tensors during packing (ternary experts are never merged):
./tools/tritspeed-pack --in body.gguf --planes model.tsplanes.safetensors --layout split-gear --merge-lora ./peft-adapter --out model-merged.gguf
```

## Part C Features (C-1 Packer + C-2 Engine `0054`/`0055`)

- **§5.1 Mixed 1-plane / 2-plane experts & sink experts:** per-expert `{name}.planes` in both `split-gear` and padded `uniform`.
- **§5.2 Pruned experts (uniform & varying per-layer counts):** `blk.<N>.keep` (`uint8[E]`) slices expert tensors, routers (`ffn_gate_inp`, F32/F16/BF16 or block-aligned `Q8_0`), and selection biases (`exp_probs_b`), remaps split-gear `ffn_exp_map` and pre-prune `1p_only` peel / `corr_map` indices, and records original IDs in `tritspeed.expert_keep.<N>` (`INT32` array KV).
  - For **uniform** kept counts across layers: updates `<arch>.expert_count` (100% packer-only, zero engine patches).
  - For **varying** per-layer counts (Part C-2, `0054`/`V2-45`): emits `blk.<N>.ffn_exp_keep` (`I32[E_kept(N)]`). On non-grouped MoE architectures (`expert_group_count <= 1`), routers (`ffn_gate_inp` / `exp_probs_b`) and router LoRA `lora_b` rows are pre-sliced at pack time so `llama_model_base::create_tensor` sizes them to `E_kept(N)` directly — **zero runtime gather** and a smaller router matmul. Grouped MoE (`expert_group_count > 1`) masks dropped experts before group top-k and gathers afterward.
  - Reads `<arch>.expert_weights_norm` from the GGUF first (with implicit fallback for archs where `llama.cpp` hardcodes `norm_w=true`, e.g. `qwen4exp`) and refuses non-renormalizing pruning without `--allow-reweight`.
  - **PR #55 `TRITSPEED_TOPK_NORM_K` note:** the pack-time check (`pruning.topk_norm_k_max_safe`) is advisory only since `TRITSPEED_TOPK_NORM_K` is a runtime env var; `0054` enforces the real guard in both `qwen4exp.cpp` and `build_moe_ffn` by clamping `K` per layer to `n_exp_eff`.
  - Refuses `TSUSAGE1` usage/hot-set profiles (`--usage-profile` or `tritspeed.usage*` KVs) and `nextn`/MTP MoE layers during pruning (since pruning renumbers expert IDs).
- **§5.3 Per-expert corrections (PR #54 peel + Part C-2 sparse `corr_*`):**
  - Emits PR #54 ("peel") names first (`blk.<N>.ffn_{gate,up,down}_exps_lr_{a,b}` F16 + `tritspeed.peel.{rank,rotated,1p_only}`), and supports arbitrary-subset / `Q1_0` binary / uniform-layout corrections via `*.corr_a` / `*.corr_b` / `*.ffn_exp_corr_map` (`tritspeed.corr_scale`, `tritspeed.corr_basis`).
  - **Basis folding & fused fast path:** on `split-gear` with Hadamard rotation, `tritspeed-pack` folds `H` into `corr_a` in float64 and writes `tritspeed.corr_basis="rotated"` so the fused `swiglu_r256` kernel stays active. On `uniform` (`prism.hadamard`), `tritspeed-pack` folds to `tritspeed.corr_basis="unrotated"` and `0055` refuses `corr_basis="rotated"` on `build_moe_ffn` layers.
  - **Offload & cache interaction:** the active dual-source SSD residency engine (`model.ts_residency`, `--ts-expert-budget`) supports both `peel` and `corr`. The deprecated single-threaded CPU fallback (`TRITSPEED_LEGACY_CPU_COLD_OP=1`) is automatically bypassed when `has_peel` or `has_corr` is present, and `llama_moe_cache` (`cache.slots != nullptr`) is skipped on layers with `corr` so corrections are never silently dropped or double-counted.
  - Writes `tritspeed.requires` (`string[]`, e.g. `["peel-pr54"]`, `["corr-c2"]`) into GGUF metadata and the pack report.
- **§5.4 Replacement routers & router LoRA:** `{gguf_name}.replace` (F32/F16, refuses `router_basis != unrotated`, applies any pruning slice); router LoRA works out-of-the-box on both `uniform` and `split-gear`, and `tritspeed-pack lora` automatically slices router `lora_b` rows when targeting a pruned base GGUF.
- **§5.5 Body LoRA (`tritspeed-pack lora` & `--merge-lora`):** reuses pinned `llama.cpp/conversion/`'s `modify_tensors` for DeltaNet V-head reordering (handling `prism.hadamard.gdn_v_grouped=true` correctly since LoRA reads `cur` in tiled V order), enforces `< 1e-6` float64 per-weight delta parity, and runs end-to-end `base + --lora` vs merged float reference via `ts-pack-eval`.
  - **LoRA optional dependencies:** `tritspeed-pack lora` and `--merge-lora` require Python `torch`, `transformers` (when loading HF configs/tokenizers), and a pinned `llama.cpp` checkout containing `conversion/` — either at `./llama.cpp-tritspeed` or pointed to by `TRITSPEED_LLAMA_SRC`. Core `tritspeed-pack` packing needs only `numpy` and `gguf-py`.

## Verification Checks (On by Default)

1. **Bit-identical read-back (`ts-gguf-check`):** Decodes every packed tensor through patched ggml's own `to_float` and verifies bit-for-bit equality with expected `trits * fp16_scale` (p1 then p2 in float32).
2. **Source fidelity:** Compares decoded floats against the source decode (bit-identical unless `--allow-scale-rounding` is explicitly enabled).
3. **Load and run (`ts-pack-eval`):** Loads the output GGUF on CPU (plus GPU backends if present), greedy-decodes 32 tokens on 4 fixed public prompts, checks for NaN/Inf, and reports top-1 agreement and KL divergence against the float reference.
4. **Report:** Writes `<out>.report.json` and prints a concise summary (per-tensor types, bpw, rotation, kept-as-source reasons, output SHA-256).

## Running the CPU-Only CI Test Suites

```bash
python3 -B tests/test_tritspeed_pack.py --build-dir ./llama.cpp-tritspeed/build-x86-avx2
python3 -B tests/test_tritspeed_part_c.py --build-dir ./llama.cpp-tritspeed/build-x86-avx2
python3 -B tests/test_tritspeed_part_c2.py --build-dir ./llama.cpp-tritspeed/build-x86-avx2
```
