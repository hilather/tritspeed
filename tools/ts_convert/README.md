# `tritspeed-convert` & `llama-ts-capture` (Spec §4, MIT)

Converts a float MoE GGUF (F32 / F16 / BF16 routed experts) into a §3.4 twinplane plane file (`*.tsplanes.safetensors`) and packs it into a TritSpeed v2 GGUF via `tritspeed-pack`.

## Build the C++ tools

```bash
./scripts/apply.sh ./llama.cpp-tritspeed
cmake --preset x86-avx2 -S ./llama.cpp-tritspeed   # or nvidia-cuda / apple-metal
cmake --build ./llama.cpp-tritspeed/build-x86-avx2 --target llama ggml -j
./tools/build-tools.sh ./llama.cpp-tritspeed ./llama.cpp-tritspeed/build-x86-avx2
```

This builds `llama-ts-capture` alongside `ts-gguf-check`, `ts-pack-eval`, and `ts-logits` under `build-*/tritspeed/`.

## Recipe (Spec §4.1)

- **Scope:** Routed MoE experts only. The model body (embeddings, attention, shared experts, routers, norms, lm_head) is copied from the source GGUF at its own type.
- **Rotation:** Unsigned H128/√128 blockwise on gate/up input and down input (`prism.hadamard`, `block_size=128`, `identity` signs).
- **Quantization:** Joint two-plane per-expert block-128 GPTQ (`g=128`, `lam=0.0`, `damp=0.01`) with Empirical-Bayes Hessian shrinkage toward the layer mean (`shrink_n0=64`).
- **Scale polish:** `--polish diag_h_legacy` (default, the measured champion) or `--polish full_h` (or `none`).
- **Bussgang fold:** Zero-bit per-expert Bussgang gain (prior 32 tokens, clamp `[0.90, 1.18]`) folded into both planes' down scales.
- **One-plane share:** `--one-plane-share 0.20` (default) of experts per layer with the lowest `drop_sum = Σ_t w_te² ‖f_2p(x_t) − g_1p·f_p1(x_t)‖²` keep plane 1 only with diagonal-second-moment weighted LS refit scales and 1-plane Bussgang fold (prior 32 tokens, clamp `[0.90, 1.30]`).

## Calibration text

`tritspeed-convert` **never ships calibration text**. Supply 32,768 tokens (32 × 1024) of public text via `--cal-text` (or pre-tokenized little-endian int32 IDs via `--cal-tokens`, or an existing capture directory via `--capture-dir`):

- **Documented default mix:** half WikiText-2 `train` split and half `iamtarun/python_code_instructions_18k_alpaca`, concatenated into a single UTF-8 text file (~150–250 KB is plenty for 32,768 tokens).

## Usage

### End-to-end conversion from a float GGUF + public calibration text

```bash
./tools/tritspeed-convert \
  --in  qwen4-bf16.gguf \
  --cal-text cal_public.txt \
  --work-dir ./work_qwen4 \
  --planes-out qwen4.tsplanes.safetensors \
  --out qwen4-ts-split-gear.gguf
```

### Converting from an existing capture directory (`L<nn>.safetensors` or `L<nn>.pt`)

```bash
./tools/tritspeed-convert \
  --in  qwen4-bf16.gguf \
  --capture-dir ./capture_dir \
  --work-dir ./work_qwen4 \
  --planes-out qwen4.tsplanes.safetensors \
  --out qwen4-ts-split-gear.gguf
```

### Standalone capture (`llama-ts-capture`)

```bash
./llama.cpp-tritspeed/build-x86-avx2/tritspeed/llama-ts-capture \
  -m model-bf16.gguf \
  -f cal_public.txt \
  -o ./capture_dir \
  --weights-node ffn_moe_weights_norm \
  --n-tokens 32768 --seq-len 1024 --n-batch 512 -ngl 999
```

Writes `L<nn>.safetensors` (`X` bf16 `[N, d_in]`, `topk_idx` i32 `[N, K]`, `topk_weights` f32 `[N, K]`) and `capture_meta.json`.

## Supported architectures (`tools/ts_convert/archs/`)

| Architecture | Expert tensors | Routing weights node | Default layout |
|---|---|---|---|
| `qwen4exp` | fused `ffn_gate_up_exps` (or separate) + `ffn_down_exps` | `ffn_moe_weights_norm` | `split-gear` |
| `minicpm5_moe` | separate `ffn_gate_exps` / `ffn_up_exps` + `ffn_down_exps` | `ffn_moe_weights_scaled` (fallback `ffn_moe_weights_norm`) | `split-gear` |
| `qwen3moe` | separate `ffn_gate_exps` / `ffn_up_exps` + `ffn_down_exps` | `ffn_moe_weights_norm` | `uniform` |
| `qwen35moe` | fused `ffn_gate_up_exps` (or separate) + `ffn_down_exps` | `ffn_moe_weights_norm` | `uniform` |

Adding a new MoE architecture that the pinned `llama.cpp` already runs requires only a small JSON file in `tools/ts_convert/archs/<arch>.json`.

## Known Limits (Spec §4.5)

- **Architecture support:** The model architecture must be one the pinned `llama.cpp` converts and runs.
- **Hardware requirements:** Converting full-size MoE models requires a CUDA GPU with room for one layer's experts in fp32 plus the captured `X` activations (`~134 MB/layer` for Qwen4 at 32,768 tokens). Qwen4-35B-A3B takes roughly **2 to 4 hours on an A100**. CPU mode is supported for tiny synthetic CI tests and debugging.
- **Dense (non-MoE) models:** Dense conversion with the same twinplane math is not yet enabled; it is untested for quality, and untrained one-plane dense models were weak in our tests.
