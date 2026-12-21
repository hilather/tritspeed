# `tools/ts_gguf` — TritSpeed GGUF Packer (`tritspeed-pack`)

MIT-licensed packer for TritSpeed v2 GGUFs implementing Part A of [`docs/spec/gguf-builder-spec-v1.md`](../../docs/spec/gguf-builder-spec-v1.md).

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
```

## Verification Checks (On by Default)

1. **Bit-identical read-back (`ts-gguf-check`):** Decodes every packed tensor through patched ggml's own `to_float` and verifies bit-for-bit equality with expected `trits * fp16_scale` (p1 then p2 in float32).
2. **Source fidelity:** Compares decoded floats against the source decode (bit-identical unless `--allow-scale-rounding` is explicitly enabled).
3. **Load and run (`ts-pack-eval`):** Loads the output GGUF on CPU (plus GPU backends if present), greedy-decodes 32 tokens on 4 fixed public prompts, checks for NaN/Inf, and reports top-1 agreement and KL divergence against the float reference.
4. **Report:** Writes `<out>.report.json` and prints a concise summary (per-tensor types, bpw, rotation, kept-as-source reasons, output SHA-256).

## Running the CPU-Only CI Test Suite

```bash
python3 -B tests/test_tritspeed_pack.py --build-dir ./llama.cpp-tritspeed/build-x86-avx2
```
