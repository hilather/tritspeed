# TritSpeed v2 on Pascal (`sm_61` / GeForce GTX 1050 Ti Max-Q, 4 GB VRAM)

User-local (no-sudo) build instructions, measured 4 GB memory layout, opt-in flags, and A/B benchmark matrix for running **twinplane Qwen4-35B-A3B** (`TS_PTQ1_0` / `TS_PTQ2_0`, H128 rotation, 4-bit n-gram PLE table) on GP107M (`sm_61`, 768 CUDA cores, 4 GB GDDR5 @ ~112 GB/s theoretical / ~67 GB/s measured sustained, no Tensor Cores, 1/64-rate FP16, native 4×-rate `__dp4a` INT8).

---

## 1. CUDA Toolkit Requirement (`sm_61` Support)

- **CUDA 13.x toolkits CANNOT compile for `sm_61`:** NVIDIA officially removed offline compilation (`nvcc`) and math-library support for Maxwell, Pascal (`sm_60`/`sm_61`/`sm_62`), and Volta (`sm_70`) in CUDA 13.0 (Turing `sm_75` is the new minimum).
- **Driver 580.178.04 (which reports CUDA 13.0) STILL runs `sm_61` binaries at runtime:** You only need a **CUDA 12.8 or 12.9 toolkit** installed user-locally (no root/sudo required).

### Option A: User-local CUDA 12.9 runfile unpack (Arch Linux / modern distros, no sudo)

On Arch Linux (and other rolling distros that no longer ship `libxml2.so.2`), the CUDA 12.9.1 runfile's own installer binary will not start. Unpack the runfile with `--noexec` instead and copy the required toolkit components (including **`cuda_nvml_dev`** for `nvml.h`) directly into `$HOME/cuda-12.9`:

```bash
mkdir -p "$HOME/cuda-12.9" "$HOME/tmp-cuda-unpack"
sh cuda_12.9.1_575.57.08_linux.run --noexec --target "$HOME/tmp-cuda-unpack"

# Copy nvcc, cudart, cccl, nvrtc, cuBLAS, nvtx, profiler API, and NVML headers/libs into ~/cuda-12.9
for comp in cuda_nvcc cuda_cudart cuda_cccl cuda_nvrtc libcublas cuda_nvtx cuda_profiler_api cuda_nvml_dev; do
  if [ -d "$HOME/tmp-cuda-unpack/builds/$comp" ]; then
    cp -a "$HOME/tmp-cuda-unpack/builds/$comp"/* "$HOME/cuda-12.9/"
  fi
done
rm -rf "$HOME/tmp-cuda-unpack"

export CUDA_HOME="$HOME/cuda-12.9"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
nvcc --version  # verify 12.9.x
test -f "$CUDA_HOME/include/nvml.h" && echo "nvml.h OK"
```

*(On distros that still ship `libxml2.so.2`, `sh cuda_12.9.1_575.57.08_linux.run --silent --toolkit --toolkitpath="$HOME/cuda-12.9" --override` also works.)*

### Host Compiler on GCC 15/16 Systems (Arch Linux: `gcc 16.2.1`)

`nvcc 12.9` refuses system `gcc 16.2.1`, and even with `-allow-unsupported-compiler` its EDG front end fails on GCC 16 libstdc++ headers (`char8_t`, `__is_pointer`, C++20 `requires`); system `clang` fails identically because it includes the same system libstdc++ headers.

Install a user-local **GCC 14 (`gxx_linux-64=14`, ~1 GB including its own sysroot)** via `micromamba` (no sudo) and pass it as `nvcc`'s host compiler:

```bash
micromamba create -y -n gcc14-nvcc -c conda-forge gxx_linux-64=14
micromamba activate gcc14-nvcc
export NVCC_HOST_CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
"$NVCC_HOST_CXX" --version  # verify 14.x (e.g. 14.4)
```

### Option B: All-in-one `micromamba` environment (CUDA 12.9 + GCC 14, no sudo)

```bash
micromamba create -y -n cuda129 -c nvidia/label/cuda-12.9.1 -c conda-forge \
  cuda-toolkit gxx_linux-64=14 cmake ninja
micromamba activate cuda129
export CUDA_HOME="$CONDA_PREFIX"
export NVCC_HOST_CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
nvcc --version
```

### Build TritSpeed + `llama.cpp` for `sm_61` (with User-Local RPATH)

Pass `-DCMAKE_BUILD_RPATH="$CUDA_HOME/lib64"` (or `-Wl,-rpath,$CUDA_HOME/lib64`) so `llama-completion` and `libggml-cuda.so` always locate the user-local `libcudart`/`libcublas` at runtime without requiring `LD_LIBRARY_PATH`:

```bash
# 1. Apply patches 0001..0051 + 0058 (or checkout this branch + stage tritspeed kernels)
#    On top of upstream llama.cpp pinned in scripts/:
#      cp -r tritspeed/kernels/include/* llama.cpp/src/tritspeed/
#      cp -r tritspeed/kernels/csrc/*    llama.cpp/src/tritspeed/
#      git -C llama.cpp am tritspeed/patches/00*.patch

# 2. Configure & build targeting Pascal sm_61 specifically with GCC 14 host compiler + CUDA lib64 rpath
cmake -S llama.cpp -B llama.cpp/build-sm61 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="${NVCC_HOST_CXX:-$(command -v g++)}" \
  -DCMAKE_CUDA_ARCHITECTURES="61" \
  -DCMAKE_BUILD_RPATH="$CUDA_HOME/lib64" \
  -DCMAKE_INSTALL_RPATH="$CUDA_HOME/lib64" \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=ON

cmake --build llama.cpp/build-sm61 -j"$(nproc)" \
  --target llama-completion llama-bench test-tritspeed-v2-runtime
```

---

## 2. Measured 4 GB VRAM Memory Layout (Twinplane Qwen4-35B-A3B on GTX 1050 Ti Max-Q)

Measured on GP107M (`4,031 MiB` total VRAM, `-ngl 999 -c 2048 -ub 512`):

| Component | Measured Footprint | Placement | Notes |
|---|---|---|---|
| Non-expert GPU model weights (attention, Gated DeltaNet, shared experts, router, output head, norms, HC) | **1,896.3 MiB (~1.85 GiB)** | **GPU VRAM** | Measured via `GPU_VRAM_weights - residency_arena` (`3277.7 - 1381.4 MiB`) |
| CUDA runtime + cuBLAS + driver overhead | **~80 MiB** | **GPU VRAM** | Measured at load time before context creation |
| KV cache + DeltaNet recurrent state + `-ub 512` compute buffers | **~850–950 MiB** | **GPU VRAM** | Leaving only `673 MiB` free OOMs `-ub 512`; reserving **`1,024 MiB`** runs `-c 2048 -ub 512` cleanly |
| **Safe VRAM budget for routed experts** | **~0.95–1.05 GiB (~1,000–1,030 MiB)** | **GPU VRAM** | **Auto-sized & live-clamped** from free VRAM minus `1,024 MiB` reserve (shrinks S3-FIFO instead of OOMing; override with `TRITSPEED_VRAM_RESERVE_MB` or `TRITSPEED_DISABLE_VRAM_CLAMP=1`) |
| Routed experts (cold backing store, 40 × 256 experts) | **12,101.2 MiB (~11.8 GiB)** | **Pinned Host RAM (`CUDA_Host`)** | Preloaded once in 512 MiB slabs (`pinned=1` verified on 62 GB host); 0 disk I/O after load |
| 4-bit n-gram PLE table (`per_layer_token_embd`) | **11.5 GB on disk (0 VRAM)** | **Direct Disk (`--ts-ple-mode direct`)** | Read directly from NVMe/disk with 0 VRAM; `--ts-ple-cache-mb 64` caches hot rows in host RAM |

> **Logging visibility (`-lv 4`):** `llama-completion` suppresses `LLAMA_LOG_INFO` by default unless `-lv 4` is passed. Both the `TritSpeed memory layout:` summary and `--ts-stage-profile` output now print at `LLAMA_LOG_WARN` whenever their opt-in flags are enabled, so they are always visible without `-lv 4`. Pass `-lv 4` if you also want full llama.cpp info-level buffer and residency logs.

---

## 3. Opt-In Flags (All Default OFF)

| Flag | Env Var | Default | Bit-Exact vs Same-Backend CUDA? | Purpose |
|---|---|---|---|---|
| `--ts-cold-tier ram-cache` | `TRITSPEED_COLD_TIER=ram-cache` | OFF (`none`) | **Bit-exact** (all 40 layers on GPU) | **Option 2a:** Preloads all cold packed ternary experts once into chunked `CUDA_Host` pinned host RAM (0 disk I/O after load), serves GPU VRAM S3-FIFO misses via batched `ggml_backend_tensor_set_n` PCIe DMA, auto-clamps VRAM arena to keep `>= 1,024 MiB` free for KV/`-ub 512` |
| `--ts-ram-cache-unified-s3` | `TRITSPEED_RAM_CACHE_UNIFIED_S3=1` | OFF | **Bit-exact** | Releases the dedicated 1-layer prompt window (`~302.5 MiB`, 256 slots) into S3-FIFO (`window_buffers=0`) whenever total S3 slots `>= max_layer_cold`, expanding the decode VRAM cache from `~618` → **`~874` slots (+41.5%)** with **0 extra VRAM** (pair with `--ts-expert-usage-out`/`--ts-expert-usage` to statically pin/warm-start the hottest experts across runs) |
| `--ts-cuda-fused-hc` | `TRITSPEED_CUDA_FUSED_HC=1` | OFF | **HC mix:** Higher-precision FP32 activations (NOT bit-identical to upstream `mmvq`/`mmvf`; NOT weight-changing). **GDN fusions:** **Bit-exact** (`0 ULP`) | Fuses `build_hc_mix` (`T=1`, 81×/tok) from 5–7 launches → 2 launches (`GGML_OP_TS_HC_MIX`, saves 243–405 launches/tok + 5.3 MB `gate[8192]` DRAM traffic + 4× `K=8192` parallelism) AND fuses GDN `{ADD+SOFTPLUS+MUL}` (`alpha_gate`) + `{RMS_NORM+MUL+SIGMOID+MUL}` (`build_norm_gated`) across all 30 GDN layers (saves 60 launches/tok + intermediate DRAM round-trips). **Order difference:** for quantized weights (`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q4_0`), upstream `ggml-cuda` runs `quantize_row_q8_1` + `mmvq` (`__dp4a` on 8-bit quantized activations with arch-specific `vdr`/`nwarps` lane-major reduction), whereas `GGML_OP_TS_HC_MIX` keeps `xn`/`lo` in exact FP32 (0 activation quantization) with 4-warp/1-warp FP32 `fmaf`; for `F16`/`F32`/`BF16` weights, upstream `mmvf` uses 256/128-thread `float2`/`half2` reduction vs 4-warp/1-warp FP32 `fmaf` (~1–2 ULP). Kept OFF by default |
| `--ts-experts-cpu` | `TRITSPEED_EXPERTS_CPU=1` | OFF | **Bit-exact** vs `--cpu-moe` | **Option 2b:** Runs 100% of routed MoE experts on CPU (`CPU_REPACK`/`CPU` with fused `GGML_OP_TS_MOE_3GEAR`, skipping `CUDA_Host`) while keeping attention/DeltaNet/shared/router/head/KV on GPU (~2.6 GB VRAM). Note: under default `mmap`, `--cpu-moe` already places experts in `CPU_Mapped` and runs the identical fused CPU path (same speed & byte-identical output); `--ts-experts-cpu` mainly helps under `--no-mmap` |
| `--ts-expert-gpu-layers N` | `TRITSPEED_EXPERT_GPU_LAYERS=N` | OFF (`-1`) | **Bit-exact** (hybrid GPU/CPU) | **Option 2c:** Keeps routed experts of layers `[0, N)` resident in GPU VRAM (zero PCIe traffic), runs layers `[N, 40)` on CPU (`CPU_REPACK`/`CPU`, fused `GGML_OP_TS_MOE_3GEAR`) |
| `--ts-cuda-pascal-lut` | `TRITSPEED_CUDA_PASCAL_LUT=1` | OFF | **Bit-exact** | Zero-SMEM, zero-`I2F`, zero-`XMAD` IEEE-754 bit-trick trit decoder (`(0x4B000000 \| u) - 8388609.0f`) on `sm_61` |
| `--ts-cuda-fused-moe` | `TRITSPEED_CUDA_PTQ_FUSED_LAYER=1` | OFF | **Bit-exact** | High-occupancy 2-kernel fused `T=1` MoE (`gu_swiglu_t1` 32 CTAs + `dn_reduce_t1` 256 CTAs, zero `y_tmp`, zero atomics, balanced across all 6 GP107M SMs; works with resident AND `ram-cache`) |
| `--ts-cuda-pascal-grouped` | `TRITSPEED_CUDA_PASCAL_GROUPED=1` | OFF | **Bit-exact** | **Recommended for prompts:** Zero-sync GPU-bucketed zero-SMEM FP32 grouped PTQ GEMM (`TN=4`, bit-trick decoder, 0 FP16 math, 0 F16 dequant VRAM; measured **36.2 tok/s read / 9.1–10.5 tok/s answer** on GTX 1050 Ti Max-Q, byte-identical to plain `ram-cache` across all budgets) |
| `--ts-cuda-pascal-dp4a` | `TRITSPEED_CUDA_PASCAL_DP4A=1` | OFF (experimental) | **~24-bit FP32-exact** (`rel_l2 ~ 5e-7`, different sum order; NOT weight-changing) | **Experimental — keep OFF on GP107M:** Zero-sync GPU-bucketed Pascal `sm_61` `__dp4a` Ozaki-3 grouped GEMM. Measured `16.2` tok/s read vs `36.2` tok/s for `--ts-cuda-pascal-grouped` (2.2× slower on prompt due to 3-slice quantization overhead) and gains nothing on answering; use `--ts-cuda-pascal-grouped` instead |
| `--ts-prefill-layer-major` + `--ts-prefill-layer-major-min-tokens 16` | `TRITSPEED_PREFILL_LAYER_MAJOR=1` | OFF | **Bit-exact** | Prompt reading as one layer-major batch so each expert is uploaded at most once per prompt without evicting S3-FIFO decode cache |
| `--ts-stage-profile` | `TRITSPEED_STAGE_PROFILE=1` | OFF | **Bit-exact** | Prints per-stage breakdown (`upload`, `expert_math` sub-buckets, `attention`, `head`, `ngram_reads`, `sync`, `other` sub-buckets) at WARN level. Set `TRITSPEED_STAGE_PROFILE_COARSE=1` for ~8–10× fewer syncs |

---

## 4. Profiling Without Per-Op Sync Overhead

Installing `ggml_backend_sched`'s eval callback (`--ts-stage-profile`) disables CUDA Graphs and calls `ggml_backend_synchronize()` after every profiled op (adding significant overhead, especially for CPU-offloaded experts where each op becomes a 1-node mini-graph). Three ways to profile with low or zero sync overhead:

1. **Coarse in-process stage profiling (~8–10× fewer syncs):**
   ```bash
   TRITSPEED_STAGE_PROFILE_COARSE=1 ./llama-completion ... --ts-stage-profile -n 16
   ```
   Only syncs at major stage boundaries (`ple_direct_read`, `ple_conv_out`, `hc_mixed`, `attn_output`/`linear_attn_out`, `ffn_moe_topk`, `ffn_moe_exp_map_dyn`, `TS_MOE_3GEAR`, `ffn_out`, `result_output`), reducing syncs from ~2,000/tok to ~240/tok.
2. **Zero-sync H2D upload & Direct-PLE telemetry:**
   Run **without** `--ts-stage-profile`, passing `--ts-direct-io-telemetry -lv 4` to see exact C++ `h2d_ms` / `GB/s` and `direct_ple` timings with 0% eval-callback overhead.
3. **Zero-sync hardware GPU kernel profiling (`nvprof` / `nsys`):**
   ```bash
   nsys profile --stats=true ./llama-completion ...   # or nvprof ./llama-completion ... on sm_61
   ```
   Collects hardware CUDA kernel & `cudaMemcpyAsync` timelines asynchronously in the driver ring buffer with <2% overhead and full CUDA Graph execution intact.

---

## 5. Recommended A/B Test Matrix for Real GTX 1050 Ti Max-Q

Common base flags (fits 4 GB VRAM cleanly at `-c 2048 -ub 512`, greedy deterministic):
```bash
MODEL=/path/to/qwen4-35b-a3b-twinplane.gguf
COMMON="-m $MODEL -ngl 999 -c 2048 -b 512 -ub 512 --temp 0 --seed 1 --ts-ple-mode direct --ts-ple-cache-mb 64"
```

1. **Option 2a (Recommended Bit-Exact) — Auto-Clamped (~1.01 GiB) Pinned RAM-Cache + Unified S3-FIFO + High-Occupancy Fused + Zero-SMEM Grouped FP32 + Layer-Major Prompt:**
   ```bash
   ./llama-completion $COMMON --ts-cold-tier ram-cache --ts-ram-cache-unified-s3 \
     --ts-prefill-layer-major --ts-prefill-layer-major-min-tokens 16 \
     --ts-cuda-fused-moe --ts-cuda-pascal-grouped --ts-direct-io-telemetry \
     -n 32 -p "Write a binary search in Python:"
   ```
   *(Auto-sizes to ~1.01 GiB on 4 GB cards and clamps live free VRAM to preserve 1,024 MiB for KV/`-ub 512`; `--ts-ram-cache-unified-s3` adds +41.5% more S3-FIFO decode slots with 0 extra VRAM and 100% bit-identical hashes. Add `--ts-cuda-fused-hc` to also fuse `hc_mix` + GDN ops for an additional decode boost; use `--ts-expert-usage-out usage.bin` once and `--ts-expert-usage usage.bin` on subsequent runs to statically pin/warm-start the hottest experts.)*
2. **Option 2b — CPU AVX2 Experts (fixed `CUDA_Host` filter -> fused CPU `TS_MOE_3GEAR`), GPU Body (~2.6 GB VRAM):**
   ```bash
   ./llama-completion $COMMON --ts-experts-cpu -n 32 -p "Write a binary search in Python:"
   ```
3. **Option 2c — Layer Split (first 3 layers ~0.95 GiB experts on GPU, layers 3..39 on CPU AVX2):**
   ```bash
   ./llama-completion $COMMON --ts-expert-gpu-layers 3 --ts-cuda-fused-moe --ts-cuda-pascal-grouped -n 32 -p "Write a binary search in Python:"
   ```
4. **Coarse Stage Breakdown Profile (short run, ~9× fewer syncs; disable `--ts-stage-profile` when measuring peak tok/s):**
   ```bash
   TRITSPEED_STAGE_PROFILE_COARSE=1 ./llama-completion $COMMON --ts-cold-tier ram-cache \
     --ts-prefill-layer-major --ts-prefill-layer-major-min-tokens 16 \
     --ts-cuda-fused-moe --ts-cuda-pascal-grouped --ts-stage-profile \
     -n 16 -p "Write a binary search in Python:"
   ```
