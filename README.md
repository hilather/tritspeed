# tritspeed

Fast CPU kernels for ternary `Q2_0` models in stock [llama.cpp](https://github.com/ggml-org/llama.cpp): repacked
GEMV/GEMM for the CPU backend (`ggml/src/ggml-cpu/repack.cpp`, `arch/arm`, `arch/x86`), with output that matches the
unpatched build and a benchmark anyone can rerun. First target: PrismML's
[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (`Q2_0` file). No GPU at any step.

**Status:** M1–M3 (`patches/0001–0017`), x86 AVX2 Optimization Series (`patches/0018–0023`), and Open Set Labs–inspired runtime/kernel series (`patches/0024–0028`) complete and verified. Default mode (`TRITSPEED_FAST=0`) is 100% bit-exact (`138,533/138,533` checks in `test-q2_0-repack`; `81,976/81,976` in `test-openset-opt`). Opt-in `TRITSPEED_FAST=5` reaches up to **13.9–14.4 t/s** prompt processing and **2.41–2.57 t/s** decode on a 6-core AVX2 laptop CPU (`~26.9 t/s` `pp` / `~3.9 t/s` `tg` projected on 6 quiet cores); `TRITSPEED_FAST=6` (`1.60 bpw` base-9 `q2_0_ptq1a`) + `GGML_ROWSPLIT`/`K6` reaches **3.26 t/s** `tg64` (+10.0% over `FAST=5`, +6.5% from `K6`/`ROWSPLIT`), and grafted Qwen3.5-27B MTP speculative decoding (`X1_DRAFT_VOCAB=65536`, `X1_MTP_ANCHOR_ONLY=1`, `LLAMA_SPEC_ADAPT=1`) reaches **2.98–3.43 t/s** (peak **4.16 t/s**, 100% exact token match).

The spec is [`docs/spec/ternary-cpu-kernel-spec-v1.md`](docs/spec/ternary-cpu-kernel-spec-v1.md) (v1, with errata). Full x86 AVX2 results, perplexity checks, and roofline analysis are in [`results/x86-avx2-brewtop.md`](results/x86-avx2-brewtop.md).

## x86 AVX2 Benchmarks (Ternary Bonsai 2.5 27B `Q2_0`, CPU-only)

Host: Intel Core i7-8750H (6 cores / AVX2 + FMA + F16C, no VNNI/AVX-512, ~28.8–32 GB/s DDR4), `-ngl 0 -t 6` pinned to physical cores `0–5`. Model: `Ternary-Bonsai-2.5-27B-Q2_0.gguf` (`26.90B` params, `7.14 GiB`), *Created using Bonsai by Prism ML.*

| Configuration | `pp16` (t/s) | `pp32` (t/s) | `pp128` (t/s) | `tg64` (t/s) | Wikitext-2 PPL (`-c 512 --chunks 2`) | Exactness / Notes |
|---|---:|---:|---:|---:|---:|---|
| Stock `e087c6c` (busy laptop baseline) | — | — | 1.50 | 0.98 | — | Unpatched stock under load |
| Stock `e087c6c` (re-run) | — | — | 1.80 | 1.36 | 11.4452 ± 1.686 | Reference baseline |
| M3 `0012–0017` (`25b45b5`) | — | — | 1.78 | 1.28 | 11.4452 ± 1.686 | Initial 4×8 AVX2 repack |
| **Tier 1 (`TRITSPEED_FAST=0`, default)** | — | — | **2.51** | **1.85** | **11.4452 ± 1.686** | **100% bit-exact** (`138,533/138,533`, `cos=1.000000`) |
| `TRITSPEED_FAST=1` (`Q8_K + g128` int16) | — | — | 6.35 | 2.22 | 11.4503 ± 1.686 | `+0.04%` ΔPPL |
| `TRITSPEED_FAST=2` (`TL2 g=3`, `1.797 bpw`) | — | — | 6.52 | 1.20 | — | Sign-magnitude `vpshufb` LUT |
| `TRITSPEED_FAST=3` (`TL1 g=2`, `2.125 bpw`) | — | — | 5.81 | 1.73 | 11.3763 ± 1.670 | Zero-sign-bit `vpshufb` LUT |
| `TRITSPEED_FAST=4` (Mailman `g=5`, `1.750 bpw`) | 8.49 | — | 7.09 | 0.61 | — | Branchless 5-trit Mailman |
| **`TRITSPEED_FAST=5` (Unified Nibble-`TL1` + L1d `M=32` Mailman)** | **9.68 ± 0.03** | **11.93 ± 0.52** | **11.11 ± 2.80** (**13.91 peak**; **14.4** in `llama-cli`) | **2.41 ± 0.16** (**2.57 peak**) | **11.5272 ± 1.702** | **`+0.7%` ΔPPL**; load avg `5.3–16.7` during runs |
| `TRITSPEED_FAST=5` (1-core noiseless → 6c quiet proj.) | ~18–22 | **~26.9** | **~26.9** | **~3.9** | — | `120.4 GMAC/s`/core (`M=32`), `105.6 GMAC/s` (`M=1`, DDR4-saturated) |
| **`TRITSPEED_FAST=6` (`q2_0_ptq1a`, `1.60 bpw` + `K6`/`ROWSPLIT`)** | — | — | — | **3.26** (2.43 under load ~6) | — | Base-9 10-trit/`u16` AVX2 (`+10.0%` vs `FAST=5`; `+6.5%` from `K6`/`ROWSPLIT`) |

With zero-cost speculative decoding (`--spec-type ngram-mod --spec-ngram-mod-n-max 32`) on top of `TRITSPEED_FAST=5`, lossless Python code-refactoring generation jumped **`+47%`** (`1.5 → 2.2 t/s` under load `13.5–16.7`, with prompt at `12.5–14.4 t/s`).

With `patches/0024–0028` (fused GQA attention `attn-fast`, `Q8_K` KV cache `-ctk q8_K -ctv q8_K`, `K6`/`GGML_ROWSPLIT` fusions, `X1_DRAFT_VOCAB=65536` shortlist `−31%` `d=2` step latency `990 → 679 ms`, `X1_MTP_ANCHOR_ONLY=1`, and `LLAMA_SPEC_ADAPT=1`) on `llama-server` with a grafted Qwen3.5-27B MTP head (host load `5.5–9.0`):

- **Code:** `2.66 → 3.15 t/s` (**`+18.4%`**, `73.9%` accept, **peak `4.16 t/s`**, `635/635` exact match)
- **JSON:** `2.31 → 3.43 t/s` (**`+48.5%`**, `75.0%` accept, `343/343` exact match)
- **Math:** `2.68 → 2.98 t/s` (**`+11.2%`**, `57.5%` accept, `608/608` exact match)

### Usage (`TRITSPEED_FAST`)

```bash
# Apply patches 0001..0028 to pinned stock llama.cpp (e087c6c)
./scripts/apply.sh llama.cpp-tritspeed
cmake -S llama.cpp-tritspeed -B llama.cpp-tritspeed/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF
cmake --build llama.cpp-tritspeed/build --target llama-bench llama-cli llama-server llama-perplexity test-q2_0-repack test-openset-opt -j

# Default (100% bit-exact to stock e087c6c):
OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0-5 \
  ./llama.cpp-tritspeed/build/bin/llama-bench -m Ternary-Bonsai-2.5-27B-Q2_0.gguf -ngl 0 -t 6 -p 128 -n 64

# Fastest opt-in prompt/decode mode (Unified Nibble-TL1 + L1d M=32 Mailman + 2D work-stealing):
TRITSPEED_FAST=5 OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0-5 \
  ./llama.cpp-tritspeed/build/bin/llama-cli -m Ternary-Bonsai-2.5-27B-Q2_0.gguf \
  -ngl 0 -t 6 --spec-type ngram-mod --spec-ngram-mod-n-max 32

# Bandwidth-minimized decode (1.60 bpw base-9 q2_0_ptq1a) + Q8_K KV cache + adaptive MTP server:
TRITSPEED_FAST=6 X1_DRAFT_VOCAB=65536 X1_MTP_ANCHOR_ONLY=1 LLAMA_SPEC_ADAPT=1 \
  OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0-5 \
  ./llama.cpp-tritspeed/build/bin/llama-server -m Ternary-Bonsai-2.5-27B-Q2_0.gguf \
  -ngl 0 -t 6 -ctk q8_K -ctv q8_K --mtp
```

## Layout

| Path | What |
|---|---|
| `upstream/PIN` | pinned llama.cpp (stock) and PrismML fork commits, model revision |
| `patches/` | our llama.cpp changes as a `git format-patch` series against the stock pin (from M1) |
| `scripts/apply.sh` | clones the stock pin, applies `patches/` with `git am`, prints the tree and the receipt |
| `scripts/fetch-models.sh` | downloads the pinned GGUFs and verifies them against digests from spec §2 |
| `bench/run.sh` | spec §6 benchmark; thread counts derived from the host (`bench/threads.sh`) |
| `tools/` | §5 harness: `ts-logits` (logits/greedy dumps), `q2stats.py` (code-11 and scale-pair counts) |
| `results/` | raw JSON + environment for each run |

## Milestones

| # | Milestone |
|---|---|
| M0 | Baseline and profile: stock and fork, CPU only |
| M1 | Repacked Q2_0 GEMV (+ basic GEMM), Arm dotprod |
| M2 | Q2_0 GEMM, Arm i8mm |
| M3 | x86 AVX2 (AVX-512 VNNI deferred) |
| M4 | Fused sign + FWHT + quantize, only if M0 shows > 3% |
| M5 | Benchmark report |

## Licences

Code in this repository is MIT (see `LICENSE`). llama.cpp and PrismML's fork are MIT (The ggml authors); kernel code
here is written fresh against stock types, and any code taken from elsewhere keeps its notice and is called out.
Patches `0024–0028` port and adapt runtime/kernel ideas from [opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm)
(MIT License, `Copyright (c) 2026 Open Set Labs`; see [`licenses/LICENSE-openset-llm`](licenses/LICENSE-openset-llm)).
The model weights are Apache-2.0 and are **linked, not redistributed**; per the model's `NOTICE.txt`, published results
credit "Created using Bonsai by Prism ML."
