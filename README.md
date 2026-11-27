# tritspeed

Fast CPU kernels for ternary `Q2_0` models in stock [llama.cpp](https://github.com/ggml-org/llama.cpp): repacked
GEMV/GEMM for the CPU backend (`ggml/src/ggml-cpu/repack.cpp`, `arch/arm`, `arch/x86`), with output that matches the
unpatched build and a benchmark anyone can rerun. First target: PrismML's
[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (`Q2_0` file). No GPU at any step.

**Status:** M0 (baseline and profile) in progress. No kernels yet.

The spec is [`docs/spec/ternary-cpu-kernel-spec-v1.md`](docs/spec/ternary-cpu-kernel-spec-v1.md) (v1, with errata).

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
The model weights are Apache-2.0 and are **linked, not redistributed**; per the model's `NOTICE.txt`, published results
credit "Created using Bonsai by Prism ML."
