# Metal 4 fast prefill (V2-50: on by default)

On Apple GPUs with Metal 4 tensor support (`has_tensor`, M5/M6 class), tritspeed
now uses the Metal 4 Neural Accelerator prefill by default:

- pure-PTQ experts (TS_PTQ1_0 / TS_PTQ2_0): NAX matmul2d prefill instead of the SIMT path
- the GQA-grouped Sparse FlashAttention tensor path (head size 256, GQA 8, F16/BF16 KV)

Older Macs (no tensor support) are unaffected: they keep the SIMT path whatever the switch says.

## Switches

| Variable | Default | Effect |
|---|---|---|
| `TRITSPEED_METAL4_FAST_PREFILL` | `1` | `0` turns the fast prefill off and gives output bit-identical to the pre-V2-47 Metal path |
| `TRITSPEED_EXACT_FP32` | unset | `1` forces every bit-exact path (overrides the fast prefill and FP16) |
| `TRITSPEED_METAL_PTQ_PREC` | `fp32` | `fp16` opts in to FP16-input / FP32-accum PTQ prefill (faster again, also non-exact) |
| `TRITSPEED_METAL_PTQ_TENSOR`, `TRITSPEED_METAL_SPARSE_FA_TENSOR` | follow the fast-prefill switch | debug overrides for each half |

Use `TRITSPEED_METAL4_FAST_PREFILL=0` when you need runs that are bit-identical to the
SIMT Metal kernels (regression diffs, parity checks).

## Why it is on (measured Dec 21-22 2026, Apple M6, 12 GPU cores, 32 GB)

Model: twinplane Qwen4 (`qwen4-twinplane-s0200-ts-ptq.llama.gguf`, sha256 a51d5d7a…).
Builds: PR 53 head (baseline) and main 26b15f3d with the switch set by environment.

Reading speed, single stream (tok/s, prompts of 2.9k / 15.6k / 64.6k tokens):

| Path | 2.9k | 15.6k | 64.6k |
|---|---|---|---|
| exact (baseline) | 176 | 172 | 169 |
| fast prefill | 501 | 497 | 482 |
| fast + FP16 | 634 | 624 | 599 |

A 64.6k-token prompt takes 136 s instead of 386 s. Answer speed is unchanged (about 43 tok/s);
peak wired memory is unchanged (18.8 GB). Four concurrent 12.3k-token prompts: 481 tok/s
total reading against 170.

Quality, fast prefill against the exact path:

| Read | Exact | Fast prefill | Fast + FP16 |
|---|---|---|---|
| TriviaQA 500, thinking off | 352 | 354 | 356 |
| TriviaQA 500, thinking high | 299 | 298 | - |
| WikiText-2 PPL (4 x 4096) | 5.8385 | 5.8384 | 5.8274 |
| Mean KLD vs exact logits | 0 | 0.0076 | 0.0070 |
| Same top-1 token | 100% | 97.0% | 96.9% |

The fast path is not bit-exact (matmul2d reduction order and half Q/P inputs in the sparse
FA path). Its effect on outputs is small: run-to-run 8-slot batching alone changes 14-18 of
500 trivia answers on the exact path, fast prefill changes 31.
