#!/usr/bin/env bash
# Standalone MiniCPM5 packed TritSpeed benchmark & Layer-1 parity probe.
# Runs single-stream llama-bench (pp128/pp512/tg128), multi-stream llama-batched-bench
# (npl=1,2,3,4,6,8,16), and optional Layer-1 real-weight parity verification.
#
# Usage:
#   scripts/probe_minicpm5_alone.sh \
#     --bin-dir /path/to/llama.cpp-tritspeed/build/bin \
#     --v2-model /path/to/minicpm5-brew3bit-ptq303-ts2-v2-q8q6k.gguf \
#     [--v1-model /path/to/minicpm5-brew3bit-ptq303-ts2-v1-bf16.gguf] \
#     [--bundle /path/to/s4_klmckp_ptq303_fable_postmerge.pt] \
#     [--row /path/to/cell-neon-ptq303-split320] \
#     [--python python3] [--device cuda] [--reps 3] [--out-json layer1-parity.json]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR=""
V2_MODEL=""
V1_MODEL=""
BUNDLE=""
ROW_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
REF_DEVICE="cuda"
REPS=3
OUT_JSON=""

while [ $# -gt 0 ]; do
    case "$1" in
        --bin-dir)  BIN_DIR="$2"; shift 2 ;;
        --v2-model) V2_MODEL="$2"; shift 2 ;;
        --v1-model) V1_MODEL="$2"; shift 2 ;;
        --bundle)   BUNDLE="$2"; shift 2 ;;
        --row)      ROW_DIR="$2"; shift 2 ;;
        --python)   PYTHON_BIN="$2"; shift 2 ;;
        --device)   REF_DEVICE="$2"; shift 2 ;;
        --reps)     REPS="$2"; shift 2 ;;
        --out-json) OUT_JSON="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

[ -n "$BIN_DIR" ]  || { echo "ERROR: --bin-dir is required" >&2; exit 2; }
[ -n "$V2_MODEL" ] || { echo "ERROR: --v2-model is required" >&2; exit 2; }

echo "=== PROBE START: $(date -Iseconds) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv || true
fi

echo "=== 1. Variant 2 (q8_q6k) llama-bench (pp128, pp512, tg128, -r $REPS) ==="
"$BIN_DIR/llama-bench" \
    -m "$V2_MODEL" \
    -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 128,512 -n 128 -r "$REPS"

if [ -n "$V1_MODEL" ]; then
    echo "=== 2. Variant 1 (bf16) llama-bench (pp512, tg128, -r $REPS) ==="
    "$BIN_DIR/llama-bench" \
        -m "$V1_MODEL" \
        -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r "$REPS"
fi

if [ -x "$BIN_DIR/llama-batched-bench" ]; then
    echo "=== 3. Variant 2 (q8_q6k) llama-batched-bench (npl=1,2,3,4,6,8,16) ==="
    "$BIN_DIR/llama-batched-bench" \
        -m "$V2_MODEL" \
        -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 \
        -c 4096 -b 2048 -ub 512 -npp 32 -ntg 32 -npl 1,2,3,4,6,8,16 -pps
fi

if [ -n "$BUNDLE" ] && [ -n "$ROW_DIR" ]; then
    PARITY_GGUF="${V1_MODEL:-$V2_MODEL}"
    echo "=== 4. Layer-1 Real-Weight Parity & Timing (T=1, 16, 512) ==="
    EXTRA_ARGS=()
    if [ -n "$OUT_JSON" ]; then
        EXTRA_ARGS+=(--out-json "$OUT_JSON")
    fi
    "$PYTHON_BIN" "$ROOT/tools/verify_layer1_parity.py" \
        --bin "$BIN_DIR/test-tritspeed-v2" \
        --gguf "$PARITY_GGUF" \
        --bundle "$BUNDLE" \
        --row "$ROW_DIR" \
        --layer 1 --device "$REF_DEVICE" --bench 15 \
        "${EXTRA_ARGS[@]}"
fi

echo "=== PROBE END: $(date -Iseconds) ==="
