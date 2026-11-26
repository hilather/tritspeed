#!/usr/bin/env bash
# Spec §6 benchmark runner (the single entry point for any host). Usage:
#   LABEL=dev-only A_BIN=<stock build/bin> B_BIN=<fork build/bin> MODELS=<dir> bench/run.sh OUTDIR
# Configs: A = stock + Q2_0, B = fork + PTQ1_0, C = fork + PQ2_0 (CONFIGS="A B C" to choose).
# Thread counts come from bench/threads.sh (all performance cores, all cores). Order per T: A B C then C B A,
# each `llama-bench -m F -ngl 0 -t T -p 512 -n 128 -r 5 -o json`, then `-p 2048 -n 0 -r 1` once per config.
# Quiet check before each run is logged (not enforced unless QUIET_ENFORCE=1).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; source "$here/upstream/PIN"
OUT="${1:?outdir}"; mkdir -p "$OUT/raw"
LABEL="${LABEL:-dev-only}"; REPS="${REPS:-5}"; CONFIGS="${CONFIGS:-A B C}"
# Deviations from §6 are allowed only for dev runs and are recorded in env.json: ORDERS, PP2048=0, REPS<5, T_ONLY
ORDERS="${ORDERS:-fwd rev}"; PP2048="${PP2048:-1}"
MODELS="${MODELS:-$HOME/models/bonsai-2.5-27b/${MODEL_REV:0:8}}"
declare -A BIN=( [A]="${A_BIN:?}" [B]="${B_BIN:?}" [C]="${B_BIN}" )
declare -A FILE=( [A]=Ternary-Bonsai-2.5-27B-Q2_0.gguf [B]=Ternary-Bonsai-2.5-27B-PTQ1_0.gguf [C]=Ternary-Bonsai-2.5-27B-PQ2_0.gguf )
read -r TP TA < <("$here/bench/threads.sh" 2>"$OUT/threads.txt"); cat "$OUT/threads.txt"
TLIST="$TP"; [ "$TA" != "$TP" ] && TLIST="$TP $TA"; [ -n "${T_ONLY:-}" ] && TLIST="$T_ONLY"
export CUDA_VISIBLE_DEVICES=""
quiet() { # log loadavg + any other process above 10% CPU
  local la; la=$(cut -d' ' -f1 /proc/loadavg)
  local busy; busy=$(ps -eo pid,pcpu,comm --sort=-pcpu --no-headers | awk -v me=$$ '$2>10 && $1!=me' | head -5 | tr '\n' ';')
  echo "{\"t\":\"$(date -Is)\",\"loadavg1\":$la,\"busy\":\"$busy\"}" >> "$OUT/quiet.jsonl"
  if [ "${QUIET_ENFORCE:-0}" = 1 ] && awk -v l="$la" 'BEGIN{exit !(l>=1.0)}'; then echo "not quiet: $la $busy" >&2; return 1; fi
}
valid() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d else 1)" "$1" 2>/dev/null; }  # resume support
# env.json
{
  echo "{\"label\":\"$LABEL\",\"date\":\"$(date -Is)\",\"host\":\"$(hostname)\",\"kernel\":\"$(uname -r)\","
  echo "\"os\":\"$(. /etc/os-release; echo "$PRETTY_NAME")\",\"compiler\":\"$(gcc --version | head -1)\","
  echo "\"cmake\":\"$(cmake --version | head -1)\",\"mem_total_kb\":$(awk '/MemTotal/{print $2}' /proc/meminfo),"
  echo "\"protocol\":{\"reps\":$REPS,\"orders\":\"$ORDERS\",\"pp2048\":$PP2048,\"tlist\":\"$TLIST\"},"
  echo "\"threads\":{\"perf\":$TP,\"all\":$TA},\"stock\":\"$STOCK_SHA\",\"fork\":\"$FORK_SHA\",\"model_rev\":\"$MODEL_REV\","
  echo "\"stock_build\":\"$(git -C "${A_BIN}/../.." rev-parse HEAD 2>/dev/null)\",\"fork_build\":\"$(git -C "${B_BIN}/../.." rev-parse HEAD 2>/dev/null)\","
  echo "\"files\":{"; first=1; for c in $CONFIGS; do f=${FILE[$c]}; s=$(grep " $f\$" "$MODELS/SHA256SUMS" | cut -d' ' -f1)
    [ $first = 1 ] || echo ","; first=0; echo "\"$f\":\"$s\""; done; echo "}}"
} > "$OUT/env.json"
lscpu > "$OUT/lscpu.txt"; [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ] && cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor > "$OUT/governor.txt"
for T in $TLIST; do
  for order in $ORDERS; do
    seq=$CONFIGS; [ $order = rev ] && seq=$(echo $CONFIGS | tr ' ' '\n' | tac | tr '\n' ' ')
    for c in $seq; do
      if valid "$OUT/raw/$c-t$T-$order.json"; then echo "skip (done) $c T=$T $order"; continue; fi
      quiet || exit 5
      echo "$(date -Is) $c T=$T $order"
      "${BIN[$c]}/llama-bench" -m "$MODELS/${FILE[$c]}" -ngl 0 -t "$T" -p 512 -n 128 -r "$REPS" -o json \
        > "$OUT/raw/$c-t$T-$order.json" 2> "$OUT/raw/$c-t$T-$order.err"
    done
  done
  [ "$PP2048" = 1 ] && for c in $CONFIGS; do
    if valid "$OUT/raw/$c-t$T-pp2048.json"; then echo "skip (done) $c T=$T pp2048"; continue; fi
    quiet || exit 5
    echo "$(date -Is) $c T=$T pp2048"
    "${BIN[$c]}/llama-bench" -m "$MODELS/${FILE[$c]}" -ngl 0 -t "$T" -p 2048 -n 0 -r 1 -o json \
      > "$OUT/raw/$c-t$T-pp2048.json" 2> "$OUT/raw/$c-t$T-pp2048.err"
  done
done
if [ -x "${STREAM_BIN:-}" ]; then OMP_NUM_THREADS=$TP "$STREAM_BIN" > "$OUT/stream-t$TP.txt"; fi
python3 "$here/bench/summarize.py" "$OUT" | tee "$OUT/summary.md"
