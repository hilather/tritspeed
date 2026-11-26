#!/usr/bin/env bash
# M0 profile (spec §7): perf user-space sampling of decode (tg) and prompt processing (pp512), bucketed.
#   bench/profile.sh <llama-bench> <model> <T> <outdir>      (PERF=perf binary; cycles:u, no sysctl changes)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; B="$1"; M="$2"; T="$3"; O="$4"; mkdir -p "$O"
PERF="${PERF:-perf}"; export CUDA_VISIBLE_DEVICES=""
"$PERF" record -e cycles:u -F 499 -o "$O/pp512.data" -- "$B" -m "$M" -ngl 0 -t "$T" -p 512 -n 0 -r 1 -o json > "$O/pp512-bench.json" 2> "$O/pp512.err"
"$PERF" record -e cycles:u -F 499 -o "$O/tg64.data" -- "$B" -m "$M" -ngl 0 -t "$T" -p 0 -n 64 -r 1 -o json > "$O/tg64-bench.json" 2> "$O/tg64.err"
for k in pp512 tg64; do
  "$PERF" report -i "$O/$k.data" --stdio --no-children --sort symbol --percent-limit 0.01 2>/dev/null > "$O/$k-symbols.txt"
  python3 "$here/bench/buckets.py" "$O/$k-symbols.txt" > "$O/$k-buckets.md"
done
cat "$O"/*-buckets.md
