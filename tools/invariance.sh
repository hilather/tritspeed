#!/usr/bin/env bash
# §5.2 thread invariance: tools/invariance.sh <ts-logits> <model> <outdir> [T...]
# Default T list: 1 4 10 20 clipped to this host's T_ALL, plus T_PERF and T_ALL. Bit-identical sha of the first 64
# positions' logits and identical 64 greedy tokens are required across all T.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; tl="$1"; m="$2"; out="$3"; shift 3; mkdir -p "$out"
if [ $# -gt 0 ]; then TS="$*"; else read -r TP TA < <("$here/bench/threads.sh" 2>/dev/null)
  TS=$( (for t in 1 4 10 20 $TP $TA; do [ $t -le $TA ] && echo $t; done) | sort -n | uniq | tr '\n' ' '); fi
: > "$out/invariance.txt"
for T in $TS; do
  toks=$("$tl" inv -m "$m" -t "$T" -f "$here/bench/invariance-prompt.txt" -o "$out/logits-t$T.bin" 2>"$out/inv-t$T.err")
  echo "T=$T logits_sha256=$(sha256sum "$out/logits-t$T.bin" | cut -d' ' -f1) tokens_sha256=$(echo "$toks" | sha256sum | cut -d' ' -f1)" | tee -a "$out/invariance.txt"
  echo "$toks" > "$out/tokens-t$T.txt"; rm -f "$out/logits-t$T.bin"
done
n=$(cut -d' ' -f2,3 "$out/invariance.txt" | sort -u | wc -l)
[ "$n" = 1 ] && echo "PASS: bit-identical across T={$TS}" | tee -a "$out/invariance.txt" || { echo "FAIL: $n distinct results" | tee -a "$out/invariance.txt"; exit 1; }
