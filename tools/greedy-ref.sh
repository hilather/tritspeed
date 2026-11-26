#!/usr/bin/env bash
# §5.3 greedy set: tools/greedy-ref.sh <ts-logits> <model> <T> <out.jsonl>  (prompts-v1.jsonl, 256 tokens, greedy)
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
tmp=$(mktemp); python3 -c "import json,sys;sys.stdout.write(''.join(json.loads(l)['text']+'\0' for l in open('$here/bench/prompts-v1.jsonl')))" > "$tmp"
"$1" gen -m "$2" -t "$3" -f "$tmp" -n "${N:-256}" -o "$4"; rm -f "$tmp"
