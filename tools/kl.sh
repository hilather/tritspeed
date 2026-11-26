#!/usr/bin/env bash
# §5.3 KL: tools/kl.sh base|test <llama-perplexity> <model> <T> <ref.kld> [log]
# Text: wikitext-2-raw test (linked, not redistributed; sha256 pinned below). 64 chunks of 512.
set -euo pipefail
WT_URL=https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
TXT="${WT_TXT:-$HOME/models/wikitext-2-raw/wiki.test.raw}"
if [ ! -f "$TXT" ]; then d=$(dirname "$TXT"); mkdir -p "$d"; curl -sfL -o "$d/wt2.zip" "$WT_URL"; unzip -o -j -q "$d/wt2.zip" '*wiki.test.raw' -d "$d"; fi
echo "text $TXT sha256 $(sha256sum "$TXT" | cut -d' ' -f1)"
mode=$1; bin=$2; m=$3; T=$4; kld=$5
if [ "$mode" = base ]; then "$bin" -m "$m" -ngl 0 -t "$T" -f "$TXT" -c 512 --chunks "${CHUNKS:-64}" --kl-divergence-base "$kld"
else "$bin" -m "$m" -ngl 0 -t "$T" -f "$TXT" -c 512 --chunks "${CHUNKS:-64}" --kl-divergence-base "$kld" --kl-divergence; fi
