#!/usr/bin/env bash
# Fetch the pinned Bonsai 2.5 27B GGUFs and verify them against digests materialized from spec section 2
# (the Hub tree has no SHA256SUMS; we write it ourselves before checking). Rerunnable: skips verified files.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; source "$here/upstream/PIN"
DEST="${MODELS_DIR:-$HOME/models/bonsai-2.5-27b/${MODEL_REV:0:8}}"
MIN_FREE_GB="${MIN_FREE_GB:-40}"
mkdir -p "$DEST"; cd "$DEST"
# name  size_bytes  sha256   (Q2_0 + PTQ1_0 from spec §2; PQ2_0 from the Hub API at MODEL_REV, read 2026-11-26)
cat > SHA256SUMS.expected <<'SUMS'
84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa  Ternary-Bonsai-2.5-27B-Q2_0.gguf
929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85  Ternary-Bonsai-2.5-27B-PQ2_0.gguf
SUMS
declare -A SIZE=( [Ternary-Bonsai-2.5-27B-Q2_0.gguf]=7673194848 [Ternary-Bonsai-2.5-27B-PTQ1_0.gguf]=5993834848 [Ternary-Bonsai-2.5-27B-PQ2_0.gguf]=7253354848 )
FILES="${FILES:-Ternary-Bonsai-2.5-27B-Q2_0.gguf Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Ternary-Bonsai-2.5-27B-PQ2_0.gguf}"
for f in $FILES; do
  if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "${SIZE[$f]}" ] && grep " $f\$" SHA256SUMS.expected | sha256sum -c --status; then
    echo "ok (cached) $f"; continue; fi
  need=$(( ${SIZE[$f]} / 1024 / 1024 / 1024 + 1 ))
  free=$(df --output=avail -BG "$DEST" | tail -1 | tr -dc 0-9)
  if [ $(( free - need )) -lt "$MIN_FREE_GB" ]; then echo "STOP: $f needs ${need}G, free ${free}G, floor ${MIN_FREE_GB}G" >&2; exit 3; fi
  echo "fetch $f (${need}G, free ${free}G) $(date -Is)"
  hf download "$MODEL_REPO" "$f" --revision "$MODEL_REV" --local-dir "$DEST"
  [ "$(stat -c %s "$f")" = "${SIZE[$f]}" ] || { echo "size mismatch $f" >&2; exit 4; }
done
for f in $FILES; do grep " $f\$" SHA256SUMS.expected; done > SHA256SUMS
sha256sum -c SHA256SUMS
echo "verified $(date -Is)"
