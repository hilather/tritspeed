#!/usr/bin/env bash
# Apply the tritspeed patch series to the pinned stock llama.cpp and print the receipt.
# usage: scripts/apply.sh [dest-dir]   (default: ./llama.cpp-tritspeed)
# LLAMA_SRC overrides the clone source (default: STOCK_REPO from upstream/PIN).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
dest=${1:-llama.cpp-tritspeed}
pin=$(sed -n 's/^STOCK_SHA=//p' "$root/upstream/PIN")
repo=$(sed -n 's/^STOCK_REPO=//p' "$root/upstream/PIN")
src=${LLAMA_SRC:-$repo}
[ -n "$pin" ] || { echo "no STOCK_SHA in upstream/PIN" >&2; exit 1; }
[ -e "$dest" ] && { echo "$dest exists" >&2; exit 1; }

# Handle local shallow/grafted clones cleanly (--no-hardlinks avoids local shallow clone failures)
if [ -d "$src" ]; then
    git clone --quiet --no-hardlinks --no-checkout "$src" "$dest"
else
    git clone --quiet --no-checkout "$src" "$dest"
fi

cd "$dest"
git -c advice.detachedHead=false checkout --quiet "$pin"

shopt -s nullglob
patches=("$root"/patches/*.patch)
[ ${#patches[@]} -gt 0 ] || { echo "no patches found in $root/patches" >&2; exit 1; }

GIT_COMMITTER_NAME=${GIT_COMMITTER_NAME:-tritspeed-apply} \
GIT_COMMITTER_EMAIL=${GIT_COMMITTER_EMAIL:-tritspeed-apply@localhost} \
    git -c commit.gpgSign=false am --quiet "${patches[@]}"

# Receipt: sha256 of the diff pin..HEAD with the known git config and attribute knobs pinned, so the usual
# local settings cannot change it; an unusual local config still can. The printed tree is authoritative.
tree=$(git rev-parse 'HEAD^{tree}')
unset GIT_DIFF_OPTS GIT_EXTERNAL_DIFF
if ! diff=$(GIT_ATTR_NOSYSTEM=1 git -c core.attributesFile=/dev/null -c diff.algorithm=histogram \
        -c diff.context=3 -c diff.interHunkContext=0 -c diff.relative=false -c diff.indentHeuristic=true \
        -c diff.suppressBlankEmpty=false -c core.quotePath=true \
        diff --no-color --no-ext-diff --no-textconv -O/dev/null --abbrev=8 --src-prefix=i/ --dst-prefix=w/ "$pin" HEAD); then
    echo "git diff failed; no receipt" >&2
    exit 1
fi
receipt=$(printf '%s\n' "$diff" | sha256sum | cut -d' ' -f1)
if [ -f "$root/CMakePresets.json" ]; then
    cp "$root/CMakePresets.json" "$PWD/CMakeUserPresets.json"
    mkdir -p "$PWD/.git/info"
    grep -qxF "CMakeUserPresets.json" "$PWD/.git/info/exclude" 2>/dev/null || echo "CMakeUserPresets.json" >> "$PWD/.git/info/exclude"
fi
if [ -d "$root/kernels/include" ] && [ -d "$root/kernels/csrc" ]; then
    mkdir -p "$PWD/src/tritspeed" "$PWD/.git/info"
    for f in tritspeed_common.h tritspeed_direct_io.h tritspeed_usage_profile.h tritspeed_tsv5_ple2.h; do
        [ -f "$root/kernels/include/$f" ] && cp "$root/kernels/include/$f" "$PWD/src/tritspeed/$f"
    done
    for f in ts_direct_io_common.cpp ts_direct_io_linux_uring.cpp ts_direct_io_apple_mtlio.mm ts_direct_io_win_iocp.cpp tsv5_ple2_reader.cpp; do
        [ -f "$root/kernels/csrc/$f" ] && cp "$root/kernels/csrc/$f" "$PWD/src/tritspeed/$f"
    done
    grep -qxF "src/tritspeed/" "$PWD/.git/info/exclude" 2>/dev/null || echo "src/tritspeed/" >> "$PWD/.git/info/exclude"
fi
echo "pin $pin"
echo "head tree $tree"
echo "receipt $receipt"
