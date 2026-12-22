#!/usr/bin/env bash
# Live cross-repo PR 6 -> PR 2 synthetic mini-Qwen4 end-to-end verification script.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
bin_dir=${1:?usage: scripts/test-e2e-synth.sh <llama-build-bin-dir> [pr6-qwen4-dir] [python-bin]}
pr6_dir=${2:-/home/brewerm/antigravity-local-ai-research/v2-worktrees/ternary-recovery-pr6/tools/brew3bit/qwen4}
py_bin=${3:-/home/brewerm/venvs/t05-build/bin/python}

exec "$py_bin" -B "$root/tests/e2e_qwen4_synth.py" --pr6-dir "$pr6_dir" --bin-dir "$bin_dir"
