#!/usr/bin/env bash
# Build tritspeed tools against a llama.cpp build dir: tools/build-tools.sh <llama.cpp checkout> [build-dir]
set -euo pipefail
src="$1"; bld="${2:-$src/build-cpu}"; here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$bld/tritspeed"

g++ -O2 -std=c++17 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" "$here/ts-logits.cpp" \
  -L"$bld/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$bld/bin" -o "$bld/tritspeed/ts-logits"
echo "$bld/tritspeed/ts-logits"

gcc -O2 -std=c11 -Wall -Wextra -I"$src/ggml/include" "$here/ts_gguf/ts-gguf-check.c" \
  -L"$bld/bin" -lggml -lggml-base -lm -Wl,-rpath,"$bld/bin" -o "$bld/tritspeed/ts-gguf-check"
echo "$bld/tritspeed/ts-gguf-check"

g++ -O2 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" "$here/ts_gguf/ts-pack-eval.cpp" \
  -L"$bld/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$bld/bin" -o "$bld/tritspeed/ts-pack-eval"
echo "$bld/tritspeed/ts-pack-eval"

g++ -O2 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" "$here/ts_convert/llama-ts-capture.cpp" \
  -L"$bld/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$bld/bin" -o "$bld/tritspeed/llama-ts-capture"
echo "$bld/tritspeed/llama-ts-capture"

g++ -O2 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" "$here/ts-decode-bench.cpp" \
  -L"$bld/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$bld/bin" -o "$bld/tritspeed/ts-decode-bench"
echo "$bld/tritspeed/ts-decode-bench"
