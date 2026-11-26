#!/usr/bin/env bash
# Build STREAM (McCalpin, v5.10; fetched, not redistributed) for the §6 bandwidth line: bench/stream.sh <outdir> -> <outdir>/stream
set -euo pipefail
d="$1"; mkdir -p "$d"; cd "$d"
[ -f stream.c ] || curl -sfL -o stream.c https://www.cs.virginia.edu/stream/FTP/Code/stream.c
echo "stream.c sha256 $(sha256sum stream.c | cut -d' ' -f1)"
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=80000000 -DNTIMES=10 stream.c -o stream
