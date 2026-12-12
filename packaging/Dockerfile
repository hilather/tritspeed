# TritSpeed v2 Multi-Stage CUDA + Direct-NVMe (`liburing`) Container
#
# Portable CPU baseline (`MARCH_FLAGS=-march=x86-64-v3`, AVX2+FMA+BMI2, override
# via `--build-arg MARCH_FLAGS=...` for arm64/GB10 or AVX-512 hosts).
#
# Note on Docker seccomp & `io_uring`:
#   TritSpeed's `ts_direct_io` NEVER enables `IORING_SETUP_SQPOLL` by default,
#   and automatically falls back to a concurrent `preadv2` worker pool if the
#   container seccomp profile returns `EPERM`/`ENOSYS` for `io_uring_setup()`.
#   For maximum NVMe bandwidth, mount model storage with `--security-opt seccomp=unconfined`
#   or allow `io_uring_setup`/`io_uring_enter`/`io_uring_register`.

FROM nvidia/cuda:12.8.0-devel-ubuntu24.04 AS builder

ARG MARCH_FLAGS="-march=x86-64-v3"
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        liburing-dev \
        pkg-config \
        python3 \
        python3-numpy \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src/tritspeed
COPY . .

# Build portable Direct-IO + TSV5PLE2 + CPU native libraries (no non-portable -march=native!)
RUN make -C kernels direct_io cpu MARCH_FLAGS="${MARCH_FLAGS}"

FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        liburing2 \
        python3 \
        python3-numpy \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/tritspeed/kernels/build/libts_*.so /usr/local/lib/
COPY --from=builder /src/tritspeed/kernels/include/tritspeed_*.h /usr/local/include/
COPY --from=builder /src/tritspeed/tools/tritspeed_cli.py /usr/local/bin/tritspeed-cli
COPY --from=builder /src/tritspeed/tools/tritspeed_pack_tses.py /usr/local/bin/tritspeed-pack-tses
RUN chmod +x /usr/local/bin/tritspeed-cli /usr/local/bin/tritspeed-pack-tses && ldconfig

ENV TRITSPEED_FAST=0
EXPOSE 8080

# Run hardware profiler CLI by default (pass `--self-test`, `--json`, or `--launch -m /models/...`)
ENTRYPOINT ["/usr/local/bin/tritspeed-cli"]
CMD ["--self-test"]
