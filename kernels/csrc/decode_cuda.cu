// Section A: Native CUDA C++17 packed-plane decode kernels for tritspeed.
// Target: GB10 (SM 12.x) and general SM 8.0+ GPUs.
// Build:  nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC decode_cuda.cu -o libts_decode_cuda.so
//
// Conforms strictly to kernels/include/tritspeed_common.h ABI.

#include "../include/tritspeed_common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f; // 1.0 / sqrt(128.0)

__constant__ int8_t d_ts_r128_signs[128] = {
    -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1,  1,  1,  1,
     1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1,  1, -1,
    -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1,  1, -1,
    -1, -1, -1, -1, -1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,
    -1,  1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1,
    -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  1,
    -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1,  1, -1
};

struct PlanePtrs2Bit {
    const uint8_t*  packed[TS_MAX_PLANES];
    const uint16_t* scales[TS_MAX_PLANES];
};

struct PlanePtrsPtq {
    const uint8_t* blocks[TS_MAX_PLANES];
};

__device__ __forceinline__ float load_f16_as_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ void store_4_typed(
    void* out,
    size_t idx,
    float v0,
    float v1,
    float v2,
    float v3,
    int out_dtype
) {
    if (out_dtype == TS_DTYPE_FP32) {
        float4* dst = reinterpret_cast<float4*>(static_cast<float*>(out) + idx);
        *dst = make_float4(v0, v1, v2, v3);
    } else if (out_dtype == TS_DTYPE_FP16) {
        __half* dst = static_cast<__half*>(out) + idx;
        __half2 h01 = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
        __half2 h23 = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
        reinterpret_cast<__half2*>(dst)[0] = h01;
        reinterpret_cast<__half2*>(dst)[1] = h23;
    } else {
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out) + idx;
        __nv_bfloat162 b01 = __halves2bfloat162(__float2bfloat16_rn(v0), __float2bfloat16_rn(v1));
        __nv_bfloat162 b23 = __halves2bfloat162(__float2bfloat16_rn(v2), __float2bfloat16_rn(v3));
        reinterpret_cast<__nv_bfloat162*>(dst)[0] = b01;
        reinterpret_cast<__nv_bfloat162*>(dst)[1] = b23;
    }
}

__device__ __forceinline__ void warp_fwht_128_unrotate(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    int lane,
    int rotation
) {
    if (rotation == TS_ROT_NONE) {
        return;
    }
    // h = 1 (in-thread)
    {
        const float a0 = v0 + v1;
        const float b0 = v0 - v1;
        const float a1 = v2 + v3;
        const float b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    // h = 2 (in-thread)
    {
        const float a0 = v0 + v2;
        const float b0 = v0 - v2;
        const float a1 = v1 + v3;
        const float b1 = v1 - v3;
        v0 = a0; v2 = b0; v1 = a1; v3 = b1;
    }
    // h = 4, 8, 16, 32, 64 (warp butterfly via __shfl_xor_sync)
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, delta);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, delta);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, delta);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, delta);
        const bool hi = (lane & delta) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }

    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    if (rotation == TS_ROT_SIGNED_R128) {
        const int base = lane << 2;
        v0 *= static_cast<float>(d_ts_r128_signs[base + 0]);
        v1 *= static_cast<float>(d_ts_r128_signs[base + 1]);
        v2 *= static_cast<float>(d_ts_r128_signs[base + 2]);
        v3 *= static_cast<float>(d_ts_r128_signs[base + 3]);
    }
}

// ---------------------------------------------------------------------------
// 1. 2-bit unpack to int8 (vectorized uint32 -> 16 trits/thread + tail)
// ---------------------------------------------------------------------------
__global__ void k_unpack_2bit_u32(
    const uint8_t* __restrict__ packed,
    int8_t* __restrict__ out_trits,
    size_t n_trits
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n_vec = n_trits >> 4; // groups of 16 trits (4 packed bytes)

    if (tid < n_vec) {
        const uint32_t word = reinterpret_cast<const uint32_t*>(packed)[tid];
        char4* dst = reinterpret_cast<char4*>(out_trits) + (tid << 2);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte_val = (word >> (8 * b)) & 0xFFu;
            char4 c4;
            c4.x = static_cast<signed char>((byte_val & 0x03u) - 1);
            c4.y = static_cast<signed char>(((byte_val >> 2) & 0x03u) - 1);
            c4.z = static_cast<signed char>(((byte_val >> 4) & 0x03u) - 1);
            c4.w = static_cast<signed char>(((byte_val >> 6) & 0x03u) - 1);
            dst[b] = c4;
        }
        return;
    }

    // Handle tail (< 16 trits) on the first thread past n_vec
    if (tid == n_vec) {
        for (size_t i = n_vec << 4; i < n_trits; ++i) {
            const uint8_t byte_val = packed[i >> 2];
            const unsigned shift = static_cast<unsigned>((i & 3u) << 1);
            out_trits[i] = static_cast<int8_t>(((byte_val >> shift) & 0x03u) - 1);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 5-trit PTQ1_0 decode to int8 + fp16 scales (1 warp per 128-trit block)
// ---------------------------------------------------------------------------
__global__ void k_decode_ptq1_0_i8(
    const uint8_t* __restrict__ blocks,
    int8_t* __restrict__ out_trits,
    uint16_t* __restrict__ out_scales_f16,
    size_t n_blocks
) {
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= n_blocks) return;

    const uint8_t* blk = blocks + warp_id * TS_BLOCK_PTQ1_0_BYTES;
    int8_t* dst = out_trits + warp_id * 128u;

    if (lane < 16) {
        uint32_t c = blk[lane];
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            const uint32_t p = c * 3u;
            dst[16 * i + lane] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    } else if (lane < 24) {
        const int l8 = lane - 16;
        uint32_t c = blk[lane];
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            const uint32_t p = c * 3u;
            dst[80 + 8 * i + l8] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    } else if (lane < 26) {
        const int l2 = lane - 24;
        uint32_t c = blk[lane];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t p = c * 3u;
            dst[120 + 2 * i + l2] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    } else if (lane == 26 && out_scales_f16 != nullptr) {
        out_scales_f16[warp_id] =
            static_cast<uint16_t>(blk[26]) | (static_cast<uint16_t>(blk[27]) << 8);
    }
}

// ---------------------------------------------------------------------------
// 3a. Fused 2-bit n-plane dequant (NO rotation, vectorized uint32 = 16 w/thread)
// ---------------------------------------------------------------------------
__global__ void k_dequant_2bit_nplane_vec4(
    int n_planes,
    PlanePtrs2Bit ptrs,
    void* __restrict__ out,
    int M,
    int K,
    int group_size,
    int out_dtype
) {
    const size_t total_vec = static_cast<size_t>(M) * static_cast<size_t>(K >> 4);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_vec) return;

    const int vecs_per_row = K >> 4;
    const int m = static_cast<int>(tid / vecs_per_row);
    const int v = static_cast<int>(tid % vecs_per_row);
    const int k_base = v << 4;
    const int g = k_base / group_size;
    const int n_groups = K / group_size;
    const size_t s_idx = static_cast<size_t>(m) * n_groups + g;
    const size_t p_u32_idx = tid;

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    #pragma unroll
    for (int p = 0; p < TS_MAX_PLANES; ++p) {
        if (p >= n_planes) break;
        const uint32_t word = reinterpret_cast<const uint32_t*>(ptrs.packed[p])[p_u32_idx];
        const float s = load_f16_as_f32(ptrs.scales[p][s_idx]);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t bv = (word >> (8 * b)) & 0xFFu;
            const int o = b << 2;
            acc[o + 0] = fmaf(static_cast<float>(static_cast<int>(bv & 0x03u) - 1), s, acc[o + 0]);
            acc[o + 1] = fmaf(static_cast<float>(static_cast<int>((bv >> 2) & 0x03u) - 1), s, acc[o + 1]);
            acc[o + 2] = fmaf(static_cast<float>(static_cast<int>((bv >> 4) & 0x03u) - 1), s, acc[o + 2]);
            acc[o + 3] = fmaf(static_cast<float>(static_cast<int>((bv >> 6) & 0x03u) - 1), s, acc[o + 3]);
        }
    }

    const size_t out_base = static_cast<size_t>(m) * K + k_base;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int o = b << 2;
        store_4_typed(out, out_base + o, acc[o + 0], acc[o + 1], acc[o + 2], acc[o + 3], out_dtype);
    }
}

// ---------------------------------------------------------------------------
// 3b. Fused 2-bit n-plane dequant (NO rotation, general group_size % 4 == 0)
// ---------------------------------------------------------------------------
__global__ void k_dequant_2bit_nplane_byte(
    int n_planes,
    PlanePtrs2Bit ptrs,
    void* __restrict__ out,
    int M,
    int K,
    int group_size,
    int out_dtype
) {
    const size_t total_bytes = static_cast<size_t>(M) * static_cast<size_t>(K >> 2);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_bytes) return;

    const int bytes_per_row = K >> 2;
    const int m = static_cast<int>(tid / bytes_per_row);
    const int bj = static_cast<int>(tid % bytes_per_row);
    const int k_base = bj << 2;
    const int g = k_base / group_size;
    const int n_groups = K / group_size;
    const size_t s_idx = static_cast<size_t>(m) * n_groups + g;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (int p = 0; p < TS_MAX_PLANES; ++p) {
        if (p >= n_planes) break;
        const uint8_t bv = ptrs.packed[p][tid];
        const float s = load_f16_as_f32(ptrs.scales[p][s_idx]);
        v0 = fmaf(static_cast<float>(static_cast<int>(bv & 0x03u) - 1), s, v0);
        v1 = fmaf(static_cast<float>(static_cast<int>((bv >> 2) & 0x03u) - 1), s, v1);
        v2 = fmaf(static_cast<float>(static_cast<int>((bv >> 4) & 0x03u) - 1), s, v2);
        v3 = fmaf(static_cast<float>(static_cast<int>((bv >> 6) & 0x03u) - 1), s, v3);
    }

    store_4_typed(out, tid << 2, v0, v1, v2, v3, out_dtype);
}

// ---------------------------------------------------------------------------
// 3c. Fused 2-bit n-plane dequant + warp-level H128 unrotation (1 warp / 128 w)
// ---------------------------------------------------------------------------
__global__ void k_dequant_2bit_nplane_rot128(
    int n_planes,
    PlanePtrs2Bit ptrs,
    void* __restrict__ out,
    int M,
    int K,
    int group_size,
    int out_dtype,
    int rotation
) {
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int blocks_per_row = K >> 7; // K / 128
    const size_t total_blocks = static_cast<size_t>(M) * blocks_per_row;
    if (warp_id >= total_blocks) return;

    const int m = static_cast<int>(warp_id / blocks_per_row);
    const int b128 = static_cast<int>(warp_id % blocks_per_row);
    const int k_base = (b128 << 7) + (lane << 2);
    const int g = k_base / group_size;
    const int n_groups = K / group_size;
    const size_t s_idx = static_cast<size_t>(m) * n_groups + g;
    const size_t byte_idx = (static_cast<size_t>(m) * K + k_base) >> 2;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    #pragma unroll
    for (int p = 0; p < TS_MAX_PLANES; ++p) {
        if (p >= n_planes) break;
        const uint8_t bv = ptrs.packed[p][byte_idx];
        const float s = load_f16_as_f32(ptrs.scales[p][s_idx]);
        v0 = fmaf(static_cast<float>(static_cast<int>(bv & 0x03u) - 1), s, v0);
        v1 = fmaf(static_cast<float>(static_cast<int>((bv >> 2) & 0x03u) - 1), s, v1);
        v2 = fmaf(static_cast<float>(static_cast<int>((bv >> 4) & 0x03u) - 1), s, v2);
        v3 = fmaf(static_cast<float>(static_cast<int>((bv >> 6) & 0x03u) - 1), s, v3);
    }

    warp_fwht_128_unrotate(v0, v1, v2, v3, lane, rotation);
    store_4_typed(out, static_cast<size_t>(m) * K + k_base, v0, v1, v2, v3, out_dtype);
}

// ---------------------------------------------------------------------------
// 4. Fused PTQ1_0 n-plane dequant + optional warp-level H128 unrotation
// ---------------------------------------------------------------------------
constexpr int kPtqWarpsPerBlock = 4;

__global__ void k_dequant_ptq1_0_nplane(
    int n_planes,
    PlanePtrsPtq ptrs,
    void* __restrict__ out,
    int M,
    int K,
    int out_dtype,
    int rotation
) {
    __shared__ float smem[kPtqWarpsPerBlock][128];

    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * kPtqWarpsPerBlock + warp_in_blk;
    const size_t total_blocks = static_cast<size_t>(M) * static_cast<size_t>(K >> 7);
    if (warp_id >= total_blocks) return;

    float* tile = smem[warp_in_blk];

    #pragma unroll
    for (int p = 0; p < TS_MAX_PLANES; ++p) {
        if (p >= n_planes) break;
        const uint8_t* blk = ptrs.blocks[p] + warp_id * TS_BLOCK_PTQ1_0_BYTES;
        const uint16_t s_bits = static_cast<uint16_t>(blk[26]) | (static_cast<uint16_t>(blk[27]) << 8);
        const float s = load_f16_as_f32(s_bits);

        if (lane < 16) {
            uint32_t c = blk[lane];
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                const uint32_t prod = c * 3u;
                const float t = static_cast<float>(static_cast<int>(prod >> 8) - 1);
                const int idx = 16 * i + lane;
                tile[idx] = (p == 0) ? (t * s) : fmaf(t, s, tile[idx]);
                c = prod & 0xFFu;
            }
        } else if (lane < 24) {
            const int l8 = lane - 16;
            uint32_t c = blk[lane];
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                const uint32_t prod = c * 3u;
                const float t = static_cast<float>(static_cast<int>(prod >> 8) - 1);
                const int idx = 80 + 8 * i + l8;
                tile[idx] = (p == 0) ? (t * s) : fmaf(t, s, tile[idx]);
                c = prod & 0xFFu;
            }
        } else if (lane < 26) {
            const int l2 = lane - 24;
            uint32_t c = blk[lane];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t prod = c * 3u;
                const float t = static_cast<float>(static_cast<int>(prod >> 8) - 1);
                const int idx = 120 + 2 * i + l2;
                tile[idx] = (p == 0) ? (t * s) : fmaf(t, s, tile[idx]);
                c = prod & 0xFFu;
            }
        }
        __syncwarp(0xFFFFFFFFu);
    }

    const int base = lane << 2;
    float v0 = tile[base + 0];
    float v1 = tile[base + 1];
    float v2 = tile[base + 2];
    float v3 = tile[base + 3];

    if (rotation != TS_ROT_NONE) {
        warp_fwht_128_unrotate(v0, v1, v2, v3, lane, rotation);
    }

    store_4_typed(out, warp_id * 128u + base, v0, v1, v2, v3, out_dtype);
}

} // namespace

extern "C" {

int ts_cuda_unpack_2bit_i8(
    const uint8_t* packed,
    int8_t* out_trits,
    size_t n_trits,
    cudaStream_t stream
) {
    if (n_trits == 0) return 0;
    if (packed == nullptr || out_trits == nullptr) return -1;
    const size_t n_vec = (n_trits >> 4) + ((n_trits & 15u) != 0 ? 1u : 0u);
    const int threads = 256;
    const int blocks = static_cast<int>((n_vec + threads - 1) / threads);
    k_unpack_2bit_u32<<<blocks, threads, 0, stream>>>(packed, out_trits, n_trits);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int ts_cuda_decode_ptq1_0_i8(
    const uint8_t* blocks,
    int8_t* out_trits,
    uint16_t* out_scales_f16,
    size_t n_blocks,
    cudaStream_t stream
) {
    if (n_blocks == 0) return 0;
    if (blocks == nullptr || out_trits == nullptr) return -1;
    constexpr int kWarps = 8;
    const int threads = kWarps * 32;
    const int grid = static_cast<int>((n_blocks + kWarps - 1) / kWarps);
    k_decode_ptq1_0_i8<<<grid, threads, 0, stream>>>(blocks, out_trits, out_scales_f16, n_blocks);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int ts_cuda_dequant_2bit_nplane(
    int n_planes,
    const uint8_t* const* packed,
    const uint16_t* const* scales_f16,
    void* out,
    int M,
    int K,
    int group_size,
    int out_dtype,
    int rotation,
    cudaStream_t stream
) {
    if (n_planes < 1 || n_planes > static_cast<int>(TS_MAX_PLANES)) return -1;
    if (packed == nullptr || scales_f16 == nullptr || out == nullptr) return -2;
    if (M <= 0 || K <= 0 || group_size <= 0) return -3;
    if ((K & 3) != 0 || (group_size & 3) != 0 || (K % group_size) != 0) return -4;
    if (out_dtype < TS_DTYPE_FP32 || out_dtype > TS_DTYPE_BF16) return -5;
    if (rotation < TS_ROT_NONE || rotation > TS_ROT_PLAIN_H128) return -6;
    if (rotation != TS_ROT_NONE && (K % 128) != 0) return -7;

    PlanePtrs2Bit ptrs{};
    for (int p = 0; p < n_planes; ++p) {
        if (packed[p] == nullptr || scales_f16[p] == nullptr) return -2;
        ptrs.packed[p] = packed[p];
        ptrs.scales[p] = scales_f16[p];
    }

    if (rotation != TS_ROT_NONE) {
        const size_t total_blocks = static_cast<size_t>(M) * static_cast<size_t>(K >> 7);
        constexpr int kWarps = 4;
        const int threads = kWarps * 32;
        const int grid = static_cast<int>((total_blocks + kWarps - 1) / kWarps);
        k_dequant_2bit_nplane_rot128<<<grid, threads, 0, stream>>>(
            n_planes, ptrs, out, M, K, group_size, out_dtype, rotation
        );
    } else if ((K & 15) == 0 && (group_size & 15) == 0) {
        const size_t total_vec = static_cast<size_t>(M) * static_cast<size_t>(K >> 4);
        const int threads = 256;
        const int grid = static_cast<int>((total_vec + threads - 1) / threads);
        k_dequant_2bit_nplane_vec4<<<grid, threads, 0, stream>>>(
            n_planes, ptrs, out, M, K, group_size, out_dtype
        );
    } else {
        const size_t total_bytes = static_cast<size_t>(M) * static_cast<size_t>(K >> 2);
        const int threads = 256;
        const int grid = static_cast<int>((total_bytes + threads - 1) / threads);
        k_dequant_2bit_nplane_byte<<<grid, threads, 0, stream>>>(
            n_planes, ptrs, out, M, K, group_size, out_dtype
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -8;
}

int ts_cuda_dequant_ptq1_0_nplane(
    int n_planes,
    const uint8_t* const* blocks,
    void* out,
    int M,
    int K,
    int out_dtype,
    int rotation,
    cudaStream_t stream
) {
    if (n_planes < 1 || n_planes > static_cast<int>(TS_MAX_PLANES)) return -1;
    if (blocks == nullptr || out == nullptr) return -2;
    if (M <= 0 || K <= 0 || (K % 128) != 0) return -3;
    if (out_dtype < TS_DTYPE_FP32 || out_dtype > TS_DTYPE_BF16) return -5;
    if (rotation < TS_ROT_NONE || rotation > TS_ROT_PLAIN_H128) return -6;

    PlanePtrsPtq ptrs{};
    for (int p = 0; p < n_planes; ++p) {
        if (blocks[p] == nullptr) return -2;
        ptrs.blocks[p] = blocks[p];
    }

    const size_t total_blocks = static_cast<size_t>(M) * static_cast<size_t>(K >> 7);
    const int threads = kPtqWarpsPerBlock * 32;
    const int grid = static_cast<int>((total_blocks + kPtqWarpsPerBlock - 1) / kPtqWarpsPerBlock);
    k_dequant_ptq1_0_nplane<<<grid, threads, 0, stream>>>(
        n_planes, ptrs, out, M, K, out_dtype, rotation
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -8;
}

} // extern "C"
