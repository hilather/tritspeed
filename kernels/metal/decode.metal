// Section A: Apple Silicon Metal Shading Language (MSL) packed-plane decode kernels.
// Target: Apple Silicon GPUs (M1..M6, Metal 2.4+ / Metal 3.x).
// Conforms to kernels/include/tritspeed_common.h constants & layouts.

#include <metal_stdlib>
using namespace metal;

constant uint TS_DTYPE_FP32 = 0u;
constant uint TS_DTYPE_FP16 = 1u;
constant uint TS_DTYPE_BF16 = 2u;

constant uint TS_ROT_NONE        = 0u;
constant uint TS_ROT_SIGNED_R128 = 1u;
constant uint TS_ROT_PLAIN_H128  = 2u;

constant uint TS_BLOCK_PTQ1_0_BYTES = 28u;
constant float TS_INV_SQRT128 = 0.08838834764831845f; // 1.0 / sqrt(128.0)

// Exact stock R128 sign vector (sha256 prefix 9131a05cc39c8ea0)
constant int8_t TS_R128_SIGNS_I8[128] = {
    -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1,  1,  1,  1,
     1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1,  1, -1,
    -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1,  1, -1,
    -1, -1, -1, -1, -1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,
    -1,  1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1,
    -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  1,
    -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1,  1, -1
};

// Bit-exact IEEE-754 fp32 -> bf16 (round-to-nearest-even) matching tritspeed_common.h
inline uint16_t ts_fp32_to_bf16(float f) {
    uint32_t x = as_type<uint32_t>(f);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u) {
        return uint16_t((x >> 16) | 0x0040u);
    }
    uint32_t lsb = (x >> 16) & 1u;
    return uint16_t((x + 0x7FFFu + lsb) >> 16);
}

inline float ts_load_f16_le(device const uint8_t* p) {
    uint16_t bits = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    return float(as_type<half>(bits));
}

struct TsDequant2BitParams {
    uint M;
    uint K;
    uint group_size;
    uint n_planes;   // 1, 2, or 3
    uint out_dtype;  // TS_DTYPE_FP32 / FP16 / BF16
};

struct TsH128Params {
    uint n_blocks;   // total number of 128-element blocks
    uint rotation;   // TS_ROT_NONE / TS_ROT_SIGNED_R128 / TS_ROT_PLAIN_H128
    uint inverse;    // 1 = unrotate (W_rot @ R^T), 0 = forward rotate (x @ R)
};

// ---------------------------------------------------------------------------
// 1. 2-bit unpack: 1 thread per packed byte -> 4 int8 trits
// ---------------------------------------------------------------------------
kernel void ts_metal_unpack_2bit_i8(
    device const uint8_t* packed     [[buffer(0)]],
    device int8_t*        out_trits  [[buffer(1)]],
    constant uint&        n_trits    [[buffer(2)]],
    uint                  tid        [[thread_position_in_grid]]
) {
    const uint base = tid << 2;
    if (base >= n_trits) return;

    const uint8_t b = packed[tid];
    const int8_t t0 = int8_t((b & 0x03u) - 1u);
    const int8_t t1 = int8_t(((b >> 2) & 0x03u) - 1u);
    const int8_t t2 = int8_t(((b >> 4) & 0x03u) - 1u);
    const int8_t t3 = int8_t(((b >> 6) & 0x03u) - 1u);

    if (base + 4u <= n_trits) {
        out_trits[base + 0u] = t0;
        out_trits[base + 1u] = t1;
        out_trits[base + 2u] = t2;
        out_trits[base + 3u] = t3;
    } else {
        if (base + 0u < n_trits) out_trits[base + 0u] = t0;
        if (base + 1u < n_trits) out_trits[base + 1u] = t1;
        if (base + 2u < n_trits) out_trits[base + 2u] = t2;
        if (base + 3u < n_trits) out_trits[base + 3u] = t3;
    }
}

// ---------------------------------------------------------------------------
// 2. 5-trit PTQ1_0 decode: 1 threadgroup (32 threads) per 128-trit block
//    Bit-exact to pack_5trit.py: digit i = (((code * 3^i) & 255) * 3) >> 8
// ---------------------------------------------------------------------------
kernel void ts_metal_decode_ptq1_0(
    device const uint8_t*  blocks         [[buffer(0)]],
    device int8_t*         out_trits      [[buffer(1)]],
    device uint16_t*       out_scales_f16 [[buffer(2)]],
    constant uint&         n_blocks       [[buffer(3)]],
    uint                   blk_id         [[threadgroup_position_in_grid]],
    uint                   lane           [[thread_position_in_threadgroup]]
) {
    if (blk_id >= n_blocks) return;

    device const uint8_t* blk = blocks + blk_id * TS_BLOCK_PTQ1_0_BYTES;
    device int8_t* dst = out_trits + blk_id * 128u;

    if (lane < 16u) {
        uint c = uint(blk[lane]);
        for (uint i = 0u; i < 5u; ++i) {
            uint p = c * 3u;
            dst[16u * i + lane] = int8_t(int(p >> 8) - 1);
            c = p & 0xFFu;
        }
    } else if (lane < 24u) {
        uint l8 = lane - 16u;
        uint c = uint(blk[lane]);
        for (uint i = 0u; i < 5u; ++i) {
            uint p = c * 3u;
            dst[80u + 8u * i + l8] = int8_t(int(p >> 8) - 1);
            c = p & 0xFFu;
        }
    } else if (lane < 26u) {
        uint l2 = lane - 24u;
        uint c = uint(blk[lane]);
        for (uint i = 0u; i < 4u; ++i) {
            uint p = c * 3u;
            dst[120u + 2u * i + l2] = int8_t(int(p >> 8) - 1);
            c = p & 0xFFu;
        }
    } else if (lane == 26u) {
        out_scales_f16[blk_id] = uint16_t(blk[26]) | (uint16_t(blk[27]) << 8);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused 2-bit multi-plane (1/2/3 planes) dequant to fp32 / fp16 / bf16
//    Parameterized group_size (any multiple of 4 dividing K).
//    1 thread per packed byte (4 consecutive output elements).
// ---------------------------------------------------------------------------
kernel void ts_metal_dequant_2bit_2plane(
    device const uint8_t*       packed1 [[buffer(0)]],
    device const half*          scales1 [[buffer(1)]],
    device const uint8_t*       packed2 [[buffer(2)]],
    device const half*          scales2 [[buffer(3)]],
    device const uint8_t*       packed3 [[buffer(4)]],
    device const half*          scales3 [[buffer(5)]],
    device void*                out_buf [[buffer(6)]],
    constant TsDequant2BitParams& p     [[buffer(7)]],
    uint                        tid     [[thread_position_in_grid]]
) {
    const uint bytes_per_row = p.K >> 2;
    const uint total_bytes = p.M * bytes_per_row;
    if (tid >= total_bytes) return;

    const uint m = tid / bytes_per_row;
    const uint bj = tid % bytes_per_row;
    const uint k_base = bj << 2;
    const uint n_groups = p.K / p.group_size;
    const uint s_idx = m * n_groups + (k_base / p.group_size);

    const uint8_t b1 = packed1[tid];
    const float s1 = float(scales1[s_idx]);
    float v0 = float(int(b1 & 0x03u) - 1) * s1;
    float v1 = float(int((b1 >> 2) & 0x03u) - 1) * s1;
    float v2 = float(int((b1 >> 4) & 0x03u) - 1) * s1;
    float v3 = float(int((b1 >> 6) & 0x03u) - 1) * s1;

    if (p.n_planes >= 2u) {
        const uint8_t b2 = packed2[tid];
        const float s2 = float(scales2[s_idx]);
        v0 = fma(float(int(b2 & 0x03u) - 1), s2, v0);
        v1 = fma(float(int((b2 >> 2) & 0x03u) - 1), s2, v1);
        v2 = fma(float(int((b2 >> 4) & 0x03u) - 1), s2, v2);
        v3 = fma(float(int((b2 >> 6) & 0x03u) - 1), s2, v3);
    }

    if (p.n_planes >= 3u) {
        const uint8_t b3 = packed3[tid];
        const float s3 = float(scales3[s_idx]);
        v0 = fma(float(int(b3 & 0x03u) - 1), s3, v0);
        v1 = fma(float(int((b3 >> 2) & 0x03u) - 1), s3, v1);
        v2 = fma(float(int((b3 >> 4) & 0x03u) - 1), s3, v2);
        v3 = fma(float(int((b3 >> 6) & 0x03u) - 1), s3, v3);
    }

    const uint out_idx = tid << 2;
    if (p.out_dtype == TS_DTYPE_FP32) {
        device float* dst = static_cast<device float*>(out_buf) + out_idx;
        dst[0] = v0;
        dst[1] = v1;
        dst[2] = v2;
        dst[3] = v3;
    } else if (p.out_dtype == TS_DTYPE_FP16) {
        device half* dst = static_cast<device half*>(out_buf) + out_idx;
        dst[0] = half(v0);
        dst[1] = half(v1);
        dst[2] = half(v2);
        dst[3] = half(v3);
    } else {
        device uint16_t* dst = static_cast<device uint16_t*>(out_buf) + out_idx;
        dst[0] = ts_fp32_to_bf16(v0);
        dst[1] = ts_fp32_to_bf16(v1);
        dst[2] = ts_fp32_to_bf16(v2);
        dst[3] = ts_fp32_to_bf16(v3);
    }
}

// ---------------------------------------------------------------------------
// 4. Threadgroup Walsh-Hadamard H128 rotate / unrotate (fp32 butterfly)
//    Launch with 128 threads per threadgroup, 1 threadgroup per 128-block.
//    Supports signed R128 and plain H128 by flag, in-place or out-of-place.
// ---------------------------------------------------------------------------
kernel void ts_metal_h128_unrotate(
    device const float*  in_data  [[buffer(0)]],
    device float*        out_data [[buffer(1)]],
    constant TsH128Params& p      [[buffer(2)]],
    uint                 blk_id   [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_position_in_threadgroup]]
) {
    if (blk_id >= p.n_blocks) return;

    threadgroup float smem[128];
    const uint idx = blk_id * 128u + tid;
    float val = in_data[idx];

    if (p.rotation == TS_ROT_NONE) {
        out_data[idx] = val;
        return;
    }

    // Forward signed R128 applies diag(signs) BEFORE H128
    if (p.rotation == TS_ROT_SIGNED_R128 && p.inverse == 0u) {
        val *= float(TS_R128_SIGNS_I8[tid]);
    }

    smem[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact 7-stage fp32 Walsh-Hadamard butterfly (h = 1, 2, 4, 8, 16, 32, 64)
    for (uint h = 1u; h < 128u; h <<= 1u) {
        const uint partner = tid ^ h;
        const float me = smem[tid];
        const float peer = smem[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = ((tid & h) == 0u) ? (me + peer) : (peer - me);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float res = smem[tid] * TS_INV_SQRT128;

    // Inverse signed R128 (unrotate: W_rot @ R^T) applies diag(signs) AFTER H128
    if (p.rotation == TS_ROT_SIGNED_R128 && p.inverse != 0u) {
        res *= float(TS_R128_SIGNS_I8[tid]);
    }

    out_data[idx] = res;
}
