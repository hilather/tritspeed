// Section A: Packed-plane CPU decode kernels for tritspeed.
// Conforms strictly to kernels/include/tritspeed_common.h ABI.
//
// Provides:
//   - ts_pack_2bit_i8 / ts_unpack_2bit_i8
//   - ts_encode_ptq1_0_i8 / ts_decode_ptq1_0_i8
//   - ts_dequant_2bit_nplane (1/2/3 planes, arbitrary group_size, fp32/fp16/bf16, optional unrotate)
//   - ts_dequant_ptq1_0_nplane (1/2/3 planes, fp32/fp16/bf16, optional unrotate)
//   - ts_decode_expert_block (parses ts_expert_block_header_t, verifies CRC32C, decodes gate/up/down)
//   - ts_pack_tp2_0_blocks / ts_unpack_tp2_0_blocks / ts_dequant_tp2_0_blocks (GGUF type 44)
//   - ts_decode_cpu_isa
//
// Optimized SIMD paths:
//   - x86-64 AVX2 (+ optional FMA / F16C)
//   - Arm NEON
//   - Arm SVE (VLA, for GB10 Cortex-X925 / A725 and other SVE/SVE2 CPUs)
//   - Portable scalar fallback (always compiled)

#include "../include/tritspeed_common.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static_assert(sizeof(ts_block_tp2_0_t) == TS_BLOCK_TP2_0_BYTES, "ts_block_tp2_0_t size mismatch");
static_assert(sizeof(ts_block_ptq1_0_t) == TS_BLOCK_PTQ1_0_BYTES, "ts_block_ptq1_0_t size mismatch");
static_assert(sizeof(ts_block_ptq2_0_t) == TS_BLOCK_PTQ2_0_BYTES, "ts_block_ptq2_0_t size mismatch");

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f; // 1.0 / sqrt(128.0)

static inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

static inline float fp16_to_fp32_fast(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return ts_fp16_to_fp32(h);
#endif
}

// ---------------------------------------------------------------------------
// Scalar reference implementations (always compiled, also used for tails)
// ---------------------------------------------------------------------------

static inline void unpack_2bit_scalar(const uint8_t* packed, int8_t* out_trits, size_t n_trits) {
    const size_t full_bytes = n_trits >> 2;
    for (size_t j = 0; j < full_bytes; ++j) {
        const uint8_t b = packed[j];
        out_trits[4 * j + 0] = static_cast<int8_t>((b & 0x03u) - 1);
        out_trits[4 * j + 1] = static_cast<int8_t>(((b >> 2) & 0x03u) - 1);
        out_trits[4 * j + 2] = static_cast<int8_t>(((b >> 4) & 0x03u) - 1);
        out_trits[4 * j + 3] = static_cast<int8_t>(((b >> 6) & 0x03u) - 1);
    }
    const size_t rem = n_trits & 3u;
    if (rem > 0) {
        const uint8_t b = packed[full_bytes];
        for (size_t r = 0; r < rem; ++r) {
            out_trits[4 * full_bytes + r] = static_cast<int8_t>(((b >> (2 * r)) & 0x03u) - 1);
        }
    }
}

[[maybe_unused]] static inline void decode_ptq1_0_block_scalar(const uint8_t* blk, int8_t* out_trits, uint16_t* out_scale) {
    // Bytes 0..15: 16 lanes x 5 digits -> trits 0..79 (interleaved: out[16*i + lane])
    for (int lane = 0; lane < 16; ++lane) {
        uint32_t c = blk[lane];
        for (int i = 0; i < 5; ++i) {
            const uint32_t p = c * 3u;
            out_trits[16 * i + lane] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    }
    // Bytes 16..23: 8 lanes x 5 digits -> trits 80..119 (out[80 + 8*i + lane])
    for (int lane = 0; lane < 8; ++lane) {
        uint32_t c = blk[16 + lane];
        for (int i = 0; i < 5; ++i) {
            const uint32_t p = c * 3u;
            out_trits[80 + 8 * i + lane] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    }
    // Bytes 24..25: 2 lanes x 4 digits -> trits 120..127 (out[120 + 2*i + lane])
    for (int lane = 0; lane < 2; ++lane) {
        uint32_t c = blk[24 + lane];
        for (int i = 0; i < 4; ++i) {
            const uint32_t p = c * 3u;
            out_trits[120 + 2 * i + lane] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    }
    if (out_scale != nullptr) {
        *out_scale = read_u16_le(blk + 26);
    }
}

[[maybe_unused]] static inline void fwht_128_unrotate_scalar(float* buf, int rotation) {
    if (rotation == TS_ROT_NONE) {
        return;
    }
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += (h << 1)) {
            for (int j = 0; j < h; ++j) {
                const float a = buf[i + j];
                const float b = buf[i + j + h];
                buf[i + j] = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
    if (rotation == TS_ROT_SIGNED_R128) {
        for (int i = 0; i < 128; ++i) {
            buf[i] = (buf[i] * kInvSqrt128) * static_cast<float>(TS_R128_SIGNS_I8[i]);
        }
    } else {
        for (int i = 0; i < 128; ++i) {
            buf[i] *= kInvSqrt128;
        }
    }
}

static inline void store_f32_to_dtype_scalar(const float* src, void* dst, size_t offset, size_t n, int out_dtype) {
    if (out_dtype == TS_DTYPE_FP32) {
        std::memcpy(static_cast<float*>(dst) + offset, src, n * sizeof(float));
    } else if (out_dtype == TS_DTYPE_FP16) {
        uint16_t* out16 = static_cast<uint16_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) {
            out16[i] = ts_fp32_to_fp16(src[i]);
        }
    } else {
        uint16_t* out16 = static_cast<uint16_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) {
            out16[i] = ts_fp32_to_bf16(src[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 SIMD implementations
// ---------------------------------------------------------------------------
#if defined(__AVX2__)

static inline void unpack_2bit_avx2(const uint8_t* packed, int8_t* out_trits, size_t n_trits) {
    const __m256i mask3 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi8(1);

    size_t j = 0;
    const size_t full_bytes = n_trits >> 2;
    // Process 32 packed bytes -> 128 int8 trits per iteration
    for (; j + 32 <= full_bytes; j += 32) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + j));
        const __m256i t0 = _mm256_sub_epi8(_mm256_and_si256(x, mask3), ones);
        const __m256i t1 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(x, 2), mask3), ones);
        const __m256i t2 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(x, 4), mask3), ones);
        const __m256i t3 = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(x, 6), mask3), ones);

        const __m256i lo01 = _mm256_unpacklo_epi8(t0, t1);
        const __m256i hi01 = _mm256_unpackhi_epi8(t0, t1);
        const __m256i lo23 = _mm256_unpacklo_epi8(t2, t3);
        const __m256i hi23 = _mm256_unpackhi_epi8(t2, t3);

        const __m256i o0 = _mm256_unpacklo_epi16(lo01, lo23); // lane0: b0..3,   lane1: b16..19
        const __m256i o1 = _mm256_unpackhi_epi16(lo01, lo23); // lane0: b4..7,   lane1: b20..23
        const __m256i o2 = _mm256_unpacklo_epi16(hi01, hi23); // lane0: b8..11,  lane1: b24..27
        const __m256i o3 = _mm256_unpackhi_epi16(hi01, hi23); // lane0: b12..15, lane1: b28..31

        const __m256i r0 = _mm256_permute2x128_si256(o0, o1, 0x20); // b0..7   (32 trits)
        const __m256i r1 = _mm256_permute2x128_si256(o2, o3, 0x20); // b8..15  (32 trits)
        const __m256i r2 = _mm256_permute2x128_si256(o0, o1, 0x31); // b16..23 (32 trits)
        const __m256i r3 = _mm256_permute2x128_si256(o2, o3, 0x31); // b24..31 (32 trits)

        int8_t* dst = out_trits + (j << 2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), r1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 64), r2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 96), r3);
    }
    if (j * 4 < n_trits) {
        unpack_2bit_scalar(packed + j, out_trits + (j << 2), n_trits - (j << 2));
    }
}

static inline void decode_ptq1_0_block_avx2(const uint8_t* blk, int8_t* out_trits, uint16_t* out_scale) {
    const __m256i one16 = _mm256_set1_epi16(1);
    const __m256i mask_ff = _mm256_set1_epi16(0x00FF);

    // Bytes 0..15 -> 16 lanes x 5 digits (trits 0..79)
    __m256i c16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk)));
    for (int i = 0; i < 5; ++i) {
        const __m256i p = _mm256_add_epi16(_mm256_add_epi16(c16, c16), c16);
        const __m256i d = _mm256_sub_epi16(_mm256_srli_epi16(p, 8), one16);
        const __m128i lo = _mm256_castsi256_si128(d);
        const __m128i hi = _mm256_extracti128_si256(d, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_trits + 16 * i), _mm_packs_epi16(lo, hi));
        c16 = _mm256_and_si256(p, mask_ff);
    }

    // Bytes 16..23 -> 8 lanes x 5 digits (trits 80..119)
    const __m128i one16_128 = _mm_set1_epi16(1);
    const __m128i mask_ff_128 = _mm_set1_epi16(0x00FF);
    __m128i c8 = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 16)));
    for (int i = 0; i < 5; ++i) {
        const __m128i p = _mm_add_epi16(_mm_add_epi16(c8, c8), c8);
        const __m128i d = _mm_sub_epi16(_mm_srli_epi16(p, 8), one16_128);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out_trits + 80 + 8 * i), _mm_packs_epi16(d, d));
        c8 = _mm_and_si128(p, mask_ff_128);
    }

    // Bytes 24..25 -> 2 lanes x 4 digits (trits 120..127)
    for (int lane = 0; lane < 2; ++lane) {
        uint32_t c = blk[24 + lane];
        for (int i = 0; i < 4; ++i) {
            const uint32_t p = c * 3u;
            out_trits[120 + 2 * i + lane] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    }
    if (out_scale != nullptr) {
        *out_scale = read_u16_le(blk + 26);
    }
}

static inline void fwht_128_unrotate_avx2(float* buf, int rotation) {
    if (rotation == TS_ROT_NONE) {
        return;
    }
    const __m256 sign_h1 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u),
        0, static_cast<int>(0x80000000u), 0, static_cast<int>(0x80000000u)));
    const __m256 sign_h2 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, 0, static_cast<int>(0x80000000u), static_cast<int>(0x80000000u),
        0, 0, static_cast<int>(0x80000000u), static_cast<int>(0x80000000u)));
    const __m256 sign_h4 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, 0, 0, 0,
        static_cast<int>(0x80000000u), static_cast<int>(0x80000000u),
        static_cast<int>(0x80000000u), static_cast<int>(0x80000000u)));

    __m256 v[16];
    for (int i = 0; i < 16; ++i) {
        __m256 x = _mm256_loadu_ps(buf + 8 * i);
        // h = 1
        __m256 a = _mm256_moveldup_ps(x);
        __m256 b = _mm256_movehdup_ps(x);
        x = _mm256_add_ps(a, _mm256_xor_ps(b, sign_h1));
        // h = 2
        a = _mm256_permute_ps(x, 0x44);
        b = _mm256_permute_ps(x, 0xEE);
        x = _mm256_add_ps(a, _mm256_xor_ps(b, sign_h2));
        // h = 4
        a = _mm256_permute2f128_ps(x, x, 0x00);
        b = _mm256_permute2f128_ps(x, x, 0x11);
        v[i] = _mm256_add_ps(a, _mm256_xor_ps(b, sign_h4));
    }

    // h = 8, 16, 32, 64 across the 16 registers
    for (int s = 1; s < 16; s <<= 1) {
        for (int i = 0; i < 16; i += (s << 1)) {
            for (int j = 0; j < s; ++j) {
                const __m256 a = v[i + j];
                const __m256 b = v[i + j + s];
                v[i + j] = _mm256_add_ps(a, b);
                v[i + j + s] = _mm256_sub_ps(a, b);
            }
        }
    }

    const __m256 inv_s = _mm256_set1_ps(kInvSqrt128);
    if (rotation == TS_ROT_SIGNED_R128) {
        for (int i = 0; i < 16; ++i) {
            const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(TS_R128_SIGNS_I8 + 8 * i));
            const __m256 sf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8));
            const __m256 out_v = _mm256_mul_ps(_mm256_mul_ps(v[i], inv_s), sf);
            _mm256_storeu_ps(buf + 8 * i, out_v);
        }
    } else {
        for (int i = 0; i < 16; ++i) {
            _mm256_storeu_ps(buf + 8 * i, _mm256_mul_ps(v[i], inv_s));
        }
    }
}

static inline void accum_trits_f32_avx2(const int8_t* trits, float scale, float* acc, int count, bool first_plane) {
    const __m256 sv = _mm256_set1_ps(scale);
    int i = 0;
    if (first_plane) {
        for (; i + 8 <= count; i += 8) {
            const __m128i t8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(trits + i));
            const __m256 tf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(t8));
            _mm256_storeu_ps(acc + i, _mm256_mul_ps(tf, sv));
        }
        for (; i < count; ++i) {
            acc[i] = static_cast<float>(trits[i]) * scale;
        }
    } else {
        for (; i + 8 <= count; i += 8) {
            const __m128i t8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(trits + i));
            const __m256 tf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(t8));
            const __m256 prev = _mm256_loadu_ps(acc + i);
#if defined(__FMA__)
            _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(tf, sv, prev));
#else
            _mm256_storeu_ps(acc + i, _mm256_add_ps(prev, _mm256_mul_ps(tf, sv)));
#endif
        }
        for (; i < count; ++i) {
            acc[i] += static_cast<float>(trits[i]) * scale;
        }
    }
}

static inline void store_f32_to_dtype_avx2(const float* src, void* dst, size_t offset, size_t n, int out_dtype) {
    if (out_dtype == TS_DTYPE_FP32) {
        std::memcpy(static_cast<float*>(dst) + offset, src, n * sizeof(float));
        return;
    }
#if defined(__F16C__)
    if (out_dtype == TS_DTYPE_FP16) {
        uint16_t* out16 = static_cast<uint16_t*>(dst) + offset;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 v = _mm256_loadu_ps(src + i);
            const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out16 + i), h);
        }
        for (; i < n; ++i) {
            out16[i] = ts_fp32_to_fp16(src[i]);
        }
        return;
    }
#endif
    store_f32_to_dtype_scalar(src, dst, offset, n, out_dtype);
}

#endif // __AVX2__

// ---------------------------------------------------------------------------
// Arm NEON SIMD implementations
// ---------------------------------------------------------------------------
#if defined(__ARM_NEON)

static inline void unpack_2bit_neon(const uint8_t* packed, int8_t* out_trits, size_t n_trits) {
    const uint8x16_t mask3 = vdupq_n_u8(0x03);
    const int8x16_t ones = vdupq_n_s8(1);

    size_t j = 0;
    const size_t full_bytes = n_trits >> 2;
    for (; j + 16 <= full_bytes; j += 16) {
        const uint8x16_t x = vld1q_u8(packed + j);
        int8x16x4_t res;
        res.val[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(x, mask3)), ones);
        res.val[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(x, 2), mask3)), ones);
        res.val[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(x, 4), mask3)), ones);
        res.val[3] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(x, 6)), ones);
        vst4q_s8(out_trits + (j << 2), res);
    }
    if (j * 4 < n_trits) {
        unpack_2bit_scalar(packed + j, out_trits + (j << 2), n_trits - (j << 2));
    }
}

static inline void decode_ptq1_0_block_neon(const uint8_t* blk, int8_t* out_trits, uint16_t* out_scale) {
    const int16x8_t one16 = vdupq_n_s16(1);
    const uint16x8_t mask_ff = vdupq_n_u16(0x00FF);

    const uint8x16_t raw16 = vld1q_u8(blk);
    uint16x8_t c_lo = vmovl_u8(vget_low_u8(raw16));
    uint16x8_t c_hi = vmovl_u8(vget_high_u8(raw16));
    for (int i = 0; i < 5; ++i) {
        const uint16x8_t p_lo = vaddq_u16(vaddq_u16(c_lo, c_lo), c_lo);
        const uint16x8_t p_hi = vaddq_u16(vaddq_u16(c_hi, c_hi), c_hi);
        const int16x8_t d_lo = vsubq_s16(vreinterpretq_s16_u16(vshrq_n_u16(p_lo, 8)), one16);
        const int16x8_t d_hi = vsubq_s16(vreinterpretq_s16_u16(vshrq_n_u16(p_hi, 8)), one16);
        vst1q_s8(out_trits + 16 * i, vcombine_s8(vmovn_s16(d_lo), vmovn_s16(d_hi)));
        c_lo = vandq_u16(p_lo, mask_ff);
        c_hi = vandq_u16(p_hi, mask_ff);
    }

    uint16x8_t c8 = vmovl_u8(vld1_u8(blk + 16));
    for (int i = 0; i < 5; ++i) {
        const uint16x8_t p = vaddq_u16(vaddq_u16(c8, c8), c8);
        const int16x8_t d = vsubq_s16(vreinterpretq_s16_u16(vshrq_n_u16(p, 8)), one16);
        vst1_s8(out_trits + 80 + 8 * i, vmovn_s16(d));
        c8 = vandq_u16(p, mask_ff);
    }

    for (int lane = 0; lane < 2; ++lane) {
        uint32_t c = blk[24 + lane];
        for (int i = 0; i < 4; ++i) {
            const uint32_t p = c * 3u;
            out_trits[120 + 2 * i + lane] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    }
    if (out_scale != nullptr) {
        *out_scale = read_u16_le(blk + 26);
    }
}

static inline void accum_trits_f32_neon(const int8_t* trits, float scale, float* acc, int count, bool first_plane) {
    const float32x4_t sv = vdupq_n_f32(scale);
    int i = 0;
    if (first_plane) {
        for (; i + 8 <= count; i += 8) {
            const int16x8_t t16 = vmovl_s8(vld1_s8(trits + i));
            const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(t16)));
            const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(t16)));
            vst1q_f32(acc + i + 0, vmulq_f32(f0, sv));
            vst1q_f32(acc + i + 4, vmulq_f32(f1, sv));
        }
        for (; i < count; ++i) {
            acc[i] = static_cast<float>(trits[i]) * scale;
        }
    } else {
        for (; i + 8 <= count; i += 8) {
            const int16x8_t t16 = vmovl_s8(vld1_s8(trits + i));
            const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(t16)));
            const float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(t16)));
            const float32x4_t a0 = vld1q_f32(acc + i + 0);
            const float32x4_t a1 = vld1q_f32(acc + i + 4);
            vst1q_f32(acc + i + 0, vfmaq_f32(a0, f0, sv));
            vst1q_f32(acc + i + 4, vfmaq_f32(a1, f1, sv));
        }
        for (; i < count; ++i) {
            acc[i] += static_cast<float>(trits[i]) * scale;
        }
    }
}

static inline void fwht_128_unrotate_neon(float* buf, int rotation) {
    if (rotation == TS_ROT_NONE) {
        return;
    }
    // h = 1, 2 scalar on contiguous groups of 4
    for (int i = 0; i < 128; i += 4) {
        const float a0 = buf[i + 0] + buf[i + 1];
        const float a1 = buf[i + 0] - buf[i + 1];
        const float a2 = buf[i + 2] + buf[i + 3];
        const float a3 = buf[i + 2] - buf[i + 3];
        buf[i + 0] = a0 + a2;
        buf[i + 1] = a1 + a3;
        buf[i + 2] = a0 - a2;
        buf[i + 3] = a1 - a3;
    }
    // h = 4, 8, 16, 32, 64 in NEON float32x4_t
    float32x4_t v[32];
    for (int i = 0; i < 32; ++i) {
        v[i] = vld1q_f32(buf + 4 * i);
    }
    for (int s = 1; s < 32; s <<= 1) {
        for (int i = 0; i < 32; i += (s << 1)) {
            for (int j = 0; j < s; ++j) {
                const float32x4_t a = v[i + j];
                const float32x4_t b = v[i + j + s];
                v[i + j] = vaddq_f32(a, b);
                v[i + j + s] = vsubq_f32(a, b);
            }
        }
    }
    const float32x4_t inv_s = vdupq_n_f32(kInvSqrt128);
    if (rotation == TS_ROT_SIGNED_R128) {
        for (int i = 0; i < 32; ++i) {
            alignas(16) const float sf_arr[4] = {
                static_cast<float>(TS_R128_SIGNS_I8[4 * i + 0]),
                static_cast<float>(TS_R128_SIGNS_I8[4 * i + 1]),
                static_cast<float>(TS_R128_SIGNS_I8[4 * i + 2]),
                static_cast<float>(TS_R128_SIGNS_I8[4 * i + 3]),
            };
            const float32x4_t sf = vld1q_f32(sf_arr);
            vst1q_f32(buf + 4 * i, vmulq_f32(vmulq_f32(v[i], inv_s), sf));
        }
    } else {
        for (int i = 0; i < 32; ++i) {
            vst1q_f32(buf + 4 * i, vmulq_f32(v[i], inv_s));
        }
    }
}

#endif // __ARM_NEON

// ---------------------------------------------------------------------------
// Arm SVE SIMD implementations (VLA — GB10 Cortex-X925 / A725 and SVE2 CPUs)
// ---------------------------------------------------------------------------
#if defined(__ARM_FEATURE_SVE)

static inline void unpack_2bit_sve(const uint8_t* packed, int8_t* out_trits, size_t n_trits) {
    const size_t full_bytes = n_trits >> 2;
    const size_t vl = svcntb();
    size_t j = 0;
    for (; j + vl <= full_bytes; j += vl) {
        const svbool_t pg = svptrue_b8();
        const svuint8_t x = svld1_u8(pg, packed + j);
        const svint8_t t0 = svsub_n_s8_x(pg, svreinterpret_s8_u8(svand_n_u8_x(pg, x, 0x03u)), 1);
        const svint8_t t1 = svsub_n_s8_x(pg, svreinterpret_s8_u8(svand_n_u8_x(pg, svlsr_n_u8_x(pg, x, 2), 0x03u)), 1);
        const svint8_t t2 = svsub_n_s8_x(pg, svreinterpret_s8_u8(svand_n_u8_x(pg, svlsr_n_u8_x(pg, x, 4), 0x03u)), 1);
        const svint8_t t3 = svsub_n_s8_x(pg, svreinterpret_s8_u8(svlsr_n_u8_x(pg, x, 6)), 1);
        svst4_s8(pg, out_trits + (j << 2), svcreate4_s8(t0, t1, t2, t3));
    }
    if (j * 4 < n_trits) {
        unpack_2bit_scalar(packed + j, out_trits + (j << 2), n_trits - (j << 2));
    }
}

static inline void decode_ptq1_0_block_sve(const uint8_t* blk, int8_t* out_trits, uint16_t* out_scale) {
    // Bytes 0..15: 16 lanes x 5 digits (works for any SVE vector length >= 128b)
    for (int base = 0; base < 16; base += static_cast<int>(svcnth())) {
        const svbool_t pg = svwhilelt_b16(base, 16);
        svuint16_t c = svld1ub_u16(pg, blk + base);
        for (int i = 0; i < 5; ++i) {
            const svuint16_t p = svadd_u16_x(pg, svadd_u16_x(pg, c, c), c);
            const svint16_t d = svsub_n_s16_x(pg, svreinterpret_s16_u16(svlsr_n_u16_x(pg, p, 8)), 1);
            svst1b_s16(pg, out_trits + 16 * i + base, d);
            c = svand_n_u16_x(pg, p, 0x00FFu);
        }
    }
    // Bytes 16..23: 8 lanes x 5 digits
    {
        const svbool_t pg = svwhilelt_b16(0, 8);
        svuint16_t c = svld1ub_u16(pg, blk + 16);
        for (int i = 0; i < 5; ++i) {
            const svuint16_t p = svadd_u16_x(pg, svadd_u16_x(pg, c, c), c);
            const svint16_t d = svsub_n_s16_x(pg, svreinterpret_s16_u16(svlsr_n_u16_x(pg, p, 8)), 1);
            svst1b_s16(pg, out_trits + 80 + 8 * i, d);
            c = svand_n_u16_x(pg, p, 0x00FFu);
        }
    }
    // Bytes 24..25: 2 lanes x 4 digits
    for (int lane = 0; lane < 2; ++lane) {
        uint32_t c = blk[24 + lane];
        for (int i = 0; i < 4; ++i) {
            const uint32_t p = c * 3u;
            out_trits[120 + 2 * i + lane] = static_cast<int8_t>((p >> 8) - 1);
            c = p & 0xFFu;
        }
    }
    if (out_scale != nullptr) {
        *out_scale = read_u16_le(blk + 26);
    }
}

static inline void accum_trits_f32_sve(const int8_t* trits, float scale, float* acc, int count, bool first_plane) {
    const svfloat32_t sv = svdup_n_f32(scale);
    const int vl = static_cast<int>(svcntw());
    if (first_plane) {
        for (int i = 0; i < count; i += vl) {
            const svbool_t pg = svwhilelt_b32(i, count);
            const svfloat32_t tf = svcvt_f32_s32_x(pg, svld1sb_s32(pg, trits + i));
            svst1_f32(pg, acc + i, svmul_f32_x(pg, tf, sv));
        }
    } else {
        for (int i = 0; i < count; i += vl) {
            const svbool_t pg = svwhilelt_b32(i, count);
            const svfloat32_t tf = svcvt_f32_s32_x(pg, svld1sb_s32(pg, trits + i));
            const svfloat32_t prev = svld1_f32(pg, acc + i);
            svst1_f32(pg, acc + i, svmla_f32_x(pg, prev, tf, sv));
        }
    }
}

#endif // __ARM_FEATURE_SVE

// ---------------------------------------------------------------------------
// Dispatch helpers selecting the best compiled ISA
// ---------------------------------------------------------------------------

static inline void dispatch_unpack_2bit(const uint8_t* packed, int8_t* out_trits, size_t n_trits) {
#if defined(__AVX2__)
    unpack_2bit_avx2(packed, out_trits, n_trits);
#elif defined(__ARM_FEATURE_SVE)
    unpack_2bit_sve(packed, out_trits, n_trits);
#elif defined(__ARM_NEON)
    unpack_2bit_neon(packed, out_trits, n_trits);
#else
    unpack_2bit_scalar(packed, out_trits, n_trits);
#endif
}

static inline void dispatch_decode_ptq1_0_block(const uint8_t* blk, int8_t* out_trits, uint16_t* out_scale) {
#if defined(__AVX2__)
    decode_ptq1_0_block_avx2(blk, out_trits, out_scale);
#elif defined(__ARM_FEATURE_SVE)
    decode_ptq1_0_block_sve(blk, out_trits, out_scale);
#elif defined(__ARM_NEON)
    decode_ptq1_0_block_neon(blk, out_trits, out_scale);
#else
    decode_ptq1_0_block_scalar(blk, out_trits, out_scale);
#endif
}

static inline void dispatch_accum_trits_f32(const int8_t* trits, float scale, float* acc, int count, bool first_plane) {
#if defined(__AVX2__)
    accum_trits_f32_avx2(trits, scale, acc, count, first_plane);
#elif defined(__ARM_FEATURE_SVE)
    accum_trits_f32_sve(trits, scale, acc, count, first_plane);
#elif defined(__ARM_NEON)
    accum_trits_f32_neon(trits, scale, acc, count, first_plane);
#else
    if (first_plane) {
        for (int i = 0; i < count; ++i) {
            acc[i] = static_cast<float>(trits[i]) * scale;
        }
    } else {
        for (int i = 0; i < count; ++i) {
            acc[i] += static_cast<float>(trits[i]) * scale;
        }
    }
#endif
}

static inline void dispatch_fwht_128_unrotate(float* buf, int rotation) {
#if defined(__AVX2__)
    fwht_128_unrotate_avx2(buf, rotation);
#elif defined(__ARM_NEON)
    fwht_128_unrotate_neon(buf, rotation);
#else
    fwht_128_unrotate_scalar(buf, rotation);
#endif
}

#if defined(__ARM_NEON)
static inline void store_f32_to_dtype_neon(const float* src, void* dst, size_t offset, size_t n, int out_dtype) {
    if (out_dtype == TS_DTYPE_FP32) {
        std::memcpy(static_cast<float*>(dst) + offset, src, n * sizeof(float));
        return;
    }
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (out_dtype == TS_DTYPE_FP16) {
        __fp16* out16 = reinterpret_cast<__fp16*>(static_cast<uint16_t*>(dst) + offset);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
            const float16x8_t full = vcvt_high_f16_f32(lo, vld1q_f32(src + i + 4));
            vst1q_f16(out16 + i, full);
        }
        for (; i < n; ++i) {
            out16[i] = static_cast<__fp16>(src[i]);
        }
        return;
    }
#endif
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    if (out_dtype == TS_DTYPE_BF16) {
        bfloat16_t* out16 = reinterpret_cast<bfloat16_t*>(static_cast<uint16_t*>(dst) + offset);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const bfloat16x4_t lo = vcvt_bf16_f32(vld1q_f32(src + i));
            const bfloat16x4_t hi = vcvt_bf16_f32(vld1q_f32(src + i + 4));
            vst1q_bf16(out16 + i, vcombine_bf16(lo, hi));
        }
        for (; i < n; ++i) {
            static_cast<uint16_t*>(dst)[offset + i] = ts_fp32_to_bf16(src[i]);
        }
        return;
    }
#endif
    store_f32_to_dtype_scalar(src, dst, offset, n, out_dtype);
}
#endif

static inline void dispatch_store_f32(const float* src, void* dst, size_t offset, size_t n, int out_dtype) {
#if defined(__AVX2__)
    store_f32_to_dtype_avx2(src, dst, offset, n, out_dtype);
#elif defined(__ARM_NEON)
    store_f32_to_dtype_neon(src, dst, offset, n, out_dtype);
#else
    store_f32_to_dtype_scalar(src, dst, offset, n, out_dtype);
#endif
}

static inline void scale_f32_inplace(float* buf, int n, float gain) {
    if (gain == 1.0f) {
        return;
    }
    for (int i = 0; i < n; ++i) {
        buf[i] *= gain;
    }
}

static int dequant_2bit_nplane_impl(
    int n_planes,
    const uint8_t* const* packed,
    const uint16_t* const* scales_f16,
    void* out,
    int M,
    int K,
    int group_size,
    int out_dtype,
    int rotation,
    float gain
) {
    if (n_planes < 1 || n_planes > static_cast<int>(TS_MAX_PLANES)) return -1;
    if (packed == nullptr || scales_f16 == nullptr || out == nullptr) return -2;
    if (M <= 0 || K <= 0 || group_size <= 0) return -3;
    if ((K & 3) != 0 || (group_size & 3) != 0 || (K % group_size) != 0) return -4;
    if (out_dtype < TS_DTYPE_FP32 || out_dtype > TS_DTYPE_BF16) return -5;
    if (rotation < TS_ROT_NONE || rotation > TS_ROT_PLAIN_H128) return -6;
    if (rotation != TS_ROT_NONE && (K % 128) != 0) return -7;
    for (int p = 0; p < n_planes; ++p) {
        if (packed[p] == nullptr || scales_f16[p] == nullptr) return -2;
    }

    const size_t k_packed = static_cast<size_t>(K >> 2);
    const size_t n_groups = static_cast<size_t>(K / group_size);
    const bool direct_f32 = (out_dtype == TS_DTYPE_FP32 && rotation == TS_ROT_NONE && gain == 1.0f);

    alignas(32) int8_t trits_buf[128];
    alignas(32) float acc_buf[128];

    for (int m = 0; m < M; ++m) {
        const size_t row_out_off = static_cast<size_t>(m) * static_cast<size_t>(K);
        const size_t row_pack_off = static_cast<size_t>(m) * k_packed;
        const size_t row_scale_off = static_cast<size_t>(m) * n_groups;

        int k = 0;
        while (k < K) {
            const int chunk = (K - k >= 128) ? 128 : (K - k);
            float* dst_acc = direct_f32
                ? (static_cast<float*>(out) + row_out_off + static_cast<size_t>(k))
                : acc_buf;

            for (int p = 0; p < n_planes; ++p) {
                const uint8_t* p_row = packed[p] + row_pack_off + (static_cast<size_t>(k) >> 2);
                const uint16_t* s_row = scales_f16[p] + row_scale_off;
                dispatch_unpack_2bit(p_row, trits_buf, static_cast<size_t>(chunk));

                int c = 0;
                while (c < chunk) {
                    const int g = (k + c) / group_size;
                    const int g_end = (g + 1) * group_size - k;
                    const int seg = (g_end < chunk ? g_end : chunk) - c;
                    const float s = fp16_to_fp32_fast(s_row[g]);
                    dispatch_accum_trits_f32(trits_buf + c, s, dst_acc + c, seg, p == 0);
                    c += seg;
                }
            }

            if (!direct_f32) {
                if (rotation != TS_ROT_NONE) {
                    dispatch_fwht_128_unrotate(acc_buf, rotation);
                }
                if (gain != 1.0f) {
                    scale_f32_inplace(acc_buf, chunk, gain);
                }
                dispatch_store_f32(acc_buf, out, row_out_off + static_cast<size_t>(k), static_cast<size_t>(chunk), out_dtype);
            }
            k += chunk;
        }
    }
    return 0;
}

static int dequant_ptq1_0_nplane_impl(
    int n_planes,
    const uint8_t* const* blocks,
    void* out,
    int M,
    int K,
    int out_dtype,
    int rotation,
    float gain
) {
    if (n_planes < 1 || n_planes > static_cast<int>(TS_MAX_PLANES)) return -1;
    if (blocks == nullptr || out == nullptr) return -2;
    if (M <= 0 || K <= 0 || (K % 128) != 0) return -3;
    if (out_dtype < TS_DTYPE_FP32 || out_dtype > TS_DTYPE_BF16) return -5;
    if (rotation < TS_ROT_NONE || rotation > TS_ROT_PLAIN_H128) return -6;
    for (int p = 0; p < n_planes; ++p) {
        if (blocks[p] == nullptr) return -2;
    }

    const size_t n_blocks = static_cast<size_t>(M) * static_cast<size_t>(K / 128);
    const bool direct_f32 = (out_dtype == TS_DTYPE_FP32 && rotation == TS_ROT_NONE && gain == 1.0f);
    alignas(32) int8_t trits_buf[128];
    alignas(32) float acc_buf[128];

    for (size_t b = 0; b < n_blocks; ++b) {
        float* dst_acc = direct_f32 ? (static_cast<float*>(out) + b * 128u) : acc_buf;
        for (int p = 0; p < n_planes; ++p) {
            uint16_t s16 = 0;
            dispatch_decode_ptq1_0_block(blocks[p] + b * TS_BLOCK_PTQ1_0_BYTES, trits_buf, &s16);
            const float s = fp16_to_fp32_fast(s16);
            dispatch_accum_trits_f32(trits_buf, s, dst_acc, 128, p == 0);
        }
        if (!direct_f32) {
            if (rotation != TS_ROT_NONE) {
                dispatch_fwht_128_unrotate(acc_buf, rotation);
            }
            if (gain != 1.0f) {
                scale_f32_inplace(acc_buf, 128, gain);
            }
            dispatch_store_f32(acc_buf, out, b * 128u, 128u, out_dtype);
        }
    }
    return 0;
}

} // namespace

extern "C" {

const char* ts_decode_cpu_isa(void) {
#if defined(__AVX2__)
    return "avx2";
#elif defined(__ARM_FEATURE_SVE)
    return "sve";
#elif defined(__ARM_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

void ts_pack_2bit_i8(const int8_t* trits, uint8_t* packed, size_t n_trits) {
    const size_t full_bytes = n_trits >> 2;
    for (size_t j = 0; j < full_bytes; ++j) {
        const uint8_t c0 = static_cast<uint8_t>(trits[4 * j + 0] + 1) & 0x03u;
        const uint8_t c1 = static_cast<uint8_t>(trits[4 * j + 1] + 1) & 0x03u;
        const uint8_t c2 = static_cast<uint8_t>(trits[4 * j + 2] + 1) & 0x03u;
        const uint8_t c3 = static_cast<uint8_t>(trits[4 * j + 3] + 1) & 0x03u;
        packed[j] = static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
    const size_t rem = n_trits & 3u;
    if (rem > 0) {
        uint8_t b = 0;
        for (size_t r = 0; r < rem; ++r) {
            const uint8_t c = static_cast<uint8_t>(trits[4 * full_bytes + r] + 1) & 0x03u;
            b |= static_cast<uint8_t>(c << (2 * r));
        }
        packed[full_bytes] = b;
    }
}

void ts_unpack_2bit_i8(const uint8_t* packed, int8_t* out_trits, size_t n_trits) {
    if (n_trits == 0) return;
    dispatch_unpack_2bit(packed, out_trits, n_trits);
}

void ts_encode_ptq1_0_i8(const int8_t* trits, const uint16_t* scales_f16, uint8_t* out_blocks, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const int8_t* t = trits + b * 128u;
        uint8_t* blk = out_blocks + b * TS_BLOCK_PTQ1_0_BYTES;

        // Bytes 0..15: 16 lanes x 5 digits (d = 5 -> mul = 256 * 3^0 = 256)
        for (int lane = 0; lane < 16; ++lane) {
            uint32_t v = 0;
            for (int i = 0; i < 5; ++i) {
                v = v * 3u + static_cast<uint32_t>(t[16 * i + lane] + 1);
            }
            blk[lane] = static_cast<uint8_t>((v * 256u + 242u) / 243u);
        }
        // Bytes 16..23: 8 lanes x 5 digits (d = 5 -> mul = 256)
        for (int lane = 0; lane < 8; ++lane) {
            uint32_t v = 0;
            for (int i = 0; i < 5; ++i) {
                v = v * 3u + static_cast<uint32_t>(t[80 + 8 * i + lane] + 1);
            }
            blk[16 + lane] = static_cast<uint8_t>((v * 256u + 242u) / 243u);
        }
        // Bytes 24..25: 2 lanes x 4 digits (d = 4 -> mul = 256 * 3^1 = 768)
        for (int lane = 0; lane < 2; ++lane) {
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                v = v * 3u + static_cast<uint32_t>(t[120 + 2 * i + lane] + 1);
            }
            blk[24 + lane] = static_cast<uint8_t>((v * 768u + 242u) / 243u);
        }
        write_u16_le(blk + 26, scales_f16[b]);
    }
}

void ts_decode_ptq1_0_i8(const uint8_t* blocks, int8_t* out_trits, uint16_t* out_scales_f16, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        dispatch_decode_ptq1_0_block(
            blocks + b * TS_BLOCK_PTQ1_0_BYTES,
            out_trits + b * 128u,
            out_scales_f16 != nullptr ? (out_scales_f16 + b) : nullptr
        );
    }
}

int ts_dequant_2bit_nplane(
    int n_planes,
    const uint8_t* const* packed,
    const uint16_t* const* scales_f16,
    void* out,
    int M,
    int K,
    int group_size,
    int out_dtype,
    int rotation
) {
    return dequant_2bit_nplane_impl(
        n_planes, packed, scales_f16, out, M, K, group_size, out_dtype, rotation, 1.0f
    );
}

int ts_dequant_ptq1_0_nplane(
    int n_planes,
    const uint8_t* const* blocks,
    void* out,
    int M,
    int K,
    int out_dtype,
    int rotation
) {
    return dequant_ptq1_0_nplane_impl(
        n_planes, blocks, out, M, K, out_dtype, rotation, 1.0f
    );
}

int ts_decode_expert_block(
    const void* block_buf,
    size_t block_len,
    void* out_gate,
    void* out_up,
    void* out_down,
    int out_dtype,
    int unrotate
) {
    if (block_buf == nullptr || block_len < sizeof(ts_expert_block_header_t)) {
        return -1;
    }
    ts_expert_block_header_t hdr;
    std::memcpy(&hdr, block_buf, sizeof(hdr));

    if (hdr.magic != TS_SSD_BLOCK_MAGIC) return -2;
    if (hdr.version != TS_SSD_FORMAT_VER) return -3;
    if (hdr.payload_bytes < sizeof(ts_expert_block_header_t) || hdr.payload_bytes > block_len) return -4;
    if (hdr.block_bytes < hdr.payload_bytes || hdr.block_bytes > block_len) return -5;
    if (hdr.hidden_dim == 0 || hdr.expert_width == 0 || hdr.group_size == 0) return -6;
    if (hdr.packing > TS_PACK_PTQ1_0 || hdr.rotation > TS_ROT_PLAIN_H128) return -7;
    if (out_dtype < TS_DTYPE_FP32 || out_dtype > TS_DTYPE_BF16) return -8;

    // Verify CRC32C of [0 .. payload_bytes) with checksum_crc32c field zeroed (zero-copy)
    const uint8_t* raw = static_cast<const uint8_t*>(block_buf);
    const size_t crc_off = offsetof(ts_expert_block_header_t, checksum_crc32c);
    const uint32_t zero_word = 0u;
    uint32_t crc = ts_crc32c_sw(0u, raw, crc_off);
    crc = ts_crc32c_sw(crc, &zero_word, sizeof(zero_word));
    crc = ts_crc32c_sw(crc, raw + crc_off + sizeof(zero_word), hdr.payload_bytes - (crc_off + sizeof(zero_word)));
    if (crc != hdr.checksum_crc32c) {
        return -9;
    }

    const int D = static_cast<int>(hdr.hidden_dim);
    const int I = static_cast<int>(hdr.expert_width);
    const int G = static_cast<int>(hdr.group_size);
    const int rot = (unrotate != 0) ? static_cast<int>(hdr.rotation) : TS_ROT_NONE;
    const bool gain_already_folded = (hdr.flags & 1u) != 0;

    void* outs[3] = { out_gate, out_up, out_down };
    const int rows[3] = { I, I, D };
    const int cols[3] = { D, D, I };

    for (int proj = 0; proj < 3; ++proj) {
        if (outs[proj] == nullptr) continue;

        const int n_planes = static_cast<int>(hdr.proj_planes[proj]);
        if (n_planes < 1 || n_planes > static_cast<int>(TS_MAX_PLANES)) return -10;

        const float gain = gain_already_folded ? 1.0f : hdr.folded_gain[proj];
        const int M = rows[proj];
        const int K = cols[proj];

        if (hdr.packing == TS_PACK_2BIT) {
            const size_t expected_packed = static_cast<size_t>(M) * static_cast<size_t>(K / 4);
            const size_t expected_scales = static_cast<size_t>(M) * static_cast<size_t>(K / G) * sizeof(uint16_t);
            const uint8_t* p_ptrs[TS_MAX_PLANES] = { nullptr, nullptr, nullptr };
            const uint16_t* s_ptrs[TS_MAX_PLANES] = { nullptr, nullptr, nullptr };
            for (int pl = 0; pl < n_planes; ++pl) {
                const uint32_t po = hdr.packed_offset[proj][pl];
                const uint32_t pb = hdr.packed_bytes[proj][pl];
                const uint32_t so = hdr.scale_offset[proj][pl];
                const uint32_t sb = hdr.scale_bytes[proj][pl];
                if (pb < expected_packed || sb < expected_scales) return -11;
                if (static_cast<size_t>(po) + pb > hdr.payload_bytes) return -12;
                if (static_cast<size_t>(so) + sb > hdr.payload_bytes) return -13;
                p_ptrs[pl] = raw + po;
                s_ptrs[pl] = reinterpret_cast<const uint16_t*>(raw + so);
            }
            const int rc = dequant_2bit_nplane_impl(
                n_planes, p_ptrs, s_ptrs, outs[proj], M, K, G, out_dtype, rot, gain
            );
            if (rc != 0) return -100 + rc;
        } else {
            if ((K % 128) != 0) return -14;
            const size_t expected_bytes = static_cast<size_t>(M) * static_cast<size_t>(K / 128) * TS_BLOCK_PTQ1_0_BYTES;
            const uint8_t* b_ptrs[TS_MAX_PLANES] = { nullptr, nullptr, nullptr };
            for (int pl = 0; pl < n_planes; ++pl) {
                const uint32_t po = hdr.packed_offset[proj][pl];
                const uint32_t pb = hdr.packed_bytes[proj][pl];
                if (pb < expected_bytes) return -15;
                if (static_cast<size_t>(po) + pb > hdr.payload_bytes) return -16;
                b_ptrs[pl] = raw + po;
            }
            const int rc = dequant_ptq1_0_nplane_impl(
                n_planes, b_ptrs, outs[proj], M, K, out_dtype, rot, gain
            );
            if (rc != 0) return -200 + rc;
        }
    }

    return 0;
}

int ts_pack_tp2_0_blocks(
    const uint8_t* p1_packed,
    const uint16_t* s1_f16,
    const uint8_t* p2_packed,
    const uint16_t* s2_f16,
    ts_block_tp2_0_t* out_blocks,
    size_t n_blocks
) {
    if (n_blocks == 0) return 0;
    if (p1_packed == nullptr || s1_f16 == nullptr || p2_packed == nullptr || s2_f16 == nullptr || out_blocks == nullptr) {
        return -1;
    }
    constexpr size_t kQBytes = TS_QK_TP2_0 / 4; // 32 bytes
    for (size_t b = 0; b < n_blocks; ++b) {
        out_blocks[b].d1 = s1_f16[b];
        out_blocks[b].d2 = s2_f16[b];
        std::memcpy(out_blocks[b].qs1, p1_packed + b * kQBytes, kQBytes);
        std::memcpy(out_blocks[b].qs2, p2_packed + b * kQBytes, kQBytes);
    }
    return 0;
}

int ts_unpack_tp2_0_blocks(
    const ts_block_tp2_0_t* blocks,
    uint8_t* out_p1_packed,
    uint16_t* out_s1_f16,
    uint8_t* out_p2_packed,
    uint16_t* out_s2_f16,
    size_t n_blocks
) {
    if (n_blocks == 0) return 0;
    if (blocks == nullptr || out_p1_packed == nullptr || out_s1_f16 == nullptr ||
        out_p2_packed == nullptr || out_s2_f16 == nullptr) {
        return -1;
    }
    constexpr size_t kQBytes = TS_QK_TP2_0 / 4; // 32 bytes
    for (size_t b = 0; b < n_blocks; ++b) {
        out_s1_f16[b] = blocks[b].d1;
        out_s2_f16[b] = blocks[b].d2;
        std::memcpy(out_p1_packed + b * kQBytes, blocks[b].qs1, kQBytes);
        std::memcpy(out_p2_packed + b * kQBytes, blocks[b].qs2, kQBytes);
    }
    return 0;
}

int ts_dequant_tp2_0_blocks(
    const ts_block_tp2_0_t* blocks,
    void* out,
    int M,
    int K,
    int out_dtype,
    int rotation
) {
    if (blocks == nullptr || out == nullptr) return -1;
    if (M <= 0 || K <= 0 || (K % TS_QK_TP2_0) != 0) return -2;
    if (out_dtype < TS_DTYPE_FP32 || out_dtype > TS_DTYPE_BF16) return -3;
    if (rotation < TS_ROT_NONE || rotation > TS_ROT_PLAIN_H128) return -4;

    const size_t n_blocks = static_cast<size_t>(M) * static_cast<size_t>(K / TS_QK_TP2_0);
    alignas(32) int8_t trits_buf[TS_QK_TP2_0];
    alignas(32) float acc_buf[TS_QK_TP2_0];

    for (size_t b = 0; b < n_blocks; ++b) {
        dispatch_unpack_2bit(blocks[b].qs1, trits_buf, TS_QK_TP2_0);
        dispatch_accum_trits_f32(trits_buf, fp16_to_fp32_fast(blocks[b].d1), acc_buf, TS_QK_TP2_0, true);

        dispatch_unpack_2bit(blocks[b].qs2, trits_buf, TS_QK_TP2_0);
        dispatch_accum_trits_f32(trits_buf, fp16_to_fp32_fast(blocks[b].d2), acc_buf, TS_QK_TP2_0, false);

        if (rotation != TS_ROT_NONE) {
            dispatch_fwht_128_unrotate(acc_buf, rotation);
        }
        dispatch_store_f32(acc_buf, out, b * TS_QK_TP2_0, TS_QK_TP2_0, out_dtype);
    }
    return 0;
}

} // extern "C"
