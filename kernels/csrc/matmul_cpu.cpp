// TritSpeed Section B: Two-plane / N-plane ternary GEMV/GEMM directly on packed planes
// Supports:
//  - 2-bit packed ternary (4 trits/byte, code = trit + 1 in {0,1,2}) with runtime group_size
//  - 5-trit PTQ1_0 packed blocks (28 bytes / 128 trits, embedded fp16 scale)
//  - Runtime n_planes (1, 2, 3, or general >= 1)
//  - Exact fp32 Walsh-Hadamard H128 rotation (NONE, SIGNED_R128, PLAIN_H128), rotate-once flag
//  - Default approx_mode=0: exact fp32 accumulation (AVX2+FMA / Arm NEON / SVE / scalar)
//  - Opt-in approx_mode=1: dynamic per-group symmetric int8 activation quant (AVX2 maddubs / Arm dotprod / i8mm)

#include "../include/tritspeed_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

namespace {

static constexpr float kInvSqrt128 = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)

static inline float fp16_to_f32_fast(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return ts_fp16_to_fp32(h);
#endif
}

// ============================================================================
// Exact fp32 128-point Sylvester Walsh-Hadamard transform (FWHT butterfly)
// ============================================================================
static inline void fwht_128_block_f32(float * v) {
#if defined(__AVX2__)
    // Load 128 floats into 16 YMM registers (or work in-place in L1d)
    // Stage h = 1, 2, 4 within 8-float YMM vectors, then h = 8, 16, 32, 64 across vectors.
    // Stage 1 (stride 1): pairs (0,1), (2,3), (4,5), (6,7)
    // Stage 2 (stride 2): pairs (0,2), (1,3), (4,6), (5,7)
    // Stage 4 (stride 4): pairs (0..3, 4..7)
    const __m256 sign_odd1 = _mm256_setr_ps(1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f);
    const __m256 sign_odd2 = _mm256_setr_ps(1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f);
    const __m256 sign_odd4 = _mm256_setr_ps(1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f);

    __m256 r[16];
    for (int i = 0; i < 16; ++i) {
        __m256 x = _mm256_loadu_ps(v + i * 8);
        // h = 1: swap adjacent pairs -> (x0+x1, x0-x1, ...)
        __m256 x_s1 = _mm256_permute_ps(x, 0xB1); // [1,0,3,2,5,4,7,6]
        // Even lanes: x + x_s1; Odd lanes: x_s1 - x = -(x - x_s1)
        // Wait: (a, b) -> (a+b, a-b). With sign_odd1 = (+1, -1, ...):
        // x * sign_odd1 = (a, -b), add x_s1 = (a+b, a-b)!
        x = _mm256_add_ps(_mm256_mul_ps(x, sign_odd1), x_s1);

        // h = 2: swap 2-float halves -> [2,3,0,1,6,7,4,5] = 0x4E
        __m256 x_s2 = _mm256_permute_ps(x, 0x4E);
        x = _mm256_add_ps(_mm256_mul_ps(x, sign_odd2), x_s2);

        // h = 4: swap 128-bit lanes
        __m256 x_s4 = _mm256_permute2f128_ps(x, x, 0x01);
        x = _mm256_add_ps(_mm256_mul_ps(x, sign_odd4), x_s4);

        r[i] = x;
    }
    // h = 8 (pairs of YMMs distance 1)
    for (int i = 0; i < 16; i += 2) {
        __m256 a = r[i], b = r[i + 1];
        r[i]     = _mm256_add_ps(a, b);
        r[i + 1] = _mm256_sub_ps(a, b);
    }
    // h = 16 (distance 2)
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            __m256 a = r[i + j], b = r[i + j + 2];
            r[i + j]     = _mm256_add_ps(a, b);
            r[i + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    // h = 32 (distance 4)
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            __m256 a = r[i + j], b = r[i + j + 4];
            r[i + j]     = _mm256_add_ps(a, b);
            r[i + j + 4] = _mm256_sub_ps(a, b);
        }
    }
    // h = 64 (distance 8) + normalize by 1/sqrt(128)
    const __m256 scale = _mm256_set1_ps(kInvSqrt128);
    for (int j = 0; j < 8; ++j) {
        __m256 a = r[j], b = r[j + 8];
        _mm256_storeu_ps(v + j * 8,       _mm256_mul_ps(_mm256_add_ps(a, b), scale));
        _mm256_storeu_ps(v + (j + 8) * 8, _mm256_mul_ps(_mm256_sub_ps(a, b), scale));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int h = 1; h < 128; h <<= 1) {
        if (h < 4) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + h];
                    v[i + j]     = a + b;
                    v[i + j + h] = a - b;
                }
            }
        } else {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = 0; j < h; j += 4) {
                    float32x4_t a = vld1q_f32(v + i + j);
                    float32x4_t b = vld1q_f32(v + i + j + h);
                    vst1q_f32(v + i + j,     vaddq_f32(a, b));
                    vst1q_f32(v + i + j + h, vsubq_f32(a, b));
                }
            }
        }
    }
    float32x4_t vs = vdupq_n_f32(kInvSqrt128);
    for (int i = 0; i < 128; i += 4) {
        vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vs));
    }
#else
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j]     = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) {
        v[i] *= kInvSqrt128;
    }
#endif
}

// Horizontal sum of 8 floats in __m256
#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

// ============================================================================
// Exact fp32 dot product of 2-bit packed trits over one group of size G
// ============================================================================
static inline float dot_2bit_group_exact_f32(
    const uint8_t * packed,
    const float   * x,
    int             G
) {
    int n_bytes = G >> 2;
    int b = 0;
    float acc_scalar = 0.0f;

#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i mask3  = _mm256_set1_epi32(3);
    const __m256i ones   = _mm256_set1_epi32(1);

    for (; b + 4 <= n_bytes; b += 4) {
        uint16_t raw0, raw1;
        std::memcpy(&raw0, packed + b, 2);
        std::memcpy(&raw1, packed + b + 2, 2);

        __m256i v0 = _mm256_set1_epi32((int)raw0);
        __m256i v1 = _mm256_set1_epi32((int)raw1);
        __m256i t0 = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(v0, shifts), mask3), ones);
        __m256i t1 = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(v1, shifts), mask3), ones);

        __m256 x0 = _mm256_loadu_ps(x + b * 4);
        __m256 x1 = _mm256_loadu_ps(x + b * 4 + 8);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t0), x0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t1), x1, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_cvtepi32_ps(t0), x0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_cvtepi32_ps(t1), x1));
#endif
    }
    for (; b + 2 <= n_bytes; b += 2) {
        uint16_t raw0;
        std::memcpy(&raw0, packed + b, 2);
        __m256i v0 = _mm256_set1_epi32((int)raw0);
        __m256i t0 = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(v0, shifts), mask3), ones);
        __m256 x0 = _mm256_loadu_ps(x + b * 4);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t0), x0, acc0);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_cvtepi32_ps(t0), x0));
#endif
    }
    acc_scalar = hsum256_ps(_mm256_add_ps(acc0, acc1));

#elif defined(__ARM_FEATURE_SVE)
    svfloat32_t acc = svdup_f32(0.0f);
    int k = 0;
    const uint64_t vl = svcntw();
    // Unpack into small stack buffer in chunks of 64 for SVE FMA
    alignas(64) float tbuf[64];
    while (k < G) {
        int chunk = std::min(64, G - k);
        int cb = chunk >> 2;
        for (int j = 0; j < cb; ++j) {
            uint8_t byte = packed[(k >> 2) + j];
            tbuf[4 * j + 0] = (float)((int)(byte & 3u) - 1);
            tbuf[4 * j + 1] = (float)((int)((byte >> 2) & 3u) - 1);
            tbuf[4 * j + 2] = (float)((int)((byte >> 4) & 3u) - 1);
            tbuf[4 * j + 3] = (float)((int)((byte >> 6) & 3u) - 1);
        }
        for (int i = 0; i < chunk; i += (int)vl) {
            svbool_t pg = svwhilelt_b32(i, chunk);
            svfloat32_t vt = svld1_f32(pg, tbuf + i);
            svfloat32_t vx = svld1_f32(pg, x + k + i);
            acc = svmla_f32_m(pg, acc, vt, vx);
        }
        k += chunk;
    }
    b = n_bytes;
    acc_scalar = svaddv_f32(svptrue_b32(), acc);

#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; b + 2 <= n_bytes; b += 2) {
        uint8_t b0 = packed[b];
        uint8_t b1 = packed[b + 1];
        int32_t t0[4] = {
            (int)(b0 & 3u) - 1,
            (int)((b0 >> 2) & 3u) - 1,
            (int)((b0 >> 4) & 3u) - 1,
            (int)((b0 >> 6) & 3u) - 1
        };
        int32_t t1[4] = {
            (int)(b1 & 3u) - 1,
            (int)((b1 >> 2) & 3u) - 1,
            (int)((b1 >> 4) & 3u) - 1,
            (int)((b1 >> 6) & 3u) - 1
        };
        float32x4_t ft0 = vcvtq_f32_s32(vld1q_s32(t0));
        float32x4_t ft1 = vcvtq_f32_s32(vld1q_s32(t1));
        acc0 = vfmaq_f32(acc0, ft0, vld1q_f32(x + b * 4));
        acc1 = vfmaq_f32(acc1, ft1, vld1q_f32(x + b * 4 + 4));
    }
    float32x4_t sum = vaddq_f32(acc0, acc1);
#if defined(__aarch64__)
    acc_scalar = vaddvq_f32(sum);
#else
    float tmp[4];
    vst1q_f32(tmp, sum);
    acc_scalar = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
#endif

    // Scalar tail for any remaining bytes
    for (; b < n_bytes; ++b) {
        uint8_t byte = packed[b];
        const float * xb = x + b * 4;
        acc_scalar += (float)((int)(byte & 3u) - 1) * xb[0];
        acc_scalar += (float)((int)((byte >> 2) & 3u) - 1) * xb[1];
        acc_scalar += (float)((int)((byte >> 4) & 3u) - 1) * xb[2];
        acc_scalar += (float)((int)((byte >> 6) & 3u) - 1) * xb[3];
    }
    return acc_scalar;
}

// Multi-batch (up to 4 batches) exact fp32 2-bit dot product over one group G:
// Decodes each packed weight byte ONCE and reuses across nb batches (nb in 1..4).
static inline void dot_2bit_group_exact_f32_nb(
    const uint8_t * packed,
    const float   * const * xs,
    int             nb,
    int             G,
    float         * out_dots
) {
    if (nb == 1) {
        out_dots[0] = dot_2bit_group_exact_f32(packed, xs[0], G);
        return;
    }
    int n_bytes = G >> 2;
    int b = 0;

#if defined(__AVX2__)
    __m256 acc[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i mask3  = _mm256_set1_epi32(3);
    const __m256i ones   = _mm256_set1_epi32(1);

    for (; b + 2 <= n_bytes; b += 2) {
        uint16_t raw;
        std::memcpy(&raw, packed + b, 2);
        __m256i v  = _mm256_set1_epi32((int)raw);
        __m256i ti = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(v, shifts), mask3), ones);
        __m256  tf = _mm256_cvtepi32_ps(ti);
        int off = b * 4;
        for (int bi = 0; bi < nb; ++bi) {
            __m256 xv = _mm256_loadu_ps(xs[bi] + off);
#if defined(__FMA__)
            acc[bi] = _mm256_fmadd_ps(tf, xv, acc[bi]);
#else
            acc[bi] = _mm256_add_ps(acc[bi], _mm256_mul_ps(tf, xv));
#endif
        }
    }
    for (int bi = 0; bi < nb; ++bi) {
        out_dots[bi] = hsum256_ps(acc[bi]);
    }
#else
    for (int bi = 0; bi < nb; ++bi) {
        out_dots[bi] = 0.0f;
    }
#endif

    for (; b < n_bytes; ++b) {
        uint8_t byte = packed[b];
        float t0 = (float)((int)(byte & 3u) - 1);
        float t1 = (float)((int)((byte >> 2) & 3u) - 1);
        float t2 = (float)((int)((byte >> 4) & 3u) - 1);
        float t3 = (float)((int)((byte >> 6) & 3u) - 1);
        int off = b * 4;
        for (int bi = 0; bi < nb; ++bi) {
            const float * xb = xs[bi] + off;
            out_dots[bi] += t0 * xb[0] + t1 * xb[1] + t2 * xb[2] + t3 * xb[3];
        }
    }
}

// ============================================================================
// Opt-in approx_mode=1: Per-group symmetric int8 activation quantization
// Stride-4 layout: qx_s[s * (G/4) + j] = qx[4*j + s], s in {0,1,2,3}
// ============================================================================
struct QuantGroupX {
    float   scale;
    int32_t sum_q;
};

static void quantize_x_groups_stride4(
    const float * x,
    int           B,
    int           K,
    int           G,
    int8_t      * qx_s4,   // [B * K] stored per group as 4 strips of G/4 bytes
    QuantGroupX * meta     // [B * (K/G)]
) {
    const int n_groups = K / G;
    const int strip_len = G >> 2;
    for (int bi = 0; bi < B; ++bi) {
        const float * xb = x + (size_t)bi * K;
        for (int g = 0; g < n_groups; ++g) {
            const float * xg = xb + (size_t)g * G;
            float amax = 0.0f;
            for (int i = 0; i < G; ++i) {
                float a = std::fabs(xg[i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t * dst = qx_s4 + ((size_t)bi * K + (size_t)g * G);
            int8_t * s0 = dst + 0 * strip_len;
            int8_t * s1 = dst + 1 * strip_len;
            int8_t * s2 = dst + 2 * strip_len;
            int8_t * s3 = dst + 3 * strip_len;
            int32_t sq = 0;
            for (int j = 0; j < strip_len; ++j) {
                int q0 = (int)std::lrintf(xg[4 * j + 0] * inv_d);
                int q1 = (int)std::lrintf(xg[4 * j + 1] * inv_d);
                int q2 = (int)std::lrintf(xg[4 * j + 2] * inv_d);
                int q3 = (int)std::lrintf(xg[4 * j + 3] * inv_d);
                q0 = std::max(-127, std::min(127, q0));
                q1 = std::max(-127, std::min(127, q1));
                q2 = std::max(-127, std::min(127, q2));
                q3 = std::max(-127, std::min(127, q3));
                s0[j] = (int8_t)q0;
                s1[j] = (int8_t)q1;
                s2[j] = (int8_t)q2;
                s3[j] = (int8_t)q3;
                sq += q0 + q1 + q2 + q3;
            }
            meta[(size_t)bi * n_groups + g] = { d, sq };
        }
    }
}

static inline int32_t dot_2bit_group_i8_stride4(
    const uint8_t * packed,
    const int8_t  * qx_s4,
    int32_t         sum_qx,
    int             G
) {
    const int strip_len = G >> 2;
    const int8_t * s0 = qx_s4 + 0 * strip_len;
    const int8_t * s1 = qx_s4 + 1 * strip_len;
    const int8_t * s2 = qx_s4 + 2 * strip_len;
    const int8_t * s3 = qx_s4 + 3 * strip_len;
    int32_t acc = 0;
    int j = 0;

#if defined(__AVX2__)
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i vsum32 = _mm256_setzero_si256();
    for (; j + 32 <= strip_len; j += 32) {
        __m256i w = _mm256_loadu_si256((const __m256i *)(packed + j));
        __m256i c0 = _mm256_and_si256(w, mask03);
        __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(w, 2), mask03);
        __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask03);
        __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(w, 6), mask03);

        __m256i p0 = _mm256_maddubs_epi16(c0, _mm256_loadu_si256((const __m256i *)(s0 + j)));
        __m256i p1 = _mm256_maddubs_epi16(c1, _mm256_loadu_si256((const __m256i *)(s1 + j)));
        __m256i p2 = _mm256_maddubs_epi16(c2, _mm256_loadu_si256((const __m256i *)(s2 + j)));
        __m256i p3 = _mm256_maddubs_epi16(c3, _mm256_loadu_si256((const __m256i *)(s3 + j)));

        __m256i p01 = _mm256_add_epi16(p0, p1);
        __m256i p23 = _mm256_add_epi16(p2, p3);
        __m256i pall = _mm256_add_epi16(p01, p23);
        vsum32 = _mm256_add_epi32(vsum32, _mm256_madd_epi16(pall, ones16));
    }
    acc = hsum256_epi32(vsum32);
    // 16-byte SSE/AVX2 chunk (e.g. G = 64 -> strip_len = 16)
    for (; j + 16 <= strip_len; j += 16) {
        __m128i mask03_128 = _mm_set1_epi8(0x03);
        __m128i ones16_128 = _mm_set1_epi16(1);
        __m128i w = _mm_loadu_si128((const __m128i *)(packed + j));
        __m128i c0 = _mm_and_si128(w, mask03_128);
        __m128i c1 = _mm_and_si128(_mm_srli_epi16(w, 2), mask03_128);
        __m128i c2 = _mm_and_si128(_mm_srli_epi16(w, 4), mask03_128);
        __m128i c3 = _mm_and_si128(_mm_srli_epi16(w, 6), mask03_128);
        __m128i p0 = _mm_maddubs_epi16(c0, _mm_loadu_si128((const __m128i *)(s0 + j)));
        __m128i p1 = _mm_maddubs_epi16(c1, _mm_loadu_si128((const __m128i *)(s1 + j)));
        __m128i p2 = _mm_maddubs_epi16(c2, _mm_loadu_si128((const __m128i *)(s2 + j)));
        __m128i p3 = _mm_maddubs_epi16(c3, _mm_loadu_si128((const __m128i *)(s3 + j)));
        __m128i pall = _mm_add_epi16(_mm_add_epi16(p0, p1), _mm_add_epi16(p2, p3));
        __m128i v32 = _mm_madd_epi16(pall, ones16_128);
        v32 = _mm_add_epi32(v32, _mm_shuffle_epi32(v32, _MM_SHUFFLE(1, 0, 3, 2)));
        v32 = _mm_add_epi32(v32, _mm_shuffle_epi32(v32, _MM_SHUFFLE(2, 3, 0, 1)));
        acc += _mm_cvtsi128_si32(v32);
    }

#elif defined(__ARM_FEATURE_DOTPROD)
    uint8x16_t mask03 = vdupq_n_u8(0x03);
    int8x16_t  ones8  = vdupq_n_s8(1);
    int32x4_t  vsum32 = vdupq_n_s32(0);
    for (; j + 16 <= strip_len; j += 16) {
        uint8x16_t w  = vld1q_u8(packed + j);
        int8x16_t  t0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(w, mask03)), ones8);
        int8x16_t  t1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(w, 2), mask03)), ones8);
        int8x16_t  t2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(w, 4), mask03)), ones8);
        int8x16_t  t3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(w, 6)), ones8);
        vsum32 = vdotq_s32(vsum32, t0, vld1q_s8(s0 + j));
        vsum32 = vdotq_s32(vsum32, t1, vld1q_s8(s1 + j));
        vsum32 = vdotq_s32(vsum32, t2, vld1q_s8(s2 + j));
        vsum32 = vdotq_s32(vsum32, t3, vld1q_s8(s3 + j));
    }
    // In Arm dotprod path we subtracted 1 directly, so return directly after tail!
    acc = vaddvq_s32(vsum32);
    for (; j < strip_len; ++j) {
        uint8_t byte = packed[j];
        acc += ((int)(byte & 3u) - 1) * (int)s0[j];
        acc += ((int)((byte >> 2) & 3u) - 1) * (int)s1[j];
        acc += ((int)((byte >> 4) & 3u) - 1) * (int)s2[j];
        acc += ((int)((byte >> 6) & 3u) - 1) * (int)s3[j];
    }
    return acc;
#endif

    for (; j < strip_len; ++j) {
        uint8_t byte = packed[j];
        acc += (int)(byte & 3u) * (int)s0[j];
        acc += (int)((byte >> 2) & 3u) * (int)s1[j];
        acc += (int)((byte >> 4) & 3u) * (int)s2[j];
        acc += (int)((byte >> 6) & 3u) * (int)s3[j];
    }
    return acc - sum_qx;
}

// ============================================================================
// PTQ1_0 128-trit block dot product (exact fp32 and opt-in int8)
// Block layout (28 bytes):
//   bytes  0..15: 16 lanes x 5 digits -> trits[i*16 + l], i=0..4, l=0..15
//   bytes 16..23:  8 lanes x 5 digits -> trits[80 + i*8 + l], i=0..4, l=0..7
//   bytes 24..25:  2 lanes x 4 digits -> trits[120 + i*2 + l], i=0..3, l=0..1
//   bytes 26..27: fp16 scale (LE)
// Decode: iteratively v3 = v * 3; trit = (v3 >> 8) - 1; v = v3 & 255
// ============================================================================
static inline float dot_ptq1_0_block_exact_f32(
    const uint8_t * blk,
    const float   * x
) {
    uint16_t d_u16;
    std::memcpy(&d_u16, blk + 26, 2);
    float d = fp16_to_f32_fast(d_u16);
    if (d == 0.0f) return 0.0f;

    float acc_scalar = 0.0f;

#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i maskff = _mm256_set1_epi16(0x00FF);

    // 16 lanes x 5 digits -> trits 0..79
    __m128i b16 = _mm_loadu_si128((const __m128i *)blk);
    __m256i v16 = _mm256_cvtepu8_epi16(b16);
    for (int i = 0; i < 5; ++i) {
        __m256i v3 = _mm256_add_epi16(v16, _mm256_add_epi16(v16, v16));
        __m256i t16 = _mm256_sub_epi16(_mm256_srli_epi16(v3, 8), ones16);
        v16 = _mm256_and_si256(v3, maskff);

        __m128i t_lo = _mm256_castsi256_si128(t16);
        __m128i t_hi = _mm256_extracti128_si256(t16, 1);
        __m256 tf0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(t_lo));
        __m256 tf1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(t_hi));
        __m256 x0  = _mm256_loadu_ps(x + i * 16);
        __m256 x1  = _mm256_loadu_ps(x + i * 16 + 8);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(tf0, x0, acc0);
        acc1 = _mm256_fmadd_ps(tf1, x1, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(tf0, x0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(tf1, x1));
#endif
    }

    // 8 lanes x 5 digits -> trits 80..119
    __m128i b8 = _mm_loadl_epi64((const __m128i *)(blk + 16));
    __m128i v8 = _mm_cvtepu8_epi16(b8);
    const __m128i ones16_128 = _mm_set1_epi16(1);
    const __m128i maskff_128 = _mm_set1_epi16(0x00FF);
    for (int i = 0; i < 5; ++i) {
        __m128i v3 = _mm_add_epi16(v8, _mm_add_epi16(v8, v8));
        __m128i t8 = _mm_sub_epi16(_mm_srli_epi16(v3, 8), ones16_128);
        v8 = _mm_and_si128(v3, maskff_128);

        __m256 tf = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(t8));
        __m256 xv = _mm256_loadu_ps(x + 80 + i * 8);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(tf, xv, acc0);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(tf, xv));
#endif
    }
    acc_scalar = hsum256_ps(_mm256_add_ps(acc0, acc1));

    // 2 lanes x 4 digits -> trits 120..127
    uint32_t c0 = blk[24], c1 = blk[25];
    for (int i = 0; i < 4; ++i) {
        c0 *= 3u;
        c1 *= 3u;
        acc_scalar += (float)((int)(c0 >> 8) - 1) * x[120 + i * 2 + 0];
        acc_scalar += (float)((int)(c1 >> 8) - 1) * x[120 + i * 2 + 1];
        c0 &= 0xFFu;
        c1 &= 0xFFu;
    }
#else
    // Portable exact decode + dot (also clean for NEON auto-vectorization)
    uint16_t v16[16];
    for (int l = 0; l < 16; ++l) v16[l] = blk[l];
    for (int i = 0; i < 5; ++i) {
        const float * xi = x + i * 16;
        for (int l = 0; l < 16; ++l) {
            uint16_t v3 = (uint16_t)(v16[l] * 3u);
            acc_scalar += (float)((int)(v3 >> 8) - 1) * xi[l];
            v16[l] = v3 & 0xFFu;
        }
    }
    uint16_t v8[8];
    for (int l = 0; l < 8; ++l) v8[l] = blk[16 + l];
    for (int i = 0; i < 5; ++i) {
        const float * xi = x + 80 + i * 8;
        for (int l = 0; l < 8; ++l) {
            uint16_t v3 = (uint16_t)(v8[l] * 3u);
            acc_scalar += (float)((int)(v3 >> 8) - 1) * xi[l];
            v8[l] = v3 & 0xFFu;
        }
    }
    uint16_t c0 = blk[24], c1 = blk[25];
    for (int i = 0; i < 4; ++i) {
        c0 = (uint16_t)(c0 * 3u);
        c1 = (uint16_t)(c1 * 3u);
        acc_scalar += (float)((int)(c0 >> 8) - 1) * x[120 + i * 2 + 0];
        acc_scalar += (float)((int)(c1 >> 8) - 1) * x[120 + i * 2 + 1];
        c0 &= 0xFFu;
        c1 &= 0xFFu;
    }
#endif
    return d * acc_scalar;
}

static inline void decode_ptq1_0_codes_u8(const uint8_t * blk, uint8_t * codes128) {
#if defined(__AVX2__)
    const __m256i maskff = _mm256_set1_epi16(0x00FF);
    __m256i v16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)blk));
    for (int i = 0; i < 5; ++i) {
        __m256i v3 = _mm256_add_epi16(v16, _mm256_add_epi16(v16, v16));
        __m256i c16 = _mm256_srli_epi16(v3, 8);
        v16 = _mm256_and_si256(v3, maskff);
        __m128i lo = _mm256_castsi256_si128(c16);
        __m128i hi = _mm256_extracti128_si256(c16, 1);
        _mm_storeu_si128((__m128i *)(codes128 + i * 16), _mm_packus_epi16(lo, hi));
    }
    const __m128i maskff_128 = _mm_set1_epi16(0x00FF);
    __m128i v8 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(blk + 16)));
    for (int i = 0; i < 5; ++i) {
        __m128i v3 = _mm_add_epi16(v8, _mm_add_epi16(v8, v8));
        __m128i c8 = _mm_srli_epi16(v3, 8);
        v8 = _mm_and_si128(v3, maskff_128);
        __m128i packed8 = _mm_packus_epi16(c8, c8);
        _mm_storel_epi64((__m128i *)(codes128 + 80 + i * 8), packed8);
    }
    uint32_t c0 = blk[24], c1 = blk[25];
    for (int i = 0; i < 4; ++i) {
        c0 *= 3u;
        c1 *= 3u;
        codes128[120 + i * 2 + 0] = (uint8_t)(c0 >> 8);
        codes128[120 + i * 2 + 1] = (uint8_t)(c1 >> 8);
        c0 &= 0xFFu;
        c1 &= 0xFFu;
    }
#else
    uint16_t v16[16];
    for (int l = 0; l < 16; ++l) v16[l] = blk[l];
    for (int i = 0; i < 5; ++i) {
        for (int l = 0; l < 16; ++l) {
            uint16_t v3 = (uint16_t)(v16[l] * 3u);
            codes128[i * 16 + l] = (uint8_t)(v3 >> 8);
            v16[l] = v3 & 0xFFu;
        }
    }
    uint16_t v8[8];
    for (int l = 0; l < 8; ++l) v8[l] = blk[16 + l];
    for (int i = 0; i < 5; ++i) {
        for (int l = 0; l < 8; ++l) {
            uint16_t v3 = (uint16_t)(v8[l] * 3u);
            codes128[80 + i * 8 + l] = (uint8_t)(v3 >> 8);
            v8[l] = v3 & 0xFFu;
        }
    }
    uint16_t c0 = blk[24], c1 = blk[25];
    for (int i = 0; i < 4; ++i) {
        c0 = (uint16_t)(c0 * 3u);
        c1 = (uint16_t)(c1 * 3u);
        codes128[120 + i * 2 + 0] = (uint8_t)(c0 >> 8);
        codes128[120 + i * 2 + 1] = (uint8_t)(c1 >> 8);
        c0 &= 0xFFu;
        c1 &= 0xFFu;
    }
#endif
}

static inline float dot_ptq1_0_block_i8(
    const uint8_t * blk,
    const int8_t  * qx128,
    float           dx,
    int32_t         sum_qx
) {
    uint16_t d_u16;
    std::memcpy(&d_u16, blk + 26, 2);
    float d = fp16_to_f32_fast(d_u16);
    if (d == 0.0f || dx == 0.0f) return 0.0f;

    alignas(32) uint8_t codes[128];
    decode_ptq1_0_codes_u8(blk, codes);

    int32_t acc = 0;
#if defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i p0 = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(codes +  0)),
                                      _mm256_loadu_si256((const __m256i *)(qx128 +  0)));
    __m256i p1 = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(codes + 32)),
                                      _mm256_loadu_si256((const __m256i *)(qx128 + 32)));
    __m256i p2 = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(codes + 64)),
                                      _mm256_loadu_si256((const __m256i *)(qx128 + 64)));
    __m256i p3 = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(codes + 96)),
                                      _mm256_loadu_si256((const __m256i *)(qx128 + 96)));
    __m256i sum16 = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
    acc = hsum256_epi32(_mm256_madd_epi16(sum16, ones16)) - sum_qx;
#elif defined(__ARM_FEATURE_DOTPROD)
    (void)sum_qx;
    int8x16_t ones8 = vdupq_n_s8(1);
    int32x4_t vsum = vdupq_n_s32(0);
    for (int i = 0; i < 128; i += 16) {
        int8x16_t t = vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(codes + i)), ones8);
        vsum = vdotq_s32(vsum, t, vld1q_s8(qx128 + i));
    }
    acc = vaddvq_s32(vsum);
#else
    for (int i = 0; i < 128; ++i) {
        acc += (int)codes[i] * (int)qx128[i];
    }
    acc -= sum_qx;
#endif
    return (d * dx) * (float)acc;
}

static void quantize_x_groups_linear128(
    const float * x,
    int           B,
    int           K,
    int8_t      * qx,
    QuantGroupX * meta
) {
    const int n_groups = K / 128;
    for (int bi = 0; bi < B; ++bi) {
        const float * xb = x + (size_t)bi * K;
        for (int g = 0; g < n_groups; ++g) {
            const float * xg = xb + (size_t)g * 128;
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) {
                float a = std::fabs(xg[i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int8_t * dst = qx + ((size_t)bi * K + (size_t)g * 128);
            int32_t sq = 0;
            for (int i = 0; i < 128; ++i) {
                int q = (int)std::lrintf(xg[i] * inv_d);
                q = std::max(-127, std::min(127, q));
                dst[i] = (int8_t)q;
                sq += q;
            }
            meta[(size_t)bi * n_groups + g] = { d, sq };
        }
    }
}

} // namespace

// ============================================================================
// Extern "C" API
// ============================================================================
extern "C" {

uint32_t ts_matmul_cpu_isa_flags(void) {
    uint32_t flags = 0;
#if defined(__AVX2__)
    flags |= (1u << 0);
#endif
#if defined(__FMA__)
    flags |= (1u << 1);
#endif
#if defined(__F16C__)
    flags |= (1u << 2);
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
    flags |= (1u << 3);
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    flags |= (1u << 4);
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    flags |= (1u << 5);
#endif
#if defined(__ARM_FEATURE_SVE)
    flags |= (1u << 6);
#endif
#if defined(_OPENMP)
    flags |= (1u << 7);
#endif
    return flags;
}

void ts_rotate_h128_f32(
    const float * x,
    float       * x_rot,
    int           batch,
    int           K,
    int           rotation_mode
) {
    if (batch <= 0 || K <= 0) return;

    if (rotation_mode == TS_ROT_NONE) {
        if (x_rot != x) {
            std::memcpy(x_rot, x, (size_t)batch * (size_t)K * sizeof(float));
        }
        return;
    }

    const int n_blocks_per_row = K / 128;
    const int total_blocks = batch * n_blocks_per_row;
    const bool apply_signs = (rotation_mode == TS_ROT_SIGNED_R128);

    // Preconvert signs once to float32
    alignas(32) float signs_f32[128];
    if (apply_signs) {
        for (int i = 0; i < 128; ++i) {
            signs_f32[i] = (float)TS_R128_SIGNS_I8[i];
        }
    }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (total_blocks >= 64)
#endif
    for (int blk = 0; blk < total_blocks; ++blk) {
        const float * src = x     + (size_t)blk * 128;
        float       * dst = x_rot + (size_t)blk * 128;
        if (apply_signs) {
#if defined(__AVX2__)
            for (int i = 0; i < 128; i += 8) {
                __m256 xv = _mm256_loadu_ps(src + i);
                __m256 sv = _mm256_load_ps(signs_f32 + i);
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(xv, sv));
            }
#else
            for (int i = 0; i < 128; ++i) {
                dst[i] = src[i] * signs_f32[i];
            }
#endif
        } else if (dst != src) {
            std::memcpy(dst, src, 128 * sizeof(float));
        }
        fwht_128_block_f32(dst);
    }
}

void ts_matmul_2bit_nplane_f32(
    const float          * x,
    int                    n_planes,
    const uint8_t * const * packed,
    const uint16_t * const * scales_f16,
    float                * y,
    int                    B,
    int                    M,
    int                    K,
    int                    group_size,
    int                    rotation_mode,
    int                    x_already_rotated,
    int                    approx_mode
) {
    if (B <= 0 || M <= 0 || K <= 0 || n_planes <= 0 || group_size <= 0) return;

    const int n_groups = K / group_size;
    const int k_bytes  = K >> 2;
    const int g_bytes  = group_size >> 2;

    std::vector<float> x_rot_buf;
    const float * x_use = x;
    if (!x_already_rotated && rotation_mode != TS_ROT_NONE) {
        x_rot_buf.resize((size_t)B * (size_t)K);
        ts_rotate_h128_f32(x, x_rot_buf.data(), B, K, rotation_mode);
        x_use = x_rot_buf.data();
    }

    // Opt-in approximate mode: per-group dynamic symmetric int8 activations
    if (approx_mode == 1) {
        std::vector<int8_t>      qx_s4((size_t)B * (size_t)K);
        std::vector<QuantGroupX> meta((size_t)B * (size_t)n_groups);
        quantize_x_groups_stride4(x_use, B, K, group_size, qx_s4.data(), meta.data());

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)M * (size_t)B >= 64)
#endif
        for (int m = 0; m < M; ++m) {
            const size_t w_row_off = (size_t)m * (size_t)k_bytes;
            const size_t s_row_off = (size_t)m * (size_t)n_groups;
            for (int bi = 0; bi < B; ++bi) {
                const int8_t * qx_b = qx_s4.data() + (size_t)bi * (size_t)K;
                const QuantGroupX * mb = meta.data() + (size_t)bi * (size_t)n_groups;
                float total = 0.0f;
                for (int g = 0; g < n_groups; ++g) {
                    const int8_t * qx_g = qx_b + (size_t)g * (size_t)group_size;
                    const float    dx   = mb[g].scale;
                    const int32_t  sq   = mb[g].sum_q;
                    if (dx == 0.0f) continue;
                    const size_t wg_off = w_row_off + (size_t)g * (size_t)g_bytes;
                    const size_t sg_off = s_row_off + (size_t)g;
                    for (int p = 0; p < n_planes; ++p) {
                        float sp = fp16_to_f32_fast(scales_f16[p][sg_off]);
                        if (sp == 0.0f) continue;
                        int32_t dot = dot_2bit_group_i8_stride4(
                            packed[p] + wg_off, qx_g, sq, group_size);
                        total += (sp * dx) * (float)dot;
                    }
                }
                y[(size_t)bi * (size_t)M + (size_t)m] = total;
            }
        }
        return;
    }

    // Default approx_mode == 0: Exact fp32 accumulation directly on packed planes
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)M * (size_t)B >= 64)
#endif
    for (int m = 0; m < M; ++m) {
        const size_t w_row_off = (size_t)m * (size_t)k_bytes;
        const size_t s_row_off = (size_t)m * (size_t)n_groups;

        // Tile batches in groups of 4 to reuse decoded weight bytes across batches
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int nb = std::min(4, B - b0);
            float totals[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const float * x_ptrs[4];

            for (int g = 0; g < n_groups; ++g) {
                const size_t x_g_off = (size_t)g * (size_t)group_size;
                for (int bi = 0; bi < nb; ++bi) {
                    x_ptrs[bi] = x_use + (size_t)(b0 + bi) * (size_t)K + x_g_off;
                }
                const size_t wg_off = w_row_off + (size_t)g * (size_t)g_bytes;
                const size_t sg_off = s_row_off + (size_t)g;

                for (int p = 0; p < n_planes; ++p) {
                    float sp = fp16_to_f32_fast(scales_f16[p][sg_off]);
                    if (sp == 0.0f) continue;
                    float dots[4];
                    dot_2bit_group_exact_f32_nb(packed[p] + wg_off, x_ptrs, nb, group_size, dots);
                    for (int bi = 0; bi < nb; ++bi) {
                        totals[bi] += sp * dots[bi];
                    }
                }
            }

            for (int bi = 0; bi < nb; ++bi) {
                y[(size_t)(b0 + bi) * (size_t)M + (size_t)m] = totals[bi];
            }
        }
    }
}

void ts_matmul_ptq1_0_nplane_f32(
    const float          * x,
    int                    n_planes,
    const uint8_t * const * blocks,
    float                * y,
    int                    B,
    int                    M,
    int                    K,
    int                    rotation_mode,
    int                    x_already_rotated,
    int                    approx_mode
) {
    if (B <= 0 || M <= 0 || K <= 0 || n_planes <= 0) return;

    const int n_blocks = K / TS_QK_PTQ1_0;
    const size_t row_bytes = (size_t)n_blocks * (size_t)TS_BLOCK_PTQ1_0_BYTES;

    std::vector<float> x_rot_buf;
    const float * x_use = x;
    if (!x_already_rotated && rotation_mode != TS_ROT_NONE) {
        x_rot_buf.resize((size_t)B * (size_t)K);
        ts_rotate_h128_f32(x, x_rot_buf.data(), B, K, rotation_mode);
        x_use = x_rot_buf.data();
    }

    if (approx_mode == 1) {
        std::vector<int8_t>      qx((size_t)B * (size_t)K);
        std::vector<QuantGroupX> meta((size_t)B * (size_t)n_blocks);
        quantize_x_groups_linear128(x_use, B, K, qx.data(), meta.data());

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)M * (size_t)B >= 64)
#endif
        for (int m = 0; m < M; ++m) {
            const size_t w_row_off = (size_t)m * row_bytes;
            for (int bi = 0; bi < B; ++bi) {
                const int8_t * qx_b = qx.data() + (size_t)bi * (size_t)K;
                const QuantGroupX * mb = meta.data() + (size_t)bi * (size_t)n_blocks;
                float total = 0.0f;
                for (int g = 0; g < n_blocks; ++g) {
                    const int8_t * qx_g = qx_b + (size_t)g * 128;
                    const float dx = mb[g].scale;
                    const int32_t sq = mb[g].sum_q;
                    if (dx == 0.0f) continue;
                    const size_t blk_off = w_row_off + (size_t)g * TS_BLOCK_PTQ1_0_BYTES;
                    for (int p = 0; p < n_planes; ++p) {
                        total += dot_ptq1_0_block_i8(blocks[p] + blk_off, qx_g, dx, sq);
                    }
                }
                y[(size_t)bi * (size_t)M + (size_t)m] = total;
            }
        }
        return;
    }

    // Default approx_mode == 0: Exact fp32 accumulation
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)M * (size_t)B >= 64)
#endif
    for (int m = 0; m < M; ++m) {
        const size_t w_row_off = (size_t)m * row_bytes;
        for (int bi = 0; bi < B; ++bi) {
            const float * xb = x_use + (size_t)bi * (size_t)K;
            float total = 0.0f;
            for (int g = 0; g < n_blocks; ++g) {
                const float * xg = xb + (size_t)g * 128;
                const size_t blk_off = w_row_off + (size_t)g * TS_BLOCK_PTQ1_0_BYTES;
                for (int p = 0; p < n_planes; ++p) {
                    total += dot_ptq1_0_block_exact_f32(blocks[p] + blk_off, xg);
                }
            }
            y[(size_t)bi * (size_t)M + (size_t)m] = total;
        }
    }
}

} // extern "C"
