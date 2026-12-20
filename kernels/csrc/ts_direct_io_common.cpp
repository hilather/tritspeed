#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "tritspeed_direct_io.h"
#include "tritspeed_usage_profile.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#else
#include <unistd.h>
#endif

#if defined(__x86_64__) && defined(__SSE4_2__)
#include <nmmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace {

std::atomic<int> g_force_preadv2{0};
std::atomic<int> g_force_direct_einval{0};

/* Deterministic I/O jitter & fault-injection test hook state */
std::atomic<uint32_t> g_jitter_max_ms{0};
std::mutex            g_jitter_mu;
uint32_t              g_jitter_min_ms{0};
uint64_t              g_jitter_rng_state{0x9E3779B97F4A7C15ULL};

std::atomic<bool>     g_fault_active{false};
std::atomic<int64_t>  g_fault_remaining{-1};
std::atomic<int>      g_fault_err_code{TS_IO_ERR_IO};

inline uint64_t splitmix64_next(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline size_t align_up_sz(size_t n, size_t a) noexcept {
    return (n + a - 1u) & ~(a - 1u);
}

inline uint64_t align_up_u64(uint64_t n, uint64_t a) noexcept {
    return (n + a - 1u) & ~(a - 1u);
}

/* P0-5: 64-bit portable file seek/tell (safe for >2 GiB / >4 GiB files on Windows LLP64!) */
inline int ts_fseek64(FILE* fp, int64_t offset, int whence) noexcept {
#if defined(_WIN32)
    return ::_fseeki64(fp, static_cast<__int64>(offset), whence);
#else
    return ::fseeko(fp, static_cast<off_t>(offset), whence);
#endif
}

inline int64_t ts_ftell64(FILE* fp) noexcept {
#if defined(_WIN32)
    return static_cast<int64_t>(::_ftelli64(fp));
#else
    return static_cast<int64_t>(::ftello(fp));
#endif
}

/* Safe size_t multiplication helper (P1-10) */
inline bool safe_mul_sz(size_t a, size_t b, size_t* out) noexcept {
    if (a != 0 && b > (std::numeric_limits<size_t>::max() / a)) return false;
    *out = a * b;
    return true;
}

/* ==========================================================================
 * 3-Way Unrolled HW CRC32C + Exact GF(2) Block-Shift Tables (K = 1024 B)
 * ========================================================================== */
constexpr uint32_t kCrc32cPoly = 0x82F63B78u;
constexpr size_t   kCrcStripe  = 1024u;

uint32_t gf2_mat_vec(const uint32_t mat[32], uint32_t vec) noexcept {
    uint32_t sum = 0;
    int i = 0;
    while (vec) {
        if (vec & 1u) sum ^= mat[i];
        vec >>= 1;
        ++i;
    }
    return sum;
}

void gf2_mat_sq(uint32_t dst[32], const uint32_t src[32]) noexcept {
    for (int i = 0; i < 32; ++i) {
        dst[i] = gf2_mat_vec(src, src[i]);
    }
}

struct Crc32cTables {
    uint32_t sw_tbl[256];
    uint32_t shift1024[4][256];

    Crc32cTables() noexcept {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c >> 1) ^ ((c & 1u) ? kCrc32cPoly : 0u);
            }
            sw_tbl[i] = c;
        }
        uint32_t odd[32], even[32], op[32], res[32], tmp[32];
        odd[0] = kCrc32cPoly;
        for (int i = 1; i < 32; ++i) odd[i] = 1u << (i - 1);
        gf2_mat_sq(even, odd);   /* 2 bits */
        gf2_mat_sq(odd, even);   /* 4 bits */
        gf2_mat_sq(op, odd);     /* 8 bits = 1 byte */

        for (int i = 0; i < 32; ++i) res[i] = 1u << i;
        size_t rem = kCrcStripe;
        while (rem > 0) {
            if (rem & 1u) {
                for (int i = 0; i < 32; ++i) tmp[i] = gf2_mat_vec(op, res[i]);
                std::memcpy(res, tmp, sizeof(res));
            }
            rem >>= 1;
            if (rem > 0) {
                gf2_mat_sq(tmp, op);
                std::memcpy(op, tmp, sizeof(op));
            }
        }
        for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
            const int base = byte_idx * 8;
            for (int b = 0; b < 256; ++b) {
                uint32_t acc = 0;
                for (int bit = 0; bit < 8; ++bit) {
                    if ((b >> bit) & 1) acc ^= res[base + bit];
                }
                shift1024[byte_idx][b] = acc;
            }
        }
    }
};

const Crc32cTables& crc_tables() noexcept {
    static const Crc32cTables t;
    return t;
}

inline uint32_t crc_shift_1024(uint32_t c) noexcept {
    const auto& sh = crc_tables().shift1024;
    return sh[0][c & 0xFFu] ^
           sh[1][(c >> 8) & 0xFFu] ^
           sh[2][(c >> 16) & 0xFFu] ^
           sh[3][(c >> 24) & 0xFFu];
}

/* Exact llama.cpp kvalues_iq4nl */
constexpr int8_t kIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

constexpr uint16_t kPow3[5] = { 1u, 3u, 9u, 27u, 81u };

inline void dequant_ptq1_0_block(const uint8_t* blk, float* out128) noexcept {
    uint16_t d_raw = 0;
    std::memcpy(&d_raw, blk + 26, sizeof(d_raw));
    const float d = ts_fp16_to_fp32(d_raw);
    for (int n = 0; n < 5; ++n) {
        for (int j = 0; j < 16; ++j) {
            const int trit = static_cast<int>((((static_cast<uint16_t>(blk[j]) * kPow3[n]) & 0xFFu) * 3u) >> 8) - 1;
            out128[n * 16 + j] = static_cast<float>(trit) * d;
        }
    }
    for (int n = 0; n < 5; ++n) {
        for (int j = 0; j < 8; ++j) {
            const int trit = static_cast<int>((((static_cast<uint16_t>(blk[16 + j]) * kPow3[n]) & 0xFFu) * 3u) >> 8) - 1;
            out128[80 + n * 8 + j] = static_cast<float>(trit) * d;
        }
    }
    for (int n = 0; n < 4; ++n) {
        for (int j = 0; j < 2; ++j) {
            const int trit = static_cast<int>((((static_cast<uint16_t>(blk[24 + j]) * kPow3[n]) & 0xFFu) * 3u) >> 8) - 1;
            out128[120 + n * 2 + j] = static_cast<float>(trit) * d;
        }
    }
}

/* Minimal 64-bit-offset-safe GGUF v3 reader helpers (for SplitGearGgufStreamer) */
struct FileSliceReader {
    FILE* fp{nullptr};
    bool read_exact(void* dst, size_t n) noexcept {
        return std::fread(dst, 1, n, fp) == n;
    }
    bool skip(uint64_t n) noexcept {
        if (n > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        return ts_fseek64(fp, static_cast<int64_t>(n), SEEK_CUR) == 0;
    }
    bool read_u32(uint32_t& v) noexcept { return read_exact(&v, 4); }
    bool read_u64(uint64_t& v) noexcept { return read_exact(&v, 8); }
    bool read_str(std::string& s) {
        uint64_t len = 0;
        if (!read_u64(len) || len > (64u << 20)) return false;
        s.resize(static_cast<size_t>(len));
        return len == 0 || read_exact(&s[0], static_cast<size_t>(len));
    }
    bool skip_gguf_val(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: return skip(1);
            case 2: case 3: return skip(2);
            case 4: case 5: case 6: return skip(4);
            case 10: case 11: case 12: return skip(8);
            case 8: {
                uint64_t len = 0;
                if (!read_u64(len)) return false;
                return skip(len);
            }
            case 9: {
                uint32_t sub = 0;
                uint64_t cnt = 0;
                if (!read_u32(sub) || !read_u64(cnt)) return false;
                if (sub != 8 && sub != 9) {
                    uint64_t esz = 0;
                    if (sub == 0 || sub == 1 || sub == 7) esz = 1;
                    else if (sub == 2 || sub == 3) esz = 2;
                    else if (sub == 4 || sub == 5 || sub == 6) esz = 4;
                    else if (sub == 10 || sub == 11 || sub == 12) esz = 8;
                    else return false;
                    if (cnt > (std::numeric_limits<uint64_t>::max() / esz)) return false;
                    return skip(cnt * esz);
                }
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!skip_gguf_val(sub)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }
};

size_t ggml_type_block_bytes(uint32_t gtype, uint32_t* out_qk) noexcept {
    switch (gtype) {
        case 0:   *out_qk = 1;   return 4;   /* F32 */
        case 1:   *out_qk = 1;   return 2;   /* F16 */
        case 2:   *out_qk = 32;  return 18;  /* Q4_0 */
        case 3:   *out_qk = 32;  return 20;  /* Q4_1 */
        case 6:   *out_qk = 32;  return 22;  /* Q5_0 */
        case 7:   *out_qk = 32;  return 24;  /* Q5_1 */
        case 8:   *out_qk = 32;  return 34;  /* Q8_0 */
        case 9:   *out_qk = 32;  return 36;  /* Q8_1 */
        case 10:  *out_qk = 256; return 84;  /* Q2_K */
        case 11:  *out_qk = 256; return 110; /* Q3_K */
        case 12:  *out_qk = 256; return 144; /* Q4_K */
        case 13:  *out_qk = 256; return 176; /* Q5_K */
        case 14:  *out_qk = 256; return 210; /* Q6_K */
        case 15:  *out_qk = 256; return 292; /* Q8_K */
        case 16:  *out_qk = 256; return 66;  /* IQ2_XXS */
        case 17:  *out_qk = 256; return 74;  /* IQ2_XS */
        case 18:  *out_qk = 256; return 98;  /* IQ3_XXS */
        case 19:  *out_qk = 256; return 50;  /* IQ1_S */
        case 20:  *out_qk = 32;  return 18;  /* IQ4_NL */
        case 21:  *out_qk = 256; return 110; /* IQ3_S */
        case 22:  *out_qk = 256; return 82;  /* IQ2_S */
        case 23:  *out_qk = 256; return 136; /* IQ4_XS */
        case 24:  *out_qk = 1;   return 1;   /* I8 */
        case 25:  *out_qk = 1;   return 2;   /* I16 */
        case 26:  *out_qk = 1;   return 4;   /* I32 */
        case 27:  *out_qk = 1;   return 8;   /* I64 */
        case 28:  *out_qk = 1;   return 8;   /* F64 */
        case 29:  *out_qk = 256; return 56;  /* IQ1_M */
        case 30:  *out_qk = 1;   return 2;   /* BF16 */
        case TS_GGML_TYPE_TQ1_0:     *out_qk = 256; return TS_BLOCK_TQ1_0_BYTES;
        case 35:                     *out_qk = 256; return 66; /* TQ2_0 */
        case 42:                     *out_qk = 64;  return 18; /* Q2_0 */
        case 43:                     *out_qk = 1;   return 1;  /* F8_E4M3 */
        case TS_GGML_TYPE_TS_LM9:    *out_qk = 256; return TS_BLOCK_TS_LM9_BYTES;
        case TS_GGML_TYPE_TS_LM16:   *out_qk = 256; return TS_BLOCK_TS_LM16_BYTES;
        case TS_GGML_TYPE_TS_TP2_0:  *out_qk = 128; return TS_BLOCK_TP2_0_BYTES;
        case TS_GGML_TYPE_TS_PTQ1_0: *out_qk = 128; return TS_BLOCK_PTQ1_0_BYTES;
        case TS_GGML_TYPE_TS_PTQ2_0: *out_qk = 128; return TS_BLOCK_PTQ2_0_BYTES;
        case TS_GGML_TYPE_TS_TQ2_0:  *out_qk = 256; return TS_BLOCK_TS_TQ2_0_BYTES;
        default:  *out_qk = 0;   return 0;
    }
}

} // namespace

/* ==========================================================================
 * C API Shared Helpers
 * ========================================================================== */
extern "C" {

void ts_io_force_preadv2(int enable) {
    g_force_preadv2.store(enable ? 1 : 0, std::memory_order_release);
}

int ts_io_is_preadv2_forced(void) {
    return g_force_preadv2.load(std::memory_order_acquire);
}

void ts_io_force_direct_einval(int enable) {
    g_force_direct_einval.store(enable ? 1 : 0, std::memory_order_release);
}

int ts_io_is_direct_einval_forced(void) {
    return g_force_direct_einval.load(std::memory_order_acquire);
}

void ts_io_set_jitter_ms(uint32_t min_ms, uint32_t max_ms, uint64_t seed) {
    std::lock_guard<std::mutex> lk(g_jitter_mu);
    if (min_ms > max_ms) {
        min_ms = max_ms;
    }
    g_jitter_min_ms    = min_ms;
    g_jitter_rng_state = (seed != 0u) ? seed : 0x9E3779B97F4A7C15ULL;
    g_jitter_max_ms.store(max_ms, std::memory_order_release);
}

void ts_io_set_fault_inject(int64_t fail_after_ops, int err_code) {
    if (fail_after_ops < 0) {
        g_fault_active.store(false, std::memory_order_release);
        g_fault_remaining.store(-1, std::memory_order_release);
        return;
    }
    g_fault_err_code.store((err_code < 0) ? err_code : TS_IO_ERR_IO, std::memory_order_relaxed);
    g_fault_remaining.store(fail_after_ops, std::memory_order_relaxed);
    g_fault_active.store(true, std::memory_order_release);
}

void ts_io_apply_completion_hooks(ts_io_cqe_t* cqe) {
    if (!cqe) return;
    const uint32_t max_ms = g_jitter_max_ms.load(std::memory_order_acquire);
    if (max_ms > 0u) {
        uint32_t delay_ms = 0u;
        {
            std::lock_guard<std::mutex> lk(g_jitter_mu);
            const uint32_t cur_max = g_jitter_max_ms.load(std::memory_order_relaxed);
            if (cur_max > 0u) {
                const uint32_t cur_min = std::min(g_jitter_min_ms, cur_max);
                const uint64_t span = static_cast<uint64_t>(cur_max - cur_min) + 1u;
                delay_ms = cur_min + static_cast<uint32_t>(splitmix64_next(g_jitter_rng_state) % span);
            }
        }
        if (delay_ms > 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
    }

    if (g_fault_active.load(std::memory_order_acquire)) {
        int64_t cur = g_fault_remaining.load(std::memory_order_relaxed);
        while (cur >= 0) {
            if (g_fault_remaining.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
                if (cur == 0) {
                    cqe->status     = g_fault_err_code.load(std::memory_order_relaxed);
                    cqe->bytes_read = 0u;
                }
                break;
            }
        }
    }
}

size_t ts_io_build_chunked_reqs(
    uint64_t     file_offset,
    void*        dst,
    size_t       total_len,
    size_t       chunk_bytes,
    int32_t      slab_index,
    uint64_t     base_user_data,
    ts_io_req_t* out_reqs,
    size_t       max_reqs)
{
    if (!dst || total_len == 0) {
        return 0u;
    }
    constexpr size_t kMaxSingleChunk = 0x7FFF0000u; /* < 2 GiB, multiple of 64 KiB */
    size_t eff_chunk = (chunk_bytes > 0u) ? chunk_bytes : static_cast<size_t>(TS_IO_DEFAULT_CHUNK_BYTES);
    if (eff_chunk > kMaxSingleChunk) {
        eff_chunk = kMaxSingleChunk;
    }

    uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
    size_t off = 0;
    size_t count = 0;
    while (off < total_len) {
        const size_t piece = std::min(eff_chunk, total_len - off);
        if (out_reqs && count < max_reqs) {
            out_reqs[count].file_offset = file_offset + static_cast<uint64_t>(off);
            out_reqs[count].dst         = dst_bytes + off;
            out_reqs[count].length      = static_cast<uint32_t>(piece);
            out_reqs[count].slab_index  = slab_index;
            out_reqs[count].user_data   = base_user_data + static_cast<uint64_t>(count);
        }
        off += piece;
        ++count;
    }
    return count;
}

int ts_io_submit_chunked_async(
    ts_io_ctx_t* ctx,
    uint64_t     file_offset,
    void*        dst,
    size_t       total_len,
    size_t       chunk_bytes,
    uint64_t     base_user_data,
    size_t*      out_submitted)
{
    if (out_submitted) {
        *out_submitted = 0u;
    }
    if (!ctx || (!dst && total_len > 0)) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (total_len == 0) {
        return TS_IO_OK;
    }

    size_t eff_chunk = (chunk_bytes > 0u) ? chunk_bytes : static_cast<size_t>(TS_IO_DEFAULT_CHUNK_BYTES);
    if (ts_io_is_direct(ctx) != 0) {
        const size_t align = std::max<size_t>(4096u, ts_io_align_bytes(ctx));
        eff_chunk = (eff_chunk / align) * align;
        if (eff_chunk == 0u) {
            eff_chunk = align;
        }
    }

    const size_t needed = ts_io_build_chunked_reqs(
        file_offset, dst, total_len, eff_chunk, -1, base_user_data, nullptr, 0);
    if (needed == 0u) {
        return TS_IO_OK;
    }

    std::vector<ts_io_req_t> reqs(needed);
    (void)ts_io_build_chunked_reqs(
        file_offset, dst, total_len, eff_chunk, -1, base_user_data, reqs.data(), reqs.size());

    const int rc = ts_io_submit_async(ctx, reqs.data(), reqs.size());
    if (rc == TS_IO_OK && out_submitted) {
        *out_submitted = reqs.size();
    }
    return rc;
}

int ts_io_read_batch_blocking(
    ts_io_ctx_t*       ctx,
    const ts_io_req_t* reqs,
    size_t             n_reqs,
    size_t             chunk_bytes,
    ts_io_cqe_t*       out_err_cqe)
{
    if (!ctx) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (n_reqs == 0) {
        return TS_IO_OK;
    }
    if (!reqs) {
        return TS_IO_ERR_INVALID_ARG;
    }
    /* Reject if caller already has unrelated in-flight async ops so we never steal foreign CQEs */
    if (ts_io_inflight_count(ctx) > 0) {
        return TS_IO_ERR_QUEUE_FULL;
    }

    size_t eff_chunk = (chunk_bytes > 0u) ? chunk_bytes : static_cast<size_t>(TS_IO_DEFAULT_CHUNK_BYTES);
    if (ts_io_is_direct(ctx) != 0) {
        const size_t align = std::max<size_t>(4096u, ts_io_align_bytes(ctx));
        eff_chunk = (eff_chunk / align) * align;
        if (eff_chunk == 0u) {
            eff_chunk = align;
        }
    }

    std::vector<ts_io_req_t> sub_reqs;
    sub_reqs.reserve(n_reqs * 2u);
    for (size_t i = 0; i < n_reqs; ++i) {
        if (!reqs[i].dst || reqs[i].length == 0) {
            return TS_IO_ERR_INVALID_ARG;
        }
        const size_t n_chunks = ts_io_build_chunked_reqs(
            reqs[i].file_offset, reqs[i].dst, reqs[i].length, eff_chunk,
            reqs[i].slab_index, reqs[i].user_data, nullptr, 0);
        const size_t old_sz = sub_reqs.size();
        sub_reqs.resize(old_sz + n_chunks);
        (void)ts_io_build_chunked_reqs(
            reqs[i].file_offset, reqs[i].dst, reqs[i].length, eff_chunk,
            reqs[i].slab_index, reqs[i].user_data, sub_reqs.data() + old_sz, n_chunks);
        /* Preserve parent user_data on every chunk so out_err_cqe identifies the exact parent request */
        for (size_t k = 0; k < n_chunks; ++k) {
            sub_reqs[old_sz + k].user_data = reqs[i].user_data;
        }
    }

    const size_t qd = std::max<size_t>(1u, static_cast<size_t>(ts_io_queue_depth(ctx)));
    size_t next_idx = 0;
    size_t inflight_ours = 0;
    int first_err = TS_IO_OK;
    ts_io_cqe_t err_cqe{};
    ts_io_cqe_t poll_buf[64];

    auto record_cqe = [&](const ts_io_cqe_t& cqe) {
        if (cqe.status != TS_IO_OK && first_err == TS_IO_OK) {
            first_err = cqe.status;
            err_cqe   = cqe;
        }
    };

    while (next_idx < sub_reqs.size() && first_err == TS_IO_OK) {
        if (inflight_ours > 0) {
            const size_t max_p = std::min<size_t>(64u, inflight_ours);
            const int got = ts_io_poll(ctx, poll_buf, max_p);
            if (got < 0) {
                first_err = got;
                err_cqe   = ts_io_cqe_t{sub_reqs[next_idx].user_data, got, 0u};
                break;
            }
            for (int g = 0; g < got; ++g) {
                record_cqe(poll_buf[g]);
                if (inflight_ours > 0) --inflight_ours;
            }
            if (first_err != TS_IO_OK) {
                break;
            }
        }

        const size_t cur_inflight = ts_io_inflight_count(ctx);
        if (cur_inflight >= qd) {
            ts_io_cqe_t cqe{};
            const int wrc = ts_io_wait_one(ctx, &cqe);
            if (wrc != TS_IO_OK) {
                if (first_err == TS_IO_OK) {
                    first_err = wrc;
                    err_cqe   = ts_io_cqe_t{sub_reqs[next_idx].user_data, wrc, 0u};
                }
                break;
            }
            if (inflight_ours > 0) --inflight_ours;
            record_cqe(cqe);
            continue;
        }

        const size_t avail = qd - cur_inflight;
        const size_t batch = std::min(avail, sub_reqs.size() - next_idx);
        const int src = ts_io_submit_async(ctx, sub_reqs.data() + next_idx, batch);
        if (src == TS_IO_ERR_QUEUE_FULL && ts_io_inflight_count(ctx) > 0) {
            ts_io_cqe_t cqe{};
            const int wrc = ts_io_wait_one(ctx, &cqe);
            if (wrc != TS_IO_OK) {
                if (first_err == TS_IO_OK) {
                    first_err = wrc;
                    err_cqe   = ts_io_cqe_t{sub_reqs[next_idx].user_data, wrc, 0u};
                }
                break;
            }
            if (inflight_ours > 0) --inflight_ours;
            record_cqe(cqe);
            continue;
        }
        if (src != TS_IO_OK) {
            if (first_err == TS_IO_OK) {
                first_err = src;
                err_cqe   = ts_io_cqe_t{sub_reqs[next_idx].user_data, src, 0u};
            }
            break;
        }
        next_idx      += batch;
        inflight_ours += batch;
    }

    /* Always drain all remaining in-flight ops so DMA never touches freed/reused memory */
    while (inflight_ours > 0 && ts_io_inflight_count(ctx) > 0) {
        ts_io_cqe_t cqe{};
        const int wrc = ts_io_wait_one(ctx, &cqe);
        if (wrc != TS_IO_OK) {
            if (first_err == TS_IO_OK) {
                first_err = wrc;
                err_cqe   = ts_io_cqe_t{0u, wrc, 0u};
            }
            break;
        }
        --inflight_ours;
        record_cqe(cqe);
    }

    if (first_err != TS_IO_OK && out_err_cqe) {
        *out_err_cqe = err_cqe;
    }
    return first_err;
}

void* ts_io_alloc_aligned(size_t size, size_t align_bytes) {
    size_t align = (align_bytes >= 4096u && (align_bytes & (align_bytes - 1u)) == 0u)
                       ? align_bytes
                       : TS_SSD_ALIGN;
    size_t sz = (size == 0u) ? align : align_up_sz(size, align);
#if defined(_WIN32)
    return ::_aligned_malloc(sz, align);
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, align, sz) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void ts_io_free_aligned(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

uint32_t ts_crc32c_hw_update(uint32_t crc, const void* data, size_t len) {
    if (!data || len == 0) {
        return crc;
    }
    const uint8_t* p = static_cast<const uint8_t*>(data);

#if defined(__x86_64__) && defined(__SSE4_2__)
    uint64_t c = static_cast<uint32_t>(~crc);

    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        c = _mm_crc32_u8(static_cast<uint32_t>(c), *p++);
        --len;
    }

    while (len >= 3u * kCrcStripe) {
        uint64_t c0 = c;
        uint64_t c1 = 0;
        uint64_t c2 = 0;
        const uint8_t* p0 = p;
        const uint8_t* p1 = p + kCrcStripe;
        const uint8_t* p2 = p + 2u * kCrcStripe;
        for (size_t i = 0; i < kCrcStripe; i += 8) {
            uint64_t v0, v1, v2;
            std::memcpy(&v0, p0 + i, sizeof(v0));
            std::memcpy(&v1, p1 + i, sizeof(v1));
            std::memcpy(&v2, p2 + i, sizeof(v2));
            c0 = _mm_crc32_u64(c0, v0);
            c1 = _mm_crc32_u64(c1, v1);
            c2 = _mm_crc32_u64(c2, v2);
        }
        uint32_t m = crc_shift_1024(static_cast<uint32_t>(c0)) ^ static_cast<uint32_t>(c1);
        c = crc_shift_1024(m) ^ static_cast<uint32_t>(c2);
        p += 3u * kCrcStripe;
        len -= 3u * kCrcStripe;
    }

    while (len >= 8u) {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        c = _mm_crc32_u64(c, v);
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        c = _mm_crc32_u8(static_cast<uint32_t>(c), *p++);
        --len;
    }
    return ~static_cast<uint32_t>(c);

#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    uint32_t c = ~crc;
    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        c = __crc32cb(c, *p++);
        --len;
    }
    while (len >= 3u * kCrcStripe) {
        uint32_t c0 = c;
        uint32_t c1 = 0;
        uint32_t c2 = 0;
        const uint8_t* p0 = p;
        const uint8_t* p1 = p + kCrcStripe;
        const uint8_t* p2 = p + 2u * kCrcStripe;
        for (size_t i = 0; i < kCrcStripe; i += 8) {
            uint64_t v0, v1, v2;
            std::memcpy(&v0, p0 + i, sizeof(v0));
            std::memcpy(&v1, p1 + i, sizeof(v1));
            std::memcpy(&v2, p2 + i, sizeof(v2));
            c0 = __crc32cd(c0, v0);
            c1 = __crc32cd(c1, v1);
            c2 = __crc32cd(c2, v2);
        }
        uint32_t m = crc_shift_1024(c0) ^ c1;
        c = crc_shift_1024(m) ^ c2;
        p += 3u * kCrcStripe;
        len -= 3u * kCrcStripe;
    }
    while (len >= 8u) {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        c = __crc32cd(c, v);
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        c = __crc32cb(c, *p++);
        --len;
    }
    return ~c;

#else
    const auto& tbl = crc_tables().sw_tbl;
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
#endif
}

uint32_t ts_crc32c_hw(const void* data, size_t len) {
    return ts_crc32c_hw_update(0u, data, len);
}

void ts_apple_bracket_16k_slice(
    uint64_t slice_offset,
    uint32_t slice_length,
    uint64_t file_size,
    ts_apple_overread_plan_t* out_plan)
{
    if (!out_plan) return;
    constexpr uint64_t kAlign = 16384u;
    const uint64_t start = slice_offset & ~(kAlign - 1u);
    const uint64_t end_req = slice_offset + slice_length;
    uint64_t end_aligned = align_up_u64(end_req, kAlign);
    if (file_size > 0 && end_aligned > align_up_u64(file_size, kAlign)) {
        end_aligned = align_up_u64(file_size, kAlign);
    }
    out_plan->read_offset  = start;
    out_plan->read_length  = static_cast<uint32_t>(end_aligned - start);
    out_plan->head_skip    = static_cast<uint32_t>(slice_offset - start);
    out_plan->valid_length = slice_length;
}

#if !defined(_WIN32)
int ts_win_query_wddm_vram_budget(uint32_t adapter_index, ts_win_vram_budget_t* out) {
    if (!out) return TS_IO_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    out->adapter_index = adapter_index;
    out->valid = 0;
    return TS_IO_ERR_UNSUPPORTED;
}
#endif

const char* ts_io_backend_name(ts_io_backend_t backend) {
    switch (backend) {
        case TS_IO_BACKEND_AUTO:           return "auto";
        case TS_IO_BACKEND_LINUX_URING:    return "linux-io_uring";
        case TS_IO_BACKEND_POSIX_PREADV2:  return "posix-preadv2";
        case TS_IO_BACKEND_APPLE_MTLIO:    return "apple-mtlio";
        case TS_IO_BACKEND_APPLE_FNOCACHE: return "apple-fnocache";
        case TS_IO_BACKEND_WIN_IOCP:       return "win-iocp";
        default:                           return "unknown";
    }
}

const char* ts_io_strerror(int status) {
    switch (status) {
        case TS_IO_OK:                return "OK";
        case TS_IO_ERR_INVALID_ARG:   return "Invalid argument";
        case TS_IO_ERR_IO:            return "I/O error";
        case TS_IO_ERR_OOM:           return "Out of memory";
        case TS_IO_ERR_UNSUPPORTED:   return "Unsupported operation";
        case TS_IO_ERR_ALIGNMENT:     return "Alignment requirement violated";
        case TS_IO_ERR_QUEUE_FULL:    return "I/O queue full";
        case TS_IO_ERR_BAD_FORMAT:    return "Invalid binary format";
        case TS_IO_ERR_CRC_MISMATCH:  return "CRC32C checksum mismatch";
        case TS_IO_ERR_NOT_FOUND:     return "Entry not found";
        case TS_IO_ERR_BUF_TOO_SMALL: return "Buffer too small";
        case TS_IO_ERR_POOL_EMPTY:    return "Slab pool exhausted";
        case TS_IO_ERR_WOULD_BLOCK:   return "Operation would block";
        case TS_IO_ERR_SHORT_READ:    return "Short read before EOF";
        default:                      return "Unknown error";
    }
}

} // extern "C"

/* ==========================================================================
 * C++17 Systems Engine Implementations
 * ========================================================================== */
namespace tritspeed {

/* --------------------------------------------------------------------------
 * 1. ThreeClassSlabPool (with double-release guard & combined slab export)
 * -------------------------------------------------------------------------- */
ThreeClassSlabPool::~ThreeClassSlabPool() {
    destroy();
}

int ThreeClassSlabPool::init(const Config& cfg) {
    destroy();
    align_bytes_ = (cfg.align_bytes >= 4096u && (cfg.align_bytes & (cfg.align_bytes - 1u)) == 0u)
                       ? cfg.align_bytes
                       : TS_SSD_ALIGN;

    for (size_t c = 0; c < 3; ++c) {
        arenas_[c].total_slots = cfg.slots_per_class[c];
        arenas_[c].slot_stride = align_up_sz(
            std::max<size_t>(cfg.slot_bytes[c], align_bytes_), align_bytes_);
        size_t abytes = 0;
        if (!safe_mul_sz(arenas_[c].total_slots, arenas_[c].slot_stride, &abytes)) {
            destroy();
            return TS_IO_ERR_OOM;
        }
        arenas_[c].arena_bytes = abytes;
        arenas_[c].owns_memory = true;
        if (arenas_[c].arena_bytes > 0) {
            arenas_[c].base = ts_io_alloc_aligned(arenas_[c].arena_bytes, align_bytes_);
            if (!arenas_[c].base) {
                destroy();
                return TS_IO_ERR_OOM;
            }
            arenas_[c].free_stack.resize(arenas_[c].total_slots);
            arenas_[c].in_use.assign(arenas_[c].total_slots, 0u);
            for (size_t i = 0; i < arenas_[c].total_slots; ++i) {
                arenas_[c].free_stack[i] = static_cast<uint32_t>(arenas_[c].total_slots - 1u - i);
            }
        }
    }
    initialized_ = true;
    return TS_IO_OK;
}

int ThreeClassSlabPool::init_external(void* const external_bases[3], const Config& cfg) {
    destroy();
    if (!external_bases) {
        return TS_IO_ERR_INVALID_ARG;
    }
    align_bytes_ = (cfg.align_bytes >= 4096u && (cfg.align_bytes & (cfg.align_bytes - 1u)) == 0u)
                       ? cfg.align_bytes
                       : TS_SSD_ALIGN;

    for (size_t c = 0; c < 3; ++c) {
        arenas_[c].total_slots = cfg.slots_per_class[c];
        arenas_[c].slot_stride = align_up_sz(
            std::max<size_t>(cfg.slot_bytes[c], align_bytes_), align_bytes_);
        size_t abytes = 0;
        if (!safe_mul_sz(arenas_[c].total_slots, arenas_[c].slot_stride, &abytes)) {
            destroy();
            return TS_IO_ERR_OOM;
        }
        arenas_[c].arena_bytes = abytes;
        arenas_[c].owns_memory = false;
        if (arenas_[c].arena_bytes > 0) {
            if (!external_bases[c]) {
                destroy();
                return TS_IO_ERR_INVALID_ARG;
            }
            arenas_[c].base = external_bases[c];
            arenas_[c].free_stack.resize(arenas_[c].total_slots);
            arenas_[c].in_use.assign(arenas_[c].total_slots, 0u);
            for (size_t i = 0; i < arenas_[c].total_slots; ++i) {
                arenas_[c].free_stack[i] = static_cast<uint32_t>(arenas_[c].total_slots - 1u - i);
            }
        }
    }
    initialized_ = true;
    return TS_IO_OK;
}

void ThreeClassSlabPool::destroy() {
    for (size_t c = 0; c < 3; ++c) {
        if (arenas_[c].base) {
            if (arenas_[c].owns_memory) {
                ts_io_free_aligned(arenas_[c].base);
            }
            arenas_[c].base = nullptr;
        }
        arenas_[c].owns_memory = true;
        arenas_[c].slot_stride = 0;
        arenas_[c].total_slots = 0;
        arenas_[c].arena_bytes = 0;
        arenas_[c].free_stack.clear();
        arenas_[c].in_use.clear();
    }
    initialized_ = false;
}

void ThreeClassSlabPool::append_slab_descriptors(std::vector<ts_io_slab_t>& out) const {
    for (size_t c = 0; c < 3; ++c) {
        if (arenas_[c].base && arenas_[c].arena_bytes > 0) {
            out.push_back(ts_io_slab_t{arenas_[c].base, arenas_[c].arena_bytes});
        }
    }
}

int ThreeClassSlabPool::register_with_io(ts_io_ctx_t* ctx) const {
    if (!ctx || !initialized_) return TS_IO_ERR_INVALID_ARG;
    std::vector<ts_io_slab_t> active;
    active.reserve(3);
    append_slab_descriptors(active);
    if (active.empty()) return TS_IO_OK;
    return ts_io_register_slabs(ctx, active.data(), active.size());
}

SlabClass ThreeClassSlabPool::class_for_packing(ts_packing_t packing) noexcept {
    switch (packing) {
        case TS_PACK_TQ1_0:
        case TS_PACK_PTQ1_0:
            return SlabClass::TQ1_0;
        case TS_PACK_TS_LM16:
            return SlabClass::TS_LM16;
        case TS_PACK_TS_LM9:
        default:
            return SlabClass::TS_LM9;
    }
}

SlabClass ThreeClassSlabPool::class_for_bytes(size_t bytes) noexcept {
    if (bytes <= align_up_sz(TS_SLAB_CLASS_TQ1_0_BYTES, TS_SSD_ALIGN)) {
        return SlabClass::TQ1_0;
    }
    if (bytes <= align_up_sz(TS_SLAB_CLASS_LM9_BYTES, TS_SSD_ALIGN)) {
        return SlabClass::TS_LM9;
    }
    return SlabClass::TS_LM16;
}

SlabHandle ThreeClassSlabPool::acquire(SlabClass cls) {
    const size_t c = static_cast<size_t>(cls);
    if (!initialized_ || c >= 3 || arenas_[c].free_stack.empty()) {
        return SlabHandle{};
    }
    const uint32_t slot = arenas_[c].free_stack.back();
    arenas_[c].free_stack.pop_back();
    arenas_[c].in_use[slot] = 1u;

    int32_t sidx = 0;
    for (size_t k = 0; k < c; ++k) {
        if (arenas_[k].base && arenas_[k].arena_bytes > 0) ++sidx;
    }

    SlabHandle h{};
    h.cls        = cls;
    h.slab_index = sidx;
    h.slot_index = slot;
    h.ptr        = static_cast<uint8_t*>(arenas_[c].base) + static_cast<size_t>(slot) * arenas_[c].slot_stride;
    h.capacity   = arenas_[c].slot_stride;
    return h;
}

void ThreeClassSlabPool::release(const SlabHandle& h) {
    const size_t c = static_cast<size_t>(h.cls);
    if (!initialized_ || c >= 3 || !h.ptr) return;
    /* P2-1: Double-release & bounds guard */
    if (h.slot_index >= arenas_[c].total_slots || arenas_[c].in_use[h.slot_index] == 0u) {
        return;
    }
    arenas_[c].in_use[h.slot_index] = 0u;
    arenas_[c].free_stack.push_back(h.slot_index);
}

size_t ThreeClassSlabPool::slot_capacity(SlabClass cls) const noexcept {
    const size_t c = static_cast<size_t>(cls);
    return (c < 3) ? arenas_[c].slot_stride : 0u;
}

size_t ThreeClassSlabPool::total_slots(SlabClass cls) const noexcept {
    const size_t c = static_cast<size_t>(cls);
    return (c < 3) ? arenas_[c].total_slots : 0u;
}

size_t ThreeClassSlabPool::free_slots(SlabClass cls) const noexcept {
    const size_t c = static_cast<size_t>(cls);
    return (c < 3) ? arenas_[c].free_stack.size() : 0u;
}

size_t ThreeClassSlabPool::total_bytes() const noexcept {
    return arenas_[0].arena_bytes + arenas_[1].arena_bytes + arenas_[2].arena_bytes;
}

size_t ThreeClassSlabPool::allocated_bytes() const noexcept {
    size_t used = 0;
    for (size_t c = 0; c < 3; ++c) {
        used += (arenas_[c].total_slots - arenas_[c].free_stack.size()) * arenas_[c].slot_stride;
    }
    return used;
}

/* --------------------------------------------------------------------------
 * 2. GlobalS3FifoExpertCache (O(1) Flat Index + Static Pin + S3-FIFO + Ghost Tombstone)
 * -------------------------------------------------------------------------- */
int GlobalS3FifoExpertCache::init(const S3FifoConfig& cfg) {
    if (cfg.n_layers == 0 || cfg.experts_per_layer == 0 || cfg.total_dynamic_slots < 2) {
        return TS_IO_ERR_INVALID_ARG;
    }
    cfg_ = cfg;
    const size_t total_keys = static_cast<size_t>(cfg.n_layers) * cfg.experts_per_layer;

    small_cap_ = std::max<uint32_t>(1u, static_cast<uint32_t>(std::round(cfg.total_dynamic_slots * cfg.small_ratio)));
    if (small_cap_ >= cfg.total_dynamic_slots) {
        small_cap_ = cfg.total_dynamic_slots - 1u;
    }
    main_cap_  = cfg.total_dynamic_slots - small_cap_;
    ghost_cap_ = (cfg.ghost_capacity > 0u) ? cfg.ghost_capacity : cfg.total_dynamic_slots;

    flat_to_node_.assign(total_keys, -1);
    pinned_flags_.assign(total_keys, 0);
    pinned_tags_.assign(total_keys, 0);
    nodes_.resize(cfg.total_dynamic_slots);
    free_nodes_.resize(cfg.total_dynamic_slots);
    for (uint32_t i = 0; i < cfg.total_dynamic_slots; ++i) {
        free_nodes_[i] = static_cast<int32_t>(cfg.total_dynamic_slots - 1u - i);
    }

    small_q_ = {};
    main_q_  = {};
    pinned_count_ = 0;
    small_count_  = 0;
    main_count_   = 0;
    locked_count_ = 0;

    ghost_ring_.assign(ghost_cap_, UINT32_MAX);
    ghost_slot_of_.assign(total_keys, -1);
    ghost_head_  = 0;
    ghost_count_ = 0;
    stats_       = {};
    return TS_IO_OK;
}

int GlobalS3FifoExpertCache::pin_static(uint32_t layer, uint32_t expert, uint64_t payload_tag) {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) {
        return TS_IO_ERR_INVALID_ARG;
    }
    const uint32_t fid = flat_id_of(layer, expert);
    if (!pinned_flags_[fid]) {
        const int32_t nidx = flat_to_node_[fid];
        if (nidx >= 0) {
            if (nodes_[nidx].lock_count > 0 && locked_count_ > 0) {
                --locked_count_;
            }
            nodes_[nidx].lock_count  = 0;
            nodes_[nidx].io_inflight = 0;
            if (nodes_[nidx].loc == QueueLoc::SMALL) {
                fifo_remove(small_q_, nidx);
                --small_count_;
            } else if (nodes_[nidx].loc == QueueLoc::MAIN) {
                fifo_remove(main_q_, nidx);
                --main_count_;
            }
            nodes_[nidx].loc = QueueLoc::NONE;
            flat_to_node_[fid] = -1;
            free_nodes_.push_back(nidx);
        }
        (void)ghost_consume(fid);
        pinned_flags_[fid] = 1;
        ++pinned_count_;
    }
    pinned_tags_[fid] = payload_tag;
    return TS_IO_OK;
}

bool GlobalS3FifoExpertCache::is_pinned(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return false;
    return pinned_flags_[flat_id_of(layer, expert)] != 0;
}

bool GlobalS3FifoExpertCache::lock_slot(uint32_t layer, uint32_t expert) noexcept {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return false;
    const uint32_t fid = flat_id_of(layer, expert);
    if (pinned_flags_[fid] != 0) {
        return true; /* Static pins are inherently non-evictable */
    }
    const int32_t nidx = flat_to_node_[fid];
    if (nidx < 0) return false;
    Node& nd = nodes_[nidx];
    if (nd.lock_count == 0) {
        ++locked_count_;
    }
    ++nd.lock_count;
    return true;
}

bool GlobalS3FifoExpertCache::unlock_slot(uint32_t layer, uint32_t expert) noexcept {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return false;
    const uint32_t fid = flat_id_of(layer, expert);
    if (pinned_flags_[fid] != 0) {
        return true;
    }
    const int32_t nidx = flat_to_node_[fid];
    if (nidx < 0) return false;
    Node& nd = nodes_[nidx];
    if (nd.lock_count == 0) return false;
    --nd.lock_count;
    if (nd.lock_count == 0 && locked_count_ > 0) {
        --locked_count_;
    }
    return true;
}

bool GlobalS3FifoExpertCache::set_inflight(uint32_t layer, uint32_t expert, bool inflight) noexcept {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return false;
    const uint32_t fid = flat_id_of(layer, expert);
    const int32_t nidx = flat_to_node_[fid];
    if (nidx < 0) return false;
    Node& nd = nodes_[nidx];
    if (inflight) {
        ++nd.io_inflight;
        return true;
    }
    if (nd.io_inflight == 0) return false;
    --nd.io_inflight;
    return true;
}

bool GlobalS3FifoExpertCache::is_inflight(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return false;
    const int32_t nidx = flat_to_node_[flat_id_of(layer, expert)];
    return (nidx >= 0) && (nodes_[nidx].io_inflight > 0);
}

bool GlobalS3FifoExpertCache::warm_insert_main(
    uint32_t layer,
    uint32_t expert,
    uint8_t  gear_class,
    uint32_t slot_id,
    uint8_t  init_freq)
{
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return false;
    const uint32_t fid = flat_id_of(layer, expert);
    if (pinned_flags_[fid] != 0 || flat_to_node_[fid] >= 0) {
        return false;
    }
    if (free_nodes_.empty()) {
        return false;
    }
    (void)ghost_consume(fid);

    const int32_t idx = free_nodes_.back();
    free_nodes_.pop_back();
    Node& nd = nodes_[idx];
    nd.flat_id     = fid;
    nd.payload_tag = (static_cast<uint64_t>(gear_class) << 32) | static_cast<uint64_t>(slot_id);
    nd.freq        = std::min<uint8_t>(init_freq, cfg_.max_freq);
    nd.lock_count  = 0;
    nd.io_inflight = 0;
    flat_to_node_[fid] = idx;

    fifo_push_back(main_q_, idx, QueueLoc::MAIN);
    ++main_count_;
    return true;
}

void GlobalS3FifoExpertCache::decay_frequencies() noexcept {
    for (int32_t idx = main_q_.head; idx >= 0; idx = nodes_[idx].next) {
        nodes_[idx].freq >>= 1;
    }
    for (int32_t idx = small_q_.head; idx >= 0; idx = nodes_[idx].next) {
        nodes_[idx].freq >>= 1;
    }
}

bool GlobalS3FifoExpertCache::contains(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return false;
    const uint32_t fid = flat_id_of(layer, expert);
    return pinned_flags_[fid] != 0 || flat_to_node_[fid] >= 0;
}

bool GlobalS3FifoExpertCache::lookup(uint32_t layer, uint32_t expert, uint64_t* out_payload_tag) noexcept {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return false;
    ++stats_.lookups;
    const uint32_t fid = flat_id_of(layer, expert);
    if (pinned_flags_[fid]) {
        ++stats_.pinned_hits;
        if (out_payload_tag) *out_payload_tag = pinned_tags_[fid];
        return true;
    }
    const int32_t nidx = flat_to_node_[fid];
    if (nidx >= 0) {
        ++stats_.s3_hits;
        Node& nd = nodes_[nidx];
        if (nd.freq < cfg_.max_freq) {
            ++nd.freq;
        }
        if (out_payload_tag) *out_payload_tag = nd.payload_tag;
        return true;
    }
    ++stats_.misses;
    return false;
}

void GlobalS3FifoExpertCache::fifo_push_back(IntrusiveFifo& q, int32_t idx, QueueLoc loc) noexcept {
    Node& nd = nodes_[idx];
    nd.loc  = loc;
    nd.prev = q.tail;
    nd.next = -1;
    if (q.tail >= 0) {
        nodes_[q.tail].next = idx;
    } else {
        q.head = idx;
    }
    q.tail = idx;
    ++q.count;
}

int32_t GlobalS3FifoExpertCache::fifo_pop_front(IntrusiveFifo& q) noexcept {
    if (q.head < 0) return -1;
    const int32_t idx = q.head;
    Node& nd = nodes_[idx];
    q.head = nd.next;
    if (q.head >= 0) {
        nodes_[q.head].prev = -1;
    } else {
        q.tail = -1;
    }
    nd.prev = -1;
    nd.next = -1;
    nd.loc  = QueueLoc::NONE;
    --q.count;
    return idx;
}

void GlobalS3FifoExpertCache::fifo_remove(IntrusiveFifo& q, int32_t idx) noexcept {
    Node& nd = nodes_[idx];
    if (nd.prev >= 0) nodes_[nd.prev].next = nd.next;
    else q.head = nd.next;
    if (nd.next >= 0) nodes_[nd.next].prev = nd.prev;
    else q.tail = nd.prev;
    nd.prev = -1;
    nd.next = -1;
    nd.loc  = QueueLoc::NONE;
    --q.count;
}

/* P1-1: O(1) Ghost Queue with exact Tombstoning on consume! */
void GlobalS3FifoExpertCache::ghost_insert(uint32_t flat_id) noexcept {
    if (ghost_cap_ == 0 || flat_id >= ghost_slot_of_.size()) return;
    if (ghost_slot_of_[flat_id] >= 0) return;

    uint32_t pos = 0;
    if (ghost_count_ >= ghost_cap_) {
        pos = ghost_head_;
        const uint32_t victim = ghost_ring_[pos];
        if (victim != UINT32_MAX && victim < ghost_slot_of_.size()) {
            /* Only clear if the victim still points to this exact slot */
            if (ghost_slot_of_[victim] == static_cast<int32_t>(pos)) {
                ghost_slot_of_[victim] = -1;
            }
        }
        ghost_head_ = (ghost_head_ + 1u) % ghost_cap_;
    } else {
        pos = (ghost_head_ + ghost_count_) % ghost_cap_;
        ++ghost_count_;
    }
    ghost_ring_[pos] = flat_id;
    ghost_slot_of_[flat_id] = static_cast<int32_t>(pos);
}

bool GlobalS3FifoExpertCache::ghost_consume(uint32_t flat_id) noexcept {
    if (flat_id >= ghost_slot_of_.size()) return false;
    const int32_t slot = ghost_slot_of_[flat_id];
    if (slot < 0) return false;
    /* Tombstone consumed ring slot so a future re-insertion is NEVER prematurely evicted! */
    ghost_ring_[static_cast<size_t>(slot)] = UINT32_MAX;
    ghost_slot_of_[flat_id] = -1;
    return true;
}

bool GlobalS3FifoExpertCache::evict_from_main(S3FifoInsertResult& res) noexcept {
    if (main_q_.count == 0) return false;
    const uint32_t max_passes = static_cast<uint32_t>(cfg_.max_freq) + 2u;
    for (uint32_t pass = 0; pass < max_passes && main_q_.count > 0; ++pass) {
        const uint32_t pass_len = main_q_.count;
        uint32_t evictable_seen = 0;
        for (uint32_t step = 0; step < pass_len && main_q_.count > 0; ++step) {
            const int32_t idx = fifo_pop_front(main_q_);
            --main_count_;
            Node& nd = nodes_[idx];
            if (!is_evictable(nd)) {
                /* NEVER evict pinned, locked, or DMA-inflight slots; preserve freq & rotate */
                fifo_push_back(main_q_, idx, QueueLoc::MAIN);
                ++main_count_;
                continue;
            }
            ++evictable_seen;
            if (nd.freq > 0) {
                --nd.freq;
                fifo_push_back(main_q_, idx, QueueLoc::MAIN);
                ++main_count_;
            } else {
                flat_to_node_[nd.flat_id] = -1;
                res.evicted         = true;
                res.evicted_layer   = nd.flat_id / cfg_.experts_per_layer;
                res.evicted_expert  = nd.flat_id % cfg_.experts_per_layer;
                res.evicted_payload = nd.payload_tag;
                ++stats_.evictions;
                free_nodes_.push_back(idx);
                return true;
            }
        }
        if (evictable_seen == 0) {
            /* Every node in main_q_ is locked or io_inflight; bail out cleanly */
            return false;
        }
    }
    return false;
}

bool GlobalS3FifoExpertCache::evict_from_small(S3FifoInsertResult& res) noexcept {
    const uint32_t max_scans = small_q_.count;
    for (uint32_t step = 0; step < max_scans && small_q_.count > 0; ++step) {
        const int32_t idx = fifo_pop_front(small_q_);
        --small_count_;
        Node& nd = nodes_[idx];
        if (!is_evictable(nd)) {
            /* NEVER evict pinned, locked, or DMA-inflight slots; rotate back */
            fifo_push_back(small_q_, idx, QueueLoc::SMALL);
            ++small_count_;
            continue;
        }
        if (nd.freq > 0) {
            nd.freq = 0;
            if (main_count_ >= main_cap_) {
                const bool evicted_m = evict_from_main(res);
                fifo_push_back(main_q_, idx, QueueLoc::MAIN);
                ++main_count_;
                if (evicted_m) return true;
            } else {
                fifo_push_back(main_q_, idx, QueueLoc::MAIN);
                ++main_count_;
            }
        } else {
            flat_to_node_[nd.flat_id] = -1;
            ghost_insert(nd.flat_id);
            res.evicted         = true;
            res.evicted_layer   = nd.flat_id / cfg_.experts_per_layer;
            res.evicted_expert  = nd.flat_id % cfg_.experts_per_layer;
            res.evicted_payload = nd.payload_tag;
            ++stats_.evictions;
            free_nodes_.push_back(idx);
            return true;
        }
    }
    return evict_from_main(res);
}

bool GlobalS3FifoExpertCache::evict_one(S3FifoInsertResult& res) noexcept {
    if (small_count_ >= small_cap_ && small_q_.count > 0) {
        return evict_from_small(res);
    }
    if (main_q_.count > 0 && evict_from_main(res)) {
        return true;
    }
    if (small_q_.count > 0) {
        return evict_from_small(res);
    }
    return false;
}

S3FifoInsertResult GlobalS3FifoExpertCache::insert(uint32_t layer, uint32_t expert, uint64_t payload_tag) {
    S3FifoInsertResult res{};
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return res;
    const uint32_t fid = flat_id_of(layer, expert);
    if (pinned_flags_[fid] || flat_to_node_[fid] >= 0) {
        return res;
    }

    const bool was_in_ghost = (fid < ghost_slot_of_.size() && ghost_slot_of_[fid] >= 0);

    if (free_nodes_.empty()) {
        if (was_in_ghost && main_count_ >= main_cap_) {
            if (!evict_from_main(res)) {
                (void)evict_from_small(res);
            }
        } else {
            (void)evict_one(res);
        }
    }
    if (free_nodes_.empty()) {
        return res;
    }

    if (was_in_ghost) {
        (void)ghost_consume(fid);
        ++stats_.ghost_hits;
        res.promoted_via_ghost = true;
    }

    const int32_t idx = free_nodes_.back();
    free_nodes_.pop_back();
    Node& nd = nodes_[idx];
    nd.flat_id     = fid;
    nd.payload_tag = payload_tag;
    nd.freq        = 0;
    nd.lock_count  = 0;
    nd.io_inflight = 0;
    flat_to_node_[fid] = idx;

    if (was_in_ghost) {
        fifo_push_back(main_q_, idx, QueueLoc::MAIN);
        ++main_count_;
    } else {
        fifo_push_back(small_q_, idx, QueueLoc::SMALL);
        ++small_count_;
    }
    res.inserted = true;
    return res;
}

void GlobalS3FifoExpertCache::touch_bypass(uint32_t layer, uint32_t expert) noexcept {
    if (layer >= cfg_.n_layers || expert >= cfg_.experts_per_layer) return;
    ++stats_.bypass_touches;
    const uint32_t fid = flat_id_of(layer, expert);
    if (pinned_flags_[fid]) return;
    const int32_t nidx = flat_to_node_[fid];
    if (nidx >= 0) {
        if (nodes_[nidx].freq < cfg_.max_freq) {
            ++nodes_[nidx].freq;
        }
    } else {
        ghost_insert(fid);
    }
}

/* --------------------------------------------------------------------------
 * 3A. SplitGearGgufStreamer (2-SQE Direct-NVMe GGUF v3 Expert Reader)
 * -------------------------------------------------------------------------- */
SplitGearGgufStreamer::~SplitGearGgufStreamer() {
    close();
}

int SplitGearGgufStreamer::open(const char* gguf_path, const ts_io_open_opts_t* io_opts) {
    close();
    if (!gguf_path || gguf_path[0] == '\0') return TS_IO_ERR_INVALID_ARG;

    FILE* fp = std::fopen(gguf_path, "rb");
    if (!fp) return TS_IO_ERR_IO;

    /* P0-5: 64-bit file size check */
    if (ts_fseek64(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return TS_IO_ERR_IO;
    }
    const int64_t fsz64 = ts_ftell64(fp);
    if (fsz64 < 24) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }
    const uint64_t file_size = static_cast<uint64_t>(fsz64);
    if (ts_fseek64(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return TS_IO_ERR_IO;
    }

    FileSliceReader rd{fp};
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd.read_u32(magic) || !rd.read_u32(version) ||
        !rd.read_u64(n_tensors) || !rd.read_u64(n_kv) ||
        magic != 0x46554747u || version != 3u) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }

    uint32_t align = 32u;
    uint32_t kv_layers = 0;
    uint32_t kv_experts = 0;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!rd.read_str(key) || !rd.read_u32(vtype)) {
            std::fclose(fp);
            return TS_IO_ERR_BAD_FORMAT;
        }
        if (key == "general.alignment" && vtype == 4u) {
            if (!rd.read_u32(align)) { std::fclose(fp); return TS_IO_ERR_BAD_FORMAT; }
        } else if (key == "qwen4exp.block_count" && vtype == 4u) {
            if (!rd.read_u32(kv_layers)) { std::fclose(fp); return TS_IO_ERR_BAD_FORMAT; }
        } else if (key == "qwen4exp.expert_count" && vtype == 4u) {
            if (!rd.read_u32(kv_experts)) { std::fclose(fp); return TS_IO_ERR_BAD_FORMAT; }
        } else {
            if (!rd.skip_gguf_val(vtype)) {
                std::fclose(fp);
                return TS_IO_ERR_BAD_FORMAT;
            }
        }
    }

    if (align == 0 || (align & (align - 1u)) != 0u) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }

    struct TensorMeta {
        std::string name;
        std::vector<uint64_t> dims; /* GGML inner-first */
        uint32_t ggml_type{0};
        uint64_t rel_offset{0};
        uint64_t nbytes{0};
    };

    std::unordered_map<std::string, TensorMeta> tensors;
    tensors.reserve(static_cast<size_t>(n_tensors) * 2u);
    uint32_t max_layer_seen = 0;
    uint32_t detected_experts = kv_experts;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorMeta tm{};
        uint32_t n_dims = 0;
        if (!rd.read_str(tm.name) || !rd.read_u32(n_dims) || n_dims == 0 || n_dims > 8) {
            std::fclose(fp);
            return TS_IO_ERR_BAD_FORMAT;
        }
        tm.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!rd.read_u64(tm.dims[d])) { std::fclose(fp); return TS_IO_ERR_BAD_FORMAT; }
        }
        if (!rd.read_u32(tm.ggml_type) || !rd.read_u64(tm.rel_offset)) {
            std::fclose(fp);
            return TS_IO_ERR_BAD_FORMAT;
        }
        uint32_t qk = 0;
        const size_t bsz = ggml_type_block_bytes(tm.ggml_type, &qk);
        if (qk > 0 && tm.dims[0] % qk == 0) {
            uint64_t rows = 1;
            for (uint32_t d = 1; d < n_dims; ++d) rows *= tm.dims[d];
            tm.nbytes = rows * (tm.dims[0] / qk) * bsz;
        }

        if (tm.name.rfind("blk.", 0) == 0 && tm.name.find(".ffn_exp_map") != std::string::npos) {
            uint32_t li = static_cast<uint32_t>(std::strtoul(tm.name.c_str() + 4, nullptr, 10));
            if (li + 1 > max_layer_seen) max_layer_seen = li + 1;
            if (detected_experts == 0 && !tm.dims.empty()) {
                detected_experts = static_cast<uint32_t>(tm.dims[0]);
            }
        }
        tensors.emplace(tm.name, std::move(tm));
    }

    const int64_t tell_pos = ts_ftell64(fp);
    if (tell_pos < 0) {
        std::fclose(fp);
        return TS_IO_ERR_IO;
    }
    const uint64_t data_start = align_up_u64(static_cast<uint64_t>(tell_pos), align);
    if (data_start > file_size) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }

    n_layers_          = std::max(kv_layers, max_layer_seen);
    experts_per_layer_ = detected_experts;
    gguf_alignment_    = align;

    if (n_layers_ == 0 || experts_per_layer_ == 0) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }

    flat_index_.assign(static_cast<size_t>(n_layers_) * experts_per_layer_, SplitGearExpertSlice{});

    static const char* kGearSuffix[3] = { "tq1_0", "lm9", "lm16" };
    static const ts_packing_t kGearPacking[3] = { TS_PACK_TQ1_0, TS_PACK_TS_LM9, TS_PACK_TS_LM16 };

    for (uint32_t li = 0; li < n_layers_; ++li) {
        const std::string map_name = "blk." + std::to_string(li) + ".ffn_exp_map";
        auto it_map = tensors.find(map_name);
        if (it_map == tensors.end()) continue;

        const TensorMeta& map_tm = it_map->second;
        /* P1-5: Strictly validate ffn_exp_map ggml_type == I16 (25) and file bounds! */
        if (map_tm.ggml_type != 25u || map_tm.dims.empty() || map_tm.dims[0] < experts_per_layer_) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
        const uint64_t map_off = data_start + map_tm.rel_offset;
        if (map_off + static_cast<uint64_t>(experts_per_layer_) * sizeof(int16_t) > file_size) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }

        std::vector<int16_t> exp_map_row0(experts_per_layer_);
        if (ts_fseek64(fp, static_cast<int64_t>(map_off), SEEK_SET) != 0 ||
            std::fread(exp_map_row0.data(), sizeof(int16_t), experts_per_layer_, fp) != experts_per_layer_) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_IO;
        }

        const TensorMeta* gu_meta[3]{nullptr, nullptr, nullptr};
        const TensorMeta* dn_meta[3]{nullptr, nullptr, nullptr};
        uint64_t ne_gear[3]{0, 0, 0};
        uint32_t gu_slice_bytes[3]{0, 0, 0};
        uint32_t dn_slice_bytes[3]{0, 0, 0};

        for (int g = 0; g < 3; ++g) {
            auto it_gu = tensors.find("blk." + std::to_string(li) + ".ffn_gate_up_exps." + kGearSuffix[g]);
            auto it_dn = tensors.find("blk." + std::to_string(li) + ".ffn_down_exps." + kGearSuffix[g]);
            if (it_gu != tensors.end() && it_dn != tensors.end()) {
                gu_meta[g] = &it_gu->second;
                dn_meta[g] = &it_dn->second;
                const uint64_t ne_gu = gu_meta[g]->dims.back();
                const uint64_t ne_dn = dn_meta[g]->dims.back();
                if (ne_gu == 0 || ne_dn == 0 || ne_gu != ne_dn) {
                    std::fclose(fp);
                    close();
                    return TS_IO_ERR_BAD_FORMAT;
                }
                const uint64_t gsb = gu_meta[g]->nbytes / ne_gu;
                const uint64_t dsb = dn_meta[g]->nbytes / ne_dn;
                if (gsb == 0 || dsb == 0 || gsb > UINT32_MAX || dsb > UINT32_MAX ||
                    gsb + dsb > UINT32_MAX) {
                    std::fclose(fp);
                    close();
                    return TS_IO_ERR_BAD_FORMAT;
                }
                ne_gear[g]        = ne_gu;
                gu_slice_bytes[g] = static_cast<uint32_t>(gsb);
                dn_slice_bytes[g] = static_cast<uint32_t>(dsb);
            }
        }

        for (uint32_t e = 0; e < experts_per_layer_; ++e) {
            const int16_t code = exp_map_row0[e];
            if (code < 0) continue;
            const uint32_t gid     = static_cast<uint32_t>((code >> 12) & 0x7);
            const uint32_t local_i = static_cast<uint32_t>(code & 0x0FFF);
            /* P1-5: Validate gid, local_i, and exact slice file bounds */
            if (gid >= 3 || !gu_meta[gid] || !dn_meta[gid] || local_i >= ne_gear[gid]) {
                std::fclose(fp);
                close();
                return TS_IO_ERR_BAD_FORMAT;
            }
            const uint64_t gu_off = data_start + gu_meta[gid]->rel_offset +
                                    static_cast<uint64_t>(local_i) * gu_slice_bytes[gid];
            const uint64_t dn_off = data_start + dn_meta[gid]->rel_offset +
                                    static_cast<uint64_t>(local_i) * dn_slice_bytes[gid];
            if (gu_off + gu_slice_bytes[gid] > file_size ||
                dn_off + dn_slice_bytes[gid] > file_size) {
                std::fclose(fp);
                close();
                return TS_IO_ERR_BAD_FORMAT;
            }

            SplitGearExpertSlice& sl = flat_index_[static_cast<size_t>(li) * experts_per_layer_ + e];
            sl.layer_id       = li;
            sl.expert_id      = e;
            sl.packing        = kGearPacking[gid];
            sl.gate_up_offset = gu_off;
            sl.gate_up_bytes  = gu_slice_bytes[gid];
            sl.down_offset    = dn_off;
            sl.down_bytes     = dn_slice_bytes[gid];
            sl.total_bytes    = sl.gate_up_bytes + sl.down_bytes;
            sl.valid          = true;
        }
    }

    std::fclose(fp);

    io_ = ts_io_open(gguf_path, io_opts);
    if (!io_) {
        close();
        return TS_IO_ERR_IO;
    }
    return TS_IO_OK;
}

void SplitGearGgufStreamer::close() {
    if (io_) {
        ts_io_close(io_);
        io_ = nullptr;
    }
    flat_index_.clear();
    n_layers_ = 0;
    experts_per_layer_ = 0;
}

int SplitGearGgufStreamer::register_slab_pool(const ThreeClassSlabPool& pool) {
    return io_ ? pool.register_with_io(io_) : TS_IO_ERR_INVALID_ARG;
}

const SplitGearExpertSlice* SplitGearGgufStreamer::lookup(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= n_layers_ || expert >= experts_per_layer_) return nullptr;
    const auto& sl = flat_index_[static_cast<size_t>(layer) * experts_per_layer_ + expert];
    return sl.valid ? &sl : nullptr;
}

int SplitGearGgufStreamer::submit_expert_2sqe(
    uint32_t layer,
    uint32_t expert,
    const SlabHandle& dst_slot,
    uint64_t user_tag_base)
{
    if (!io_ || !dst_slot.valid()) return TS_IO_ERR_INVALID_ARG;
    const SplitGearExpertSlice* sl = lookup(layer, expert);
    if (!sl) return TS_IO_ERR_NOT_FOUND;

    const size_t io_a = ts_io_align_bytes(io_);
    const size_t gu_aligned = align_up_sz(sl->gate_up_bytes, io_a);
    const size_t dn_aligned = align_up_sz(sl->down_bytes, io_a);
    if (gu_aligned + dn_aligned > dst_slot.capacity) {
        return TS_IO_ERR_BUF_TOO_SMALL;
    }

    uint8_t* base = static_cast<uint8_t*>(dst_slot.ptr);
    ts_io_req_t reqs[2]{};
    reqs[0].file_offset = sl->gate_up_offset;
    reqs[0].dst         = base;
    reqs[0].length      = sl->gate_up_bytes;
    reqs[0].slab_index  = dst_slot.slab_index;
    reqs[0].user_data   = (user_tag_base << 1) | 0u;

    reqs[1].file_offset = sl->down_offset;
    reqs[1].dst         = base + gu_aligned;
    reqs[1].length      = sl->down_bytes;
    reqs[1].slab_index  = dst_slot.slab_index;
    reqs[1].user_data   = (user_tag_base << 1) | 1u;

    return ts_io_submit_async(io_, reqs, 2);
}

int SplitGearGgufStreamer::read_expert_sync(uint32_t layer, uint32_t expert, const SlabHandle& dst_slot) {
    const SplitGearExpertSlice* sl = lookup(layer, expert);
    if (!sl) return TS_IO_ERR_NOT_FOUND;
    int rc = submit_expert_2sqe(layer, expert, dst_slot, 1u);
    if (rc != TS_IO_OK) return rc;
    ts_io_cqe_t cqes[2]{};
    size_t got = 0;
    rc = ts_io_wait_all(io_, cqes, 2, &got);
    if (rc != TS_IO_OK) return rc;
    if (got != 2) return TS_IO_ERR_IO;
    /* P0-2: Verify exact bytes_read on both gate_up and down SQEs! */
    for (size_t i = 0; i < 2; ++i) {
        const uint32_t want = ((cqes[i].user_data & 1u) == 0u) ? sl->gate_up_bytes : sl->down_bytes;
        if (cqes[i].bytes_read < want) return TS_IO_ERR_SHORT_READ;
    }
    return TS_IO_OK;
}

/* --------------------------------------------------------------------------
 * 3B. TsesV2Reader (1-SQE Direct-NVMe .tses v2 + O(1) Flat Index + HOBBIT)
 * -------------------------------------------------------------------------- */
TsesV2Reader::~TsesV2Reader() {
    close();
}

int TsesV2Reader::open(const char* tses_path, const ts_io_open_opts_t* io_opts) {
    close();
    if (!tses_path || tses_path[0] == '\0') return TS_IO_ERR_INVALID_ARG;

    io_ = ts_io_open(tses_path, io_opts);
    if (!io_) return TS_IO_ERR_IO;

    const uint64_t fsize = ts_io_file_size(io_);
    if (fsize < TS_SSD_ALIGN_V1) {
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }

    const uint32_t io_a = ts_io_align_bytes(io_);
    const size_t hdr_read_len = std::max<size_t>(io_a, TS_SSD_ALIGN_V1);
    if (hdr_read_len > UINT32_MAX) {
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }
    void* hdr_buf = ts_io_alloc_aligned(hdr_read_len, std::max<size_t>(io_a, TS_SSD_ALIGN));
    if (!hdr_buf) {
        close();
        return TS_IO_ERR_OOM;
    }

    ts_io_req_t hreq{0, hdr_buf, static_cast<uint32_t>(hdr_read_len), -1, 0};
    ts_io_cqe_t hcqe{};
    size_t hgot = 0;
    int rc = ts_io_submit_async(io_, &hreq, 1);
    if (rc == TS_IO_OK) {
        rc = ts_io_wait_all(io_, &hcqe, 1, &hgot);
    }
    if (rc != TS_IO_OK || hgot != 1 || hcqe.bytes_read < sizeof(header_)) {
        ts_io_free_aligned(hdr_buf);
        close();
        return (rc != TS_IO_OK) ? rc : TS_IO_ERR_SHORT_READ;
    }

    std::memcpy(&header_, hdr_buf, sizeof(header_));
    ts_io_free_aligned(hdr_buf);

    const uint64_t align = static_cast<uint64_t>(header_.align_bytes);
    if (header_.magic != TS_SSD_STORE_MAGIC_V2 ||
        header_.version != TS_SSD_FORMAT_VER ||
        align < TS_SSD_ALIGN_V1 ||
        (align & (align - 1u)) != 0u ||
        header_.header_bytes != align ||
        fsize < align ||
        (header_.index_offset % align) != 0 ||
        (header_.data_offset % align) != 0 ||
        header_.index_bytes != static_cast<uint64_t>(header_.total_experts) * sizeof(ts_ssd_index_entry_t) ||
        header_.index_offset + header_.index_bytes > header_.data_offset ||
        header_.data_offset > fsize) {
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }

    const uint32_t hdr_crc = ts_crc32c_hw(&header_, offsetof(ts_ssd_store_header_t, header_crc32c));
    if (hdr_crc != header_.header_crc32c) {
        close();
        return TS_IO_ERR_CRC_MISMATCH;
    }

    if (header_.total_experts > 0) {
        const uint64_t idx_read_bytes = align_up_u64(header_.index_bytes, std::max<uint64_t>(align, io_a));
        /* P1-6: Guard UINT32_MAX overflow on idx_read_bytes */
        if (idx_read_bytes > UINT32_MAX ||
            header_.index_offset + idx_read_bytes > align_up_u64(fsize, std::max<uint64_t>(align, io_a))) {
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
        void* idx_buf = ts_io_alloc_aligned(static_cast<size_t>(idx_read_bytes), std::max<size_t>(align, TS_SSD_ALIGN));
        if (!idx_buf) {
            close();
            return TS_IO_ERR_OOM;
        }
        ts_io_req_t ireq{header_.index_offset, idx_buf, static_cast<uint32_t>(idx_read_bytes), -1, 1};
        ts_io_cqe_t icqe{};
        size_t igot = 0;
        rc = ts_io_submit_async(io_, &ireq, 1);
        if (rc == TS_IO_OK) rc = ts_io_wait_all(io_, &icqe, 1, &igot);
        if (rc != TS_IO_OK || igot != 1 || icqe.bytes_read < header_.index_bytes) {
            ts_io_free_aligned(idx_buf);
            close();
            return (rc != TS_IO_OK) ? rc : TS_IO_ERR_SHORT_READ;
        }
        const uint32_t idx_crc = ts_crc32c_hw(idx_buf, static_cast<size_t>(header_.index_bytes));
        if (idx_crc != header_.index_crc32c) {
            ts_io_free_aligned(idx_buf);
            close();
            return TS_IO_ERR_CRC_MISMATCH;
        }

        entries_.resize(header_.total_experts);
        std::memcpy(entries_.data(), idx_buf, static_cast<size_t>(header_.index_bytes));
        ts_io_free_aligned(idx_buf);

        uint32_t max_e = 0;
        for (const auto& e : entries_) {
            if (e.layer_id >= header_.n_layers ||
                (e.file_offset % align) != 0 ||
                (e.block_bytes % align) != 0 ||
                e.payload_bytes < sizeof(ts_expert_block_header_t) ||
                e.payload_bytes > e.block_bytes ||
                e.file_offset < header_.data_offset ||
                e.file_offset + e.block_bytes > fsize) {
                close();
                return TS_IO_ERR_BAD_FORMAT;
            }
            /* P1-6: Validate HOBBIT shadow block bounds & alignment! */
            if (e.shadow_block_bytes > 0 || e.shadow_file_offset > 0) {
                if (e.shadow_block_bytes == 0 ||
                    e.shadow_block_bytes < sizeof(ts_expert_block_header_t) ||
                    (e.shadow_file_offset % align) != 0 ||
                    (e.shadow_block_bytes % align) != 0 ||
                    e.shadow_file_offset < header_.data_offset ||
                    e.shadow_file_offset + e.shadow_block_bytes > fsize) {
                    close();
                    return TS_IO_ERR_BAD_FORMAT;
                }
            }
            if (e.expert_id == UINT32_MAX) {
                close();
                return TS_IO_ERR_BAD_FORMAT;
            }
            if (e.expert_id + 1u > max_e) max_e = e.expert_id + 1u;
        }
        if (entries_.size() > static_cast<size_t>(INT32_MAX)) {
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
        experts_per_layer_ = max_e;
        size_t flat_sz = 0;
        if (!safe_mul_sz(header_.n_layers, experts_per_layer_, &flat_sz)) {
            close();
            return TS_IO_ERR_OOM;
        }
        flat_idx_.assign(flat_sz, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const size_t pos = static_cast<size_t>(entries_[i].layer_id) * experts_per_layer_ + entries_[i].expert_id;
            if (flat_idx_[pos] != -1) {
                close();
                return TS_IO_ERR_BAD_FORMAT;
            }
            flat_idx_[pos] = static_cast<int32_t>(i);
        }
    }
    return TS_IO_OK;
}

void TsesV2Reader::close() {
    if (io_) {
        ts_io_close(io_);
        io_ = nullptr;
    }
    entries_.clear();
    flat_idx_.clear();
    experts_per_layer_ = 0;
    std::memset(&header_, 0, sizeof(header_));
}

int TsesV2Reader::register_slab_pool(const ThreeClassSlabPool& pool) {
    return io_ ? pool.register_with_io(io_) : TS_IO_ERR_INVALID_ARG;
}

const ts_ssd_index_entry_t* TsesV2Reader::lookup(uint32_t layer, uint32_t expert) const noexcept {
    if (layer >= header_.n_layers || expert >= experts_per_layer_) return nullptr;
    const int32_t idx = flat_idx_[static_cast<size_t>(layer) * experts_per_layer_ + expert];
    return (idx >= 0) ? &entries_[static_cast<size_t>(idx)] : nullptr;
}

int TsesV2Reader::submit_expert_1sqe(
    uint32_t layer,
    uint32_t expert,
    const SlabHandle& dst_slot,
    uint64_t user_tag,
    bool use_hobbit_shadow)
{
    if (!io_ || !dst_slot.valid()) return TS_IO_ERR_INVALID_ARG;
    const ts_ssd_index_entry_t* e = lookup(layer, expert);
    if (!e) return TS_IO_ERR_NOT_FOUND;

    const uint64_t off = use_hobbit_shadow ? e->shadow_file_offset : e->file_offset;
    const uint32_t len = use_hobbit_shadow ? e->shadow_block_bytes : e->block_bytes;
    if (len == 0) return TS_IO_ERR_NOT_FOUND;
    if (len > dst_slot.capacity) return TS_IO_ERR_BUF_TOO_SMALL;

    ts_io_req_t req{};
    req.file_offset = off;
    req.dst         = dst_slot.ptr;
    req.length      = len;
    req.slab_index  = dst_slot.slab_index;
    req.user_data   = user_tag;
    return ts_io_submit_async(io_, &req, 1);
}

int TsesV2Reader::verify_block(
    uint32_t layer,
    uint32_t expert,
    const void* aligned_buf,
    size_t buf_cap,
    ts_crc_mode_t crc_mode,
    bool is_hobbit_shadow) const
{
    if (!aligned_buf || buf_cap < sizeof(ts_expert_block_header_t)) {
        return TS_IO_ERR_INVALID_ARG;
    }
    const ts_ssd_index_entry_t* e = lookup(layer, expert);
    if (!e) return TS_IO_ERR_NOT_FOUND;

    ts_expert_block_header_t bh{};
    std::memcpy(&bh, aligned_buf, sizeof(bh));
    if (bh.magic != TS_SSD_BLOCK_MAGIC || bh.version != TS_SSD_FORMAT_VER) {
        return TS_IO_ERR_BAD_FORMAT;
    }
    if (bh.layer_id != layer || bh.expert_id != expert ||
        bh.payload_bytes < sizeof(ts_expert_block_header_t) ||
        bh.payload_bytes > bh.block_bytes ||
        bh.block_bytes > buf_cap) {
        return TS_IO_ERR_BAD_FORMAT;
    }
    if (!is_hobbit_shadow) {
        if (bh.block_bytes != e->block_bytes || bh.payload_bytes != e->payload_bytes) {
            return TS_IO_ERR_BAD_FORMAT;
        }
    } else {
        if (bh.block_bytes != e->shadow_block_bytes) {
            return TS_IO_ERR_BAD_FORMAT;
        }
    }

    if (crc_mode == TS_CRC_FULL_HOT_PATH) {
        const uint8_t* bytes = static_cast<const uint8_t*>(aligned_buf);
        static const uint8_t zero4[4] = {0, 0, 0, 0};
        constexpr size_t crc_off = offsetof(ts_expert_block_header_t, checksum_crc32c);
        uint32_t c = 0;
        c = ts_crc32c_hw_update(c, bytes, crc_off);
        c = ts_crc32c_hw_update(c, zero4, sizeof(zero4));
        c = ts_crc32c_hw_update(c, bytes + crc_off + sizeof(zero4), bh.payload_bytes - (crc_off + sizeof(zero4)));
        if (c != bh.checksum_crc32c) {
            return TS_IO_ERR_CRC_MISMATCH;
        }
        if (!is_hobbit_shadow && c != e->checksum_crc32c) {
            return TS_IO_ERR_CRC_MISMATCH;
        }
    }
    return TS_IO_OK;
}

int TsesV2Reader::read_expert_sync(
    uint32_t layer,
    uint32_t expert,
    const SlabHandle& dst_slot,
    ts_crc_mode_t crc_mode,
    bool use_hobbit_shadow)
{
    const ts_ssd_index_entry_t* e = lookup(layer, expert);
    if (!e) return TS_IO_ERR_NOT_FOUND;
    const uint32_t expected_len = use_hobbit_shadow ? e->shadow_block_bytes : e->block_bytes;

    int rc = submit_expert_1sqe(layer, expert, dst_slot, 1u, use_hobbit_shadow);
    if (rc != TS_IO_OK) return rc;
    ts_io_cqe_t cqe{};
    rc = ts_io_wait_one(io_, &cqe);
    if (rc != TS_IO_OK) return rc;
    if (cqe.status != TS_IO_OK) return cqe.status;
    /* P0-2: Verify full block bytes were transferred */
    if (cqe.bytes_read < expected_len) return TS_IO_ERR_SHORT_READ;
    return verify_block(layer, expert, dst_slot.ptr, dst_slot.capacity, crc_mode, use_hobbit_shadow);
}

/* --------------------------------------------------------------------------
 * 4. PrefillBypassRing & LayerMajorPrefillScheduler (P1-2 In-Flight Wrap Guard)
 * -------------------------------------------------------------------------- */
PrefillBypassRing::~PrefillBypassRing() {
    destroy();
}

int PrefillBypassRing::init(size_t n_slots, size_t slot_bytes, size_t align_bytes) {
    destroy();
    if (n_slots == 0 || slot_bytes == 0) return TS_IO_ERR_INVALID_ARG;
    const size_t align = (align_bytes >= 4096u && (align_bytes & (align_bytes - 1u)) == 0u)
                             ? align_bytes
                             : TS_SSD_ALIGN;
    slot_stride_ = align_up_sz(slot_bytes, align);
    size_t abytes = 0;
    if (!safe_mul_sz(n_slots, slot_stride_, &abytes)) return TS_IO_ERR_OOM;
    n_slots_     = n_slots;
    arena_bytes_ = abytes;
    base_        = ts_io_alloc_aligned(arena_bytes_, align);
    if (!base_) {
        destroy();
        return TS_IO_ERR_OOM;
    }
    cursor_    = 0;
    in_flight_ = 0;
    slot_in_use_.assign(n_slots_, 0u);
    return TS_IO_OK;
}

void PrefillBypassRing::destroy() {
    if (base_) {
        ts_io_free_aligned(base_);
        base_ = nullptr;
    }
    n_slots_     = 0;
    slot_stride_ = 0;
    arena_bytes_ = 0;
    cursor_      = 0;
    in_flight_   = 0;
    slot_in_use_.clear();
}

int PrefillBypassRing::register_with_io(ts_io_ctx_t* ctx, int32_t* out_slab_index) {
    if (!ctx || !base_) return TS_IO_ERR_INVALID_ARG;
    ts_io_slab_t slab{base_, arena_bytes_};
    int rc = ts_io_register_slabs(ctx, &slab, 1);
    if (rc == TS_IO_OK) {
        slab_index_ = 0;
        if (out_slab_index) *out_slab_index = 0;
    }
    return rc;
}

/* P1-2: Register decode ThreeClassSlabPool + PrefillBypassRing together in one call! */
int PrefillBypassRing::register_with_pool_and_io(const ThreeClassSlabPool& pool, ts_io_ctx_t* ctx) {
    if (!ctx || !base_) return TS_IO_ERR_INVALID_ARG;
    std::vector<ts_io_slab_t> slabs;
    slabs.reserve(4);
    pool.append_slab_descriptors(slabs);
    const int32_t ring_idx = static_cast<int32_t>(slabs.size());
    slabs.push_back(slab_descriptor());
    int rc = ts_io_register_slabs(ctx, slabs.data(), slabs.size());
    if (rc == TS_IO_OK) {
        slab_index_ = ring_idx;
    }
    return rc;
}

SlabHandle PrefillBypassRing::next_slot() noexcept {
    if (!base_ || n_slots_ == 0 || in_flight_ >= n_slots_) return SlabHandle{};
    /* Scan from cursor_ for a free slot; never overwrite an in-flight slot! */
    for (size_t probe = 0; probe < n_slots_; ++probe) {
        const size_t s = (cursor_ + probe) % n_slots_;
        if (slot_in_use_[s] == 0u) {
            slot_in_use_[s] = 1u;
            cursor_ = (s + 1u) % n_slots_;
            ++in_flight_;
            SlabHandle h{};
            h.cls        = SlabClass::TS_LM16;
            h.slab_index = slab_index_;
            h.slot_index = static_cast<uint32_t>(s);
            h.ptr        = static_cast<uint8_t*>(base_) + s * slot_stride_;
            h.capacity   = slot_stride_;
            return h;
        }
    }
    return SlabHandle{};
}

void PrefillBypassRing::release_slot(const SlabHandle& h) noexcept {
    if (!base_ || h.slot_index >= n_slots_ || slot_in_use_[h.slot_index] == 0u) return;
    slot_in_use_[h.slot_index] = 0u;
    if (in_flight_ > 0) --in_flight_;
}

LayerMajorPrefillReport LayerMajorPrefillScheduler::run_schedule(
    uint32_t n_layers,
    uint32_t n_experts,
    uint32_t n_tokens,
    uint32_t top_k,
    const uint32_t* picks_flat,
    const uint32_t* expert_bytes_flat,
    GlobalS3FifoExpertCache& cache,
    PrefillBypassRing& ring,
    uint32_t naive_chunk_size)
{
    LayerMajorPrefillReport rep{};
    rep.total_tokens = n_tokens;
    if (!picks_flat || !expert_bytes_flat || n_layers == 0 || n_experts == 0 || n_tokens == 0 || top_k == 0) {
        return rep;
    }

    const uint64_t evictions_before = cache.stats().evictions;
    const uint32_t chunk_sz = std::max<uint32_t>(1u, naive_chunk_size);
    const uint32_t n_chunks = (n_tokens + chunk_sz - 1u) / chunk_sz;

    std::vector<uint8_t> layer_seen(n_experts, 0);
    std::vector<uint8_t> chunk_seen(n_experts, 0);

    for (uint32_t L = 0; L < n_layers; ++L) {
        std::fill(layer_seen.begin(), layer_seen.end(), 0);
        const uint32_t* layer_picks = picks_flat + static_cast<size_t>(L) * n_tokens * top_k;
        const uint32_t* layer_eb    = expert_bytes_flat + static_cast<size_t>(L) * n_experts;

        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                const uint32_t e = layer_picks[static_cast<size_t>(t) * top_k + k];
                if (e >= n_experts) continue;
                ++rep.total_expert_activations;
                if (cache.contains(L, e)) {
                    ++rep.resident_expert_hits;
                    cache.touch_bypass(L, e);
                } else {
                    if (!layer_seen[e]) {
                        layer_seen[e] = 1;
                        SlabHandle sh = ring.next_slot();
                        if (sh.valid()) {
                            ring.release_slot(sh);
                        }
                        ++rep.cold_expert_ssd_reads;
                        rep.cold_ssd_bytes_read += layer_eb[e];
                    }
                    cache.touch_bypass(L, e);
                }
            }
        }

        for (uint32_t c = 0; c < n_chunks; ++c) {
            std::fill(chunk_seen.begin(), chunk_seen.end(), 0);
            const uint32_t t0 = c * chunk_sz;
            const uint32_t t1 = std::min(n_tokens, t0 + chunk_sz);
            for (uint32_t t = t0; t < t1; ++t) {
                for (uint32_t k = 0; k < top_k; ++k) {
                    const uint32_t e = layer_picks[static_cast<size_t>(t) * top_k + k];
                    if (e >= n_experts) continue;
                    if (!cache.contains(L, e) && !chunk_seen[e]) {
                        chunk_seen[e] = 1;
                        ++rep.naive_chunk512_ssd_reads;
                        rep.naive_chunk512_ssd_bytes += layer_eb[e];
                    }
                }
            }
        }
    }

    rep.s3fifo_evictions_during_prefill = cache.stats().evictions - evictions_before;
    return rep;
}

/* --------------------------------------------------------------------------
 * 5. FlashRouterPredictor (P0-5 64-bit, P1-10 Overflow/Theta, P2-3 Stack Scratch)
 * -------------------------------------------------------------------------- */
int FlashRouterPredictor::load_file(const char* path) {
    if (!path || path[0] == '\0') return TS_IO_ERR_INVALID_ARG;
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return TS_IO_ERR_IO;
    if (ts_fseek64(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return TS_IO_ERR_IO;
    }
    const int64_t sz = ts_ftell64(fp);
    if (sz < 52 || sz > (256LL << 20)) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }
    if (ts_fseek64(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return TS_IO_ERR_IO;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    const size_t got = std::fread(buf.data(), 1, buf.size(), fp);
    std::fclose(fp);
    if (got != buf.size()) return TS_IO_ERR_IO;
    return load_buffer(buf.data(), buf.size());
}

int FlashRouterPredictor::load_buffer(const void* data, size_t size) {
    loaded_ = false;
    if (!data || size < 52) return TS_IO_ERR_BAD_FORMAT;
    const uint8_t* p = static_cast<const uint8_t*>(data);

    if (std::memcmp(p, TS_FLASH_ROUTER_MAGIC, 8) != 0) {
        return TS_IO_ERR_BAD_FORMAT;
    }

    uint32_t ver = 0, nL = 0, nS = 0, D = 0, r = 0, E = 0, dtype_id = 0, max_pf = 0;
    float theta = 0.0f;
    uint32_t hdr_crc = 0, body_crc = 0;

    std::memcpy(&ver,      p +  8, 4);
    std::memcpy(&nL,       p + 12, 4);
    std::memcpy(&nS,       p + 16, 4);
    std::memcpy(&D,        p + 20, 4);
    std::memcpy(&r,        p + 24, 4);
    std::memcpy(&E,        p + 28, 4);
    std::memcpy(&dtype_id, p + 32, 4);
    std::memcpy(&theta,    p + 36, 4);
    std::memcpy(&max_pf,   p + 40, 4);
    std::memcpy(&hdr_crc,  p + 44, 4);
    std::memcpy(&body_crc, p + 48, 4);

    /* P1-10: Validate theta finiteness & range [0, 1] + non-zero dims */
    if (ver != TS_FLASH_ROUTER_VERSION || dtype_id != 1u ||
        nL == 0 || nS == 0 || D == 0 || r == 0 || E == 0 ||
        !std::isfinite(theta) || theta < 0.0f || theta > 1.0f) {
        return TS_IO_ERR_BAD_FORMAT;
    }
    if (ts_crc32c_hw(p, 44) != hdr_crc || ts_crc32c_hw(p + 52, size - 52) != body_crc) {
        return TS_IO_ERR_CRC_MISMATCH;
    }

    /* P1-10: Overflow-safe size_t element count calculation */
    size_t sw_cnt = 0, rd_prod = 0, a_cnt = 0, er_prod = 0, b_cnt = 0, total_elems = 0, body_bytes = 0;
    if (!safe_mul_sz(nL, nS, &sw_cnt) ||
        !safe_mul_sz(r, D, &rd_prod) || !safe_mul_sz(nL, rd_prod, &a_cnt) ||
        !safe_mul_sz(E, r, &er_prod) || !safe_mul_sz(nL, er_prod, &b_cnt)) {
        return TS_IO_ERR_BAD_FORMAT;
    }
    if (sw_cnt > std::numeric_limits<size_t>::max() - a_cnt) return TS_IO_ERR_BAD_FORMAT;
    total_elems = sw_cnt + a_cnt;
    if (total_elems > std::numeric_limits<size_t>::max() - b_cnt) return TS_IO_ERR_BAD_FORMAT;
    total_elems += b_cnt;
    if (!safe_mul_sz(total_elems, 2u, &body_bytes) || body_bytes > std::numeric_limits<size_t>::max() - 52u) {
        return TS_IO_ERR_BAD_FORMAT;
    }
    if (size != 52u + body_bytes) return TS_IO_ERR_BAD_FORMAT;

    stream_weights_.resize(sw_cnt);
    A_.resize(a_cnt);
    B_.resize(b_cnt);

    const uint8_t* cur = p + 52;
    auto unpack_f16 = [&](std::vector<float>& dst) {
        for (size_t i = 0; i < dst.size(); ++i) {
            uint16_t h = 0;
            std::memcpy(&h, cur, 2);
            cur += 2;
            dst[i] = ts_fp16_to_fp32(h);
        }
    };
    unpack_f16(stream_weights_);
    unpack_f16(A_);
    unpack_f16(B_);

    n_layers_             = nL;
    n_streams_            = nS;
    d_model_              = D;
    rank_                 = r;
    n_experts_            = E;
    theta_default_        = theta;
    max_prefetch_default_ = std::min<uint32_t>(8u, std::max<uint32_t>(1u, max_pf));
    loaded_               = true;
    return TS_IO_OK;
}

FlashRouterPrefetchPlan FlashRouterPredictor::predict_prefetch(
    uint32_t next_layer,
    const float* h_streams,
    const GlobalS3FifoExpertCache* cache,
    uint32_t active_demand_misses,
    float theta_override,
    uint32_t max_prefetch_override) const
{
    FlashRouterPrefetchPlan plan{};
    if (!loaded_ || !h_streams || next_layer >= n_layers_) {
        return plan;
    }
    if (active_demand_misses > 0) {
        plan.preempted_by_demand_miss = true;
        return plan;
    }

    const float theta = (theta_override >= 0.0f && std::isfinite(theta_override))
                            ? theta_override
                            : theta_default_;
    const uint32_t max_pf = std::min<uint32_t>(
        8u, (max_prefetch_override > 0u) ? max_prefetch_override : max_prefetch_default_);

    /* P2-3: Zero heap allocations on Qwen4 hot path (D<=4096, r<=64, E<=512) via stack scratch */
    float h_mix_stack[4096];
    float z_stack[64];
    float logits_stack[512];
    std::vector<float> h_mix_heap, z_heap, logits_heap;

    float* h_mix = (d_model_ <= 4096u) ? h_mix_stack : (h_mix_heap.resize(d_model_), h_mix_heap.data());
    float* z     = (rank_ <= 64u)      ? z_stack     : (z_heap.resize(rank_), z_heap.data());
    float* logits = (n_experts_ <= 512u) ? logits_stack : (logits_heap.resize(n_experts_), logits_heap.data());

    std::memset(h_mix, 0, static_cast<size_t>(d_model_) * sizeof(float));
    const float* sw = stream_weights_.data() + static_cast<size_t>(next_layer) * n_streams_;
    for (uint32_t s = 0; s < n_streams_; ++s) {
        const float w = sw[s];
        const float* hs = h_streams + static_cast<size_t>(s) * d_model_;
        for (uint32_t d = 0; d < d_model_; ++d) {
            h_mix[d] += w * hs[d];
        }
    }

    const float* a_l = A_.data() + static_cast<size_t>(next_layer) * rank_ * d_model_;
    for (uint32_t rr = 0; rr < rank_; ++rr) {
        const float* a_row = a_l + static_cast<size_t>(rr) * d_model_;
        float acc = 0.0f;
        for (uint32_t d = 0; d < d_model_; ++d) {
            acc += a_row[d] * h_mix[d];
        }
        z[rr] = acc;
    }

    const float* b_l = B_.data() + static_cast<size_t>(next_layer) * n_experts_ * rank_;
    float max_l = -1e30f;
    for (uint32_t e = 0; e < n_experts_; ++e) {
        const float* b_row = b_l + static_cast<size_t>(e) * rank_;
        float acc = 0.0f;
        for (uint32_t rr = 0; rr < rank_; ++rr) {
            acc += b_row[rr] * z[rr];
        }
        logits[e] = acc;
        if (acc > max_l) max_l = acc;
    }

    double sum_exp = 0.0;
    for (uint32_t e = 0; e < n_experts_; ++e) {
        const float ex = std::exp(logits[e] - max_l);
        logits[e] = ex; /* Reuse buffer for unnormalized probs */
        sum_exp += ex;
    }
    const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;

    /* Maintain top-`max_pf` (<= 8) directly in stack array -> zero heap allocations! */
    uint32_t top_e[8]{};
    float    top_p[8]{};
    uint32_t top_n = 0;

    for (uint32_t e = 0; e < n_experts_; ++e) {
        const float p = logits[e] * inv_sum;
        if (p < theta) continue;
        if (cache && cache->contains(next_layer, e)) continue;
        uint32_t pos = top_n;
        while (pos > 0 && p > top_p[pos - 1]) {
            if (pos < max_pf) {
                top_p[pos] = top_p[pos - 1];
                top_e[pos] = top_e[pos - 1];
            }
            --pos;
        }
        if (pos < max_pf) {
            top_p[pos] = p;
            top_e[pos] = e;
            if (top_n < max_pf) ++top_n;
        }
    }

    plan.count = top_n;
    for (uint32_t i = 0; i < top_n; ++i) {
        plan.probs[i]   = top_p[i];
        plan.experts[i] = top_e[i];
    }
    return plan;
}

/* --------------------------------------------------------------------------
 * 6. DirectPleStreamer (P0-1 pin_hot_rows Fix, P1-1 Ghost Tombstone, P2-4 Bounds+H128)
 * -------------------------------------------------------------------------- */
struct DirectPleStreamer::PartitionCache {
    struct Entry {
        uint64_t row_id{UINT64_MAX};
        uint32_t slot{0};
        uint8_t  freq{0};
        uint8_t  loc{0}; /* 1=pinned, 2=small, 3=main */
        int32_t  prev{-1};
        int32_t  next{-1};
    };

    uint32_t row_bytes{72};
    size_t   max_slots{0};
    size_t   small_cap{0};
    size_t   main_cap{0};
    size_t   small_cnt{0};
    size_t   main_cnt{0};
    size_t   pinned_cnt{0};

    std::vector<uint8_t> data_arena;
    std::vector<Entry>   entries;
    std::vector<int32_t> free_entries;
    std::unordered_map<uint64_t, int32_t> map;

    int32_t small_head{-1}, small_tail{-1};
    int32_t main_head{-1},  main_tail{-1};

    /* P1-1: Ghost ring with O(1) tombstoning via row_id -> ring_slot map */
    std::vector<uint64_t> ghost_ring;
    std::unordered_map<uint64_t, size_t> ghost_slot_of;
    size_t ghost_cap{0};
    size_t ghost_head{0};
    size_t ghost_cnt{0};

    void init(size_t budget_bytes, uint32_t rbytes) {
        row_bytes = rbytes;
        const size_t entry_stride = static_cast<size_t>(rbytes) + 64u;
        max_slots = budget_bytes / std::max<size_t>(entry_stride, 1u);
        if (max_slots < 4) max_slots = 4;
        small_cap = std::max<size_t>(1, max_slots / 10u);
        main_cap  = max_slots - small_cap;
        ghost_cap = max_slots;

        data_arena.resize(max_slots * row_bytes);
        entries.resize(max_slots);
        free_entries.resize(max_slots);
        for (size_t i = 0; i < max_slots; ++i) {
            entries[i].slot = static_cast<uint32_t>(i);
            free_entries[i] = static_cast<int32_t>(max_slots - 1u - i);
        }
        map.clear();
        map.reserve(max_slots * 2u);
        small_head = small_tail = -1;
        main_head  = main_tail  = -1;
        small_cnt = main_cnt = pinned_cnt = 0;
        ghost_ring.assign(ghost_cap, UINT64_MAX);
        ghost_slot_of.clear();
        ghost_head = ghost_cnt = 0;
    }

    void q_push(int32_t& h, int32_t& t, int32_t idx, uint8_t loc) {
        entries[idx].loc  = loc;
        entries[idx].prev = t;
        entries[idx].next = -1;
        if (t >= 0) entries[t].next = idx;
        else h = idx;
        t = idx;
    }

    int32_t q_pop(int32_t& h, int32_t& t) {
        if (h < 0) return -1;
        int32_t idx = h;
        h = entries[idx].next;
        if (h >= 0) entries[h].prev = -1;
        else t = -1;
        entries[idx].prev = entries[idx].next = -1;
        entries[idx].loc = 0;
        return idx;
    }

    void q_remove(int32_t& h, int32_t& t, int32_t idx) {
        Entry& e = entries[idx];
        if (e.prev >= 0) entries[e.prev].next = e.next;
        else h = e.next;
        if (e.next >= 0) entries[e.next].prev = e.prev;
        else t = e.prev;
        e.prev = e.next = -1;
        e.loc = 0;
    }

    void ghost_add(uint64_t row_id) {
        if (ghost_cap == 0 || ghost_slot_of.count(row_id)) return;
        size_t pos = 0;
        if (ghost_cnt >= ghost_cap) {
            pos = ghost_head;
            const uint64_t old = ghost_ring[pos];
            if (old != UINT64_MAX) {
                auto it = ghost_slot_of.find(old);
                if (it != ghost_slot_of.end() && it->second == pos) {
                    ghost_slot_of.erase(it);
                }
            }
            ghost_head = (ghost_head + 1u) % ghost_cap;
        } else {
            pos = (ghost_head + ghost_cnt) % ghost_cap;
            ++ghost_cnt;
        }
        ghost_ring[pos] = row_id;
        ghost_slot_of[row_id] = pos;
    }

    bool ghost_consume(uint64_t row_id) {
        auto it = ghost_slot_of.find(row_id);
        if (it == ghost_slot_of.end()) return false;
        ghost_ring[it->second] = UINT64_MAX; /* Tombstone consumed slot! */
        ghost_slot_of.erase(it);
        return true;
    }

    void evict_main() {
        while (main_head >= 0) {
            int32_t idx = q_pop(main_head, main_tail);
            --main_cnt;
            if (entries[idx].freq > 0) {
                --entries[idx].freq;
                q_push(main_head, main_tail, idx, 3);
                ++main_cnt;
            } else {
                map.erase(entries[idx].row_id);
                entries[idx].row_id = UINT64_MAX;
                free_entries.push_back(idx);
                return;
            }
        }
    }

    void evict_one() {
        if (small_cnt >= small_cap && small_head >= 0) {
            while (small_head >= 0) {
                int32_t idx = q_pop(small_head, small_tail);
                --small_cnt;
                if (entries[idx].freq > 0) {
                    entries[idx].freq = 0;
                    if (main_cnt >= main_cap && main_head >= 0) evict_main();
                    q_push(main_head, main_tail, idx, 3);
                    ++main_cnt;
                    if (!free_entries.empty()) return;
                } else {
                    ghost_add(entries[idx].row_id);
                    map.erase(entries[idx].row_id);
                    entries[idx].row_id = UINT64_MAX;
                    free_entries.push_back(idx);
                    return;
                }
            }
        }
        if (main_head >= 0) {
            evict_main();
        } else if (small_head >= 0) {
            int32_t idx = q_pop(small_head, small_tail);
            --small_cnt;
            map.erase(entries[idx].row_id);
            entries[idx].row_id = UINT64_MAX;
            free_entries.push_back(idx);
        }
    }

    const uint8_t* lookup(uint64_t row_id) noexcept {
        auto it = map.find(row_id);
        if (it == map.end()) return nullptr;
        Entry& e = entries[it->second];
        if (e.loc != 1 && e.freq < 3) ++e.freq;
        return data_arena.data() + static_cast<size_t>(e.slot) * row_bytes;
    }

    /* P0-1: Upgrade existing SMALL/MAIN entries to pinned when pin=true! */
    void insert(uint64_t row_id, const uint8_t* raw, bool pin = false) {
        auto it = map.find(row_id);
        if (it != map.end()) {
            Entry& e = entries[it->second];
            if (pin && e.loc != 1) {
                if (e.loc == 2) {
                    q_remove(small_head, small_tail, it->second);
                    --small_cnt;
                } else if (e.loc == 3) {
                    q_remove(main_head, main_tail, it->second);
                    --main_cnt;
                }
                e.loc = 1;
                ++pinned_cnt;
            }
            return;
        }
        if (free_entries.empty()) evict_one();
        if (free_entries.empty()) return;
        int32_t idx = free_entries.back();
        free_entries.pop_back();
        Entry& e = entries[idx];
        e.row_id = row_id;
        e.freq   = 0;
        std::memcpy(data_arena.data() + static_cast<size_t>(e.slot) * row_bytes, raw, row_bytes);
        map[row_id] = idx;
        if (pin) {
            (void)ghost_consume(row_id);
            e.loc = 1;
            ++pinned_cnt;
        } else if (ghost_consume(row_id)) {
            q_push(main_head, main_tail, idx, 3);
            ++main_cnt;
        } else {
            q_push(small_head, small_tail, idx, 2);
            ++small_cnt;
        }
    }
};

DirectPleStreamer::DirectPleStreamer() = default;

DirectPleStreamer::~DirectPleStreamer() {
    close();
}

uint32_t DirectPleStreamer::row_bytes_for(PleRowFormat fmt, uint32_t hdim) noexcept {
    switch (fmt) {
        case PleRowFormat::IQ4_NL:    return (hdim / 32u)  * 18u; /* 72 B @ 128 */
        case PleRowFormat::Q2_0:      return (hdim / 64u)  * 18u; /* 36 B @ 128 */
        case PleRowFormat::TS_PTQ1_0: return (hdim / 128u) * 28u; /* 28 B @ 128 */
        case PleRowFormat::TS_PTQ2_0: return (hdim / 128u) * 56u; /* 56 B @ 128 */
        default:                      return 0u;
    }
}

void DirectPleStreamer::compute_straddle_window(
    uint64_t tensor_file_offset,
    uint64_t row_id,
    uint32_t row_bytes,
    uint32_t align_bytes,
    uint64_t* out_read_off,
    uint32_t* out_read_len,
    uint32_t* out_in_page_off) noexcept
{
    const uint64_t a = static_cast<uint64_t>(align_bytes);
    const uint64_t off = tensor_file_offset + row_id * static_cast<uint64_t>(row_bytes);
    const uint64_t read_off = off & ~(a - 1u);
    const uint32_t in_page  = static_cast<uint32_t>(off - read_off);
    const uint32_t read_len = static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(in_page) + row_bytes, a));
    if (out_read_off)    *out_read_off    = read_off;
    if (out_read_len)    *out_read_len    = read_len;
    if (out_in_page_off) *out_in_page_off = in_page;
}

int DirectPleStreamer::open(const char* path, const DirectPleConfig& cfg, const ts_io_open_opts_t* io_opts) {
    close();
    if (!path || cfg.n_rows == 0 || cfg.hdim == 0) return TS_IO_ERR_INVALID_ARG;
    cfg_ = cfg;
    row_bytes_ = (cfg.row_bytes > 0u) ? cfg.row_bytes : row_bytes_for(cfg.format, cfg.hdim);
    if (row_bytes_ == 0u) return TS_IO_ERR_INVALID_ARG;

    io_ = ts_io_open(path, io_opts);
    if (!io_) return TS_IO_ERR_IO;

    /* P2-4: Verify table fits inside actual file size */
    const uint64_t fsize = ts_io_file_size(io_);
    if (cfg.n_rows > (std::numeric_limits<uint64_t>::max() / row_bytes_) ||
        cfg.tensor_file_offset > fsize ||
        cfg.n_rows * static_cast<uint64_t>(row_bytes_) > (fsize - cfg.tensor_file_offset)) {
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }

    align_bytes_ = ts_io_align_bytes(io_);

    stage_slots_ = std::max<uint32_t>(16u, cfg.prefill_qd ? cfg.prefill_qd : 64u);
    stage_slot_bytes_ = align_up_sz(static_cast<size_t>(align_bytes_) + row_bytes_, align_bytes_);
    stage_buf_ = ts_io_alloc_aligned(stage_slots_ * stage_slot_bytes_, std::max<size_t>(align_bytes_, TS_SSD_ALIGN));
    if (!stage_buf_) {
        close();
        return TS_IO_ERR_OOM;
    }
    ts_io_slab_t slab{stage_buf_, stage_slots_ * stage_slot_bytes_};
    (void)ts_io_register_slabs(io_, &slab, 1);

    if (cfg.unrot_mode == TS_ROT_PLE_EIGEN128 && cfg.q_ple_128x128) {
        q_ple_.assign(cfg.q_ple_128x128, cfg.q_ple_128x128 + static_cast<size_t>(cfg.hdim) * cfg.hdim);
    } else if ((cfg.unrot_mode == TS_ROT_SIGNED_R128 || cfg.unrot_mode == TS_ROT_EXPLICIT_SIGNS) && cfg.h128_signs) {
        h128_signs_.assign(cfg.h128_signs, cfg.h128_signs + cfg.hdim);
    } else if (cfg.unrot_mode == TS_ROT_SIGNED_R128 && cfg.hdim == 128) {
        h128_signs_.assign(TS_R128_SIGNS_I8, TS_R128_SIGNS_I8 + 128);
    }

    const size_t total_budget = cfg.cache_budget_bytes;
    const float bg_ratio = std::min(0.95f, std::max(0.05f, cfg.bigram_budget_ratio));
    const size_t bg_budget = static_cast<size_t>(static_cast<double>(total_budget) * bg_ratio);
    const size_t tg_budget = total_budget - bg_budget;

    bigram_cache_  = std::make_unique<PartitionCache>();
    trigram_cache_ = std::make_unique<PartitionCache>();
    bigram_cache_->init(bg_budget, row_bytes_);
    trigram_cache_->init(tg_budget, row_bytes_);
    stats_ = {};
    return TS_IO_OK;
}

void DirectPleStreamer::close() {
    if (io_) {
        ts_io_close(io_);
        io_ = nullptr;
    }
    if (stage_buf_) {
        ts_io_free_aligned(stage_buf_);
        stage_buf_ = nullptr;
    }
    bigram_cache_.reset();
    trigram_cache_.reset();
    q_ple_.clear();
    h128_signs_.clear();
}

/* P0-1: Fetch with insert_into_cache=false, then pin (and upgrade any pre-existing SMALL/MAIN entries)! */
int DirectPleStreamer::pin_hot_rows(const uint64_t* row_ids, size_t count) {
    if (!io_ || !row_ids || count == 0) return TS_IO_OK;
    std::vector<uint8_t> tmp(count * row_bytes_);
    int rc = fetch_rows_raw(row_ids, count, tmp.data(), /*is_prefill=*/true, /*insert_into_cache=*/false);
    if (rc != TS_IO_OK) return rc;
    for (size_t i = 0; i < count; ++i) {
        auto* part = (cfg_.bigram_row_boundary == 0 || row_ids[i] < cfg_.bigram_row_boundary)
                         ? bigram_cache_.get()
                         : trigram_cache_.get();
        part->insert(row_ids[i], tmp.data() + i * row_bytes_, /*pin=*/true);
    }
    return TS_IO_OK;
}

size_t DirectPleStreamer::pinned_count() const noexcept {
    return (bigram_cache_ ? bigram_cache_->pinned_cnt : 0u) +
           (trigram_cache_ ? trigram_cache_->pinned_cnt : 0u);
}

int DirectPleStreamer::fetch_rows_raw(
    const uint64_t* row_ids,
    size_t count,
    uint8_t* out_raw_packed,
    bool is_prefill,
    bool insert_into_cache)
{
    if (!io_ || (!row_ids && count > 0) || (!out_raw_packed && count > 0)) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (count == 0) return TS_IO_OK;

    struct ColdJob {
        uint64_t row_id;
        uint64_t read_off;
        uint32_t read_len;
        uint32_t in_page;
        size_t   out_idx;
    };

    std::vector<ColdJob> cold;
    cold.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        const uint64_t rid = row_ids[i];
        if (rid >= cfg_.n_rows) return TS_IO_ERR_INVALID_ARG;
        ++stats_.lookups;
        auto* part = (cfg_.bigram_row_boundary == 0 || rid < cfg_.bigram_row_boundary)
                         ? bigram_cache_.get()
                         : trigram_cache_.get();
        const uint8_t* cached = part->lookup(rid);
        if (cached) {
            ++stats_.cache_hits;
            std::memcpy(out_raw_packed + i * row_bytes_, cached, row_bytes_);
        } else {
            ColdJob j{};
            j.row_id  = rid;
            j.out_idx = i;
            compute_straddle_window(
                cfg_.tensor_file_offset, rid, row_bytes_, align_bytes_,
                &j.read_off, &j.read_len, &j.in_page);
            cold.push_back(j);
        }
    }

    if (cold.empty()) return TS_IO_OK;

    if (is_prefill && cold.size() > 1) {
        std::sort(cold.begin(), cold.end(), [](const ColdJob& a, const ColdJob& b) {
            return a.read_off < b.read_off || (a.read_off == b.read_off && a.row_id < b.row_id);
        });
    }

    std::vector<size_t> unique_indices;
    unique_indices.reserve(cold.size());
    std::unordered_map<uint64_t, size_t> first_pos;
    if (is_prefill) {
        first_pos.reserve(cold.size() * 2u);
        for (size_t i = 0; i < cold.size(); ++i) {
            if (first_pos.emplace(cold[i].row_id, i).second) {
                unique_indices.push_back(i);
            } else {
                ++stats_.prefill_dedup_saved;
            }
        }
    } else {
        for (size_t i = 0; i < cold.size(); ++i) unique_indices.push_back(i);
    }

    std::vector<ts_io_req_t> reqs;
    std::vector<ts_io_cqe_t> cqes(stage_slots_);
    reqs.reserve(stage_slots_);

    size_t pos = 0;
    while (pos < unique_indices.size()) {
        const size_t batch = std::min<size_t>(stage_slots_, unique_indices.size() - pos);
        reqs.clear();
        for (size_t b = 0; b < batch; ++b) {
            const ColdJob& j = cold[unique_indices[pos + b]];
            ts_io_req_t r{};
            r.file_offset = j.read_off;
            r.dst         = static_cast<uint8_t*>(stage_buf_) + b * stage_slot_bytes_;
            r.length      = j.read_len;
            r.slab_index  = 0;
            r.user_data   = b;
            reqs.push_back(r);
            ++stats_.nvme_reads;
            if (j.read_len > align_bytes_) ++stats_.straddle_reads;
        }
        int rc = ts_io_submit_async(io_, reqs.data(), reqs.size());
        if (rc != TS_IO_OK) return rc;
        size_t got = 0;
        rc = ts_io_wait_all(io_, cqes.data(), batch, &got);
        if (rc != TS_IO_OK) return rc;
        if (got != batch) return TS_IO_ERR_IO;

        /* P0-2: Verify bytes_read covers [in_page .. in_page + row_bytes_) for every CQE! */
        for (size_t c = 0; c < got; ++c) {
            const size_t b = static_cast<size_t>(cqes[c].user_data);
            if (b >= batch) return TS_IO_ERR_IO;
            const ColdJob& j = cold[unique_indices[pos + b]];
            if (cqes[c].bytes_read < j.in_page + row_bytes_) {
                return TS_IO_ERR_SHORT_READ;
            }
        }

        for (size_t b = 0; b < batch; ++b) {
            const ColdJob& j = cold[unique_indices[pos + b]];
            const uint8_t* src = static_cast<const uint8_t*>(stage_buf_) + b * stage_slot_bytes_ + j.in_page;
            std::memcpy(out_raw_packed + j.out_idx * row_bytes_, src, row_bytes_);
            if (insert_into_cache) {
                auto* part = (cfg_.bigram_row_boundary == 0 || j.row_id < cfg_.bigram_row_boundary)
                                 ? bigram_cache_.get()
                                 : trigram_cache_.get();
                part->insert(j.row_id, src, false);
            }
        }
        pos += batch;
    }

    if (is_prefill && unique_indices.size() < cold.size()) {
        for (size_t i = 0; i < cold.size(); ++i) {
            const size_t first = first_pos[cold[i].row_id];
            if (first != i) {
                std::memcpy(
                    out_raw_packed + cold[i].out_idx * row_bytes_,
                    out_raw_packed + cold[first].out_idx * row_bytes_,
                    row_bytes_);
            }
        }
    }
    return TS_IO_OK;
}

void DirectPleStreamer::dequant_row(PleRowFormat fmt, const uint8_t* raw, uint32_t hdim, float* out_fp32) noexcept {
    if (fmt == PleRowFormat::IQ4_NL) {
        const uint32_t nb = hdim / 32u;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw + b * 18u;
            uint16_t d_raw = 0;
            std::memcpy(&d_raw, blk, 2);
            const float d = ts_fp16_to_fp32(d_raw);
            float* dst = out_fp32 + b * 32u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t q = blk[2u + j];
                dst[j]       = static_cast<float>(kIq4NlLut[q & 0x0Fu]) * d;
                dst[16u + j] = static_cast<float>(kIq4NlLut[q >> 4]) * d;
            }
        }
    } else if (fmt == PleRowFormat::TS_PTQ1_0) {
        const uint32_t nb = hdim / 128u;
        for (uint32_t b = 0; b < nb; ++b) {
            dequant_ptq1_0_block(raw + b * 28u, out_fp32 + b * 128u);
        }
    } else if (fmt == PleRowFormat::TS_PTQ2_0) {
        const uint32_t nb = hdim / 128u;
        float tmp[128];
        for (uint32_t b = 0; b < nb; ++b) {
            dequant_ptq1_0_block(raw + b * 56u, out_fp32 + b * 128u);
            dequant_ptq1_0_block(raw + b * 56u + 28u, tmp);
            for (int i = 0; i < 128; ++i) {
                out_fp32[b * 128u + i] += tmp[i];
            }
        }
    } else if (fmt == PleRowFormat::Q2_0) {
        const uint32_t nb = hdim / 64u;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw + b * 18u;
            uint16_t d_raw = 0;
            std::memcpy(&d_raw, blk, 2);
            const float d = ts_fp16_to_fp32(d_raw);
            float* dst = out_fp32 + b * 64u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t q = blk[2u + j];
                dst[4u * j + 0u] = (static_cast<float>((q >> 0) & 3u) - 1.0f) * d;
                dst[4u * j + 1u] = (static_cast<float>((q >> 2) & 3u) - 1.0f) * d;
                dst[4u * j + 2u] = (static_cast<float>((q >> 4) & 3u) - 1.0f) * d;
                dst[4u * j + 3u] = (static_cast<float>((q >> 6) & 3u) - 1.0f) * d;
            }
        }
    }
}

void DirectPleStreamer::unrotate_eigen(const float* in_eig, const float* q_ple, uint32_t hdim, float* out_fp32) noexcept {
    for (uint32_t j = 0; j < hdim; ++j) {
        const float* qrow = q_ple + static_cast<size_t>(j) * hdim;
        float acc = 0.0f;
        for (uint32_t k = 0; k < hdim; ++k) {
            acc += in_eig[k] * qrow[k];
        }
        out_fp32[j] = acc;
    }
}

void DirectPleStreamer::unrotate_h128_signed(const float* in_rot, const int8_t* signs, uint32_t hdim, float* out_fp32) noexcept {
    std::memcpy(out_fp32, in_rot, static_cast<size_t>(hdim) * sizeof(float));
    for (uint32_t h = 1; h < hdim; h <<= 1) {
        for (uint32_t i = 0; i < hdim; i += (h << 1)) {
            for (uint32_t j = 0; j < h; ++j) {
                const float a = out_fp32[i + j];
                const float b = out_fp32[i + j + h];
                out_fp32[i + j]     = a + b;
                out_fp32[i + j + h] = a - b;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(hdim));
    for (uint32_t i = 0; i < hdim; ++i) {
        out_fp32[i] = (out_fp32[i] * inv_sqrt) * (signs ? static_cast<float>(signs[i]) : 1.0f);
    }
}

int DirectPleStreamer::fetch_rows_fp32(
    const uint64_t* row_ids,
    size_t count,
    float* out_fp32,
    bool is_prefill)
{
    if (!io_ || (!out_fp32 && count > 0)) return TS_IO_ERR_INVALID_ARG;
    std::vector<uint8_t> raw(count * row_bytes_);
    int rc = fetch_rows_raw(row_ids, count, raw.data(), is_prefill, true);
    if (rc != TS_IO_OK) return rc;

    std::vector<float> scratch(cfg_.hdim);
    for (size_t i = 0; i < count; ++i) {
        float* dst = out_fp32 + i * cfg_.hdim;
        if (cfg_.unrot_mode == TS_ROT_PLE_EIGEN128 && !q_ple_.empty()) {
            dequant_row(cfg_.format, raw.data() + i * row_bytes_, cfg_.hdim, scratch.data());
            unrotate_eigen(scratch.data(), q_ple_.data(), cfg_.hdim, dst);
        } else if ((cfg_.unrot_mode == TS_ROT_SIGNED_R128 || cfg_.unrot_mode == TS_ROT_EXPLICIT_SIGNS) && !h128_signs_.empty()) {
            dequant_row(cfg_.format, raw.data() + i * row_bytes_, cfg_.hdim, scratch.data());
            unrotate_h128_signed(scratch.data(), h128_signs_.data(), cfg_.hdim, dst);
        } else if (cfg_.unrot_mode == TS_ROT_PLAIN_H128) {
            /* P2-4: Handle TS_ROT_PLAIN_H128 (plain FWHT without sign flip) */
            dequant_row(cfg_.format, raw.data() + i * row_bytes_, cfg_.hdim, scratch.data());
            unrotate_h128_signed(scratch.data(), nullptr, cfg_.hdim, dst);
        } else {
            dequant_row(cfg_.format, raw.data() + i * row_bytes_, cfg_.hdim, dst);
        }
    }
    return TS_IO_OK;
}

} // namespace tritspeed

/* ==========================================================================
 * TSUSAGE1 Expert Usage Profile Sidecar, Hardware CRC32C, FIPS 180-4 SHA-256,
 * and Deterministic Hits-per-Byte Residency Selector
 * ========================================================================== */
namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t sha256_rotr(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) <<  8) |
               (static_cast<uint32_t>(block[i * 4 + 3]) <<  0);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

inline bool write_all_and_crc(FILE* fp, const void* buf, size_t n, uint32_t& crc) noexcept {
    if (n == 0) return true;
    if (std::fwrite(buf, 1, n, fp) != n) return false;
    crc = ts_crc32c_hw_update(crc, buf, n);
    return true;
}

std::atomic<uint64_t> g_tmp_file_seq{0};

} // namespace

extern "C" {

uint32_t ts_crc32c_bytes(const void * data, size_t len) {
    return ts_crc32c_hw(data, len);
}

void ts_sha256_init(ts_sha256_ctx_t * ctx) {
    if (!ctx) return;
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->bit_count = 0;
    ctx->buf_len   = 0;
}

void ts_sha256_update(ts_sha256_ctx_t * ctx, const void * data, size_t len) {
    if (!ctx || (!data && len > 0)) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    ctx->bit_count += static_cast<uint64_t>(len) * 8u;

    if (ctx->buf_len > 0) {
        const size_t take = std::min(64u - ctx->buf_len, len);
        std::memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += take;
        p += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            sha256_transform(ctx->state, ctx->buf);
            ctx->buf_len = 0;
        }
    }
    while (len >= 64u) {
        sha256_transform(ctx->state, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        std::memcpy(ctx->buf, p, len);
        ctx->buf_len = len;
    }
}

void ts_sha256_final(ts_sha256_ctx_t * ctx, uint8_t out32[32]) {
    if (!ctx || !out32) return;
    const uint64_t bits = ctx->bit_count;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        std::memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        sha256_transform(ctx->state, ctx->buf);
        ctx->buf_len = 0;
    }
    std::memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (int i = 0; i < 8; ++i) {
        ctx->buf[56 + i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
    }
    sha256_transform(ctx->state, ctx->buf);
    for (int i = 0; i < 8; ++i) {
        out32[i * 4 + 0] = static_cast<uint8_t>((ctx->state[i] >> 24) & 0xFFu);
        out32[i * 4 + 1] = static_cast<uint8_t>((ctx->state[i] >> 16) & 0xFFu);
        out32[i * 4 + 2] = static_cast<uint8_t>((ctx->state[i] >>  8) & 0xFFu);
        out32[i * 4 + 3] = static_cast<uint8_t>((ctx->state[i] >>  0) & 0xFFu);
    }
}

void ts_sha256_bytes(const void * data, size_t len, uint8_t out32[32]) {
    ts_sha256_ctx_t ctx{};
    ts_sha256_init(&ctx);
    ts_sha256_update(&ctx, data, len);
    ts_sha256_final(&ctx, out32);
}

} // extern "C"

bool ts_usage_profile_save(const char * path, const ts_usage_profile & prof, std::string * err) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    if (!path || path[0] == '\0') {
        return fail("ts_usage_profile_save: empty path");
    }
    if (prof.n_layers == 0 || prof.n_experts == 0) {
        return fail("ts_usage_profile_save: n_layers and n_experts must be > 0");
    }
    size_t total_entries = 0;
    if (!safe_mul_sz(prof.n_layers, prof.n_experts, &total_entries)) {
        return fail("ts_usage_profile_save: n_layers * n_experts overflow");
    }
    if (prof.block_indices.size() != prof.n_layers) {
        return fail("ts_usage_profile_save: block_indices size mismatch");
    }
    if (prof.counts_gen.size() != total_entries) {
        return fail("ts_usage_profile_save: counts_gen size mismatch");
    }
    if (prof.has_prompt_counts && prof.counts_prompt.size() != total_entries) {
        return fail("ts_usage_profile_save: counts_prompt size mismatch");
    }
    if (prof.has_expert_crc &&
        (prof.crc_gu.size() != total_entries || prof.crc_dn.size() != total_entries)) {
        return fail("ts_usage_profile_save: expert_crc size mismatch");
    }

    ts_usage_header_t hdr{};
    std::memcpy(hdr.magic, TS_USAGE_MAGIC, 8);
    hdr.version   = TS_USAGE_VERSION;
    hdr.n_layers  = prof.n_layers;
    hdr.n_experts = prof.n_experts;
    hdr.flags     = (prof.has_prompt_counts ? TS_USAGE_FLAG_HAS_PROMPT_COUNTS : 0u) |
                    (prof.has_expert_crc    ? TS_USAGE_FLAG_HAS_EXPERT_CRC    : 0u);
    hdr.n_tokens  = prof.n_tokens;
    std::memcpy(hdr.model_tensor_digest, prof.model_digest, 32);

    const uint64_t seq = g_tmp_file_seq.fetch_add(1u, std::memory_order_relaxed);
    std::string tmp_path = std::string(path) + ".tmp." + std::to_string(seq);

    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) {
        return fail("ts_usage_profile_save: failed to open temp file for writing: " + tmp_path);
    }

    uint32_t crc = 0u;
    bool ok = write_all_and_crc(fp, &hdr, sizeof(hdr), crc) &&
              write_all_and_crc(fp, prof.block_indices.data(), prof.n_layers * sizeof(uint32_t), crc) &&
              write_all_and_crc(fp, prof.counts_gen.data(), total_entries * sizeof(uint64_t), crc);

    if (ok && prof.has_prompt_counts) {
        ok = write_all_and_crc(fp, prof.counts_prompt.data(), total_entries * sizeof(uint64_t), crc);
    }

    if (ok && prof.has_expert_crc) {
        /* Interleaved { u32 gate_up, u32 down } per Spec §4.3 */
        std::vector<uint32_t> interleaved(total_entries * 2u);
        for (size_t i = 0; i < total_entries; ++i) {
            interleaved[i * 2u + 0u] = prof.crc_gu[i];
            interleaved[i * 2u + 1u] = prof.crc_dn[i];
        }
        ok = write_all_and_crc(fp, interleaved.data(), interleaved.size() * sizeof(uint32_t), crc);
    }

    if (ok) {
        ok = (std::fwrite(&crc, sizeof(crc), 1, fp) == 1);
    }
    if (ok) {
        ok = (std::fflush(fp) == 0);
    }
#if !defined(_WIN32)
    if (ok) {
        (void)::fsync(::fileno(fp));
    }
#endif
    if (std::fclose(fp) != 0) {
        ok = false;
    }

    if (!ok) {
        std::remove(tmp_path.c_str());
        return fail("ts_usage_profile_save: write/flush failed");
    }

#if defined(_WIN32)
    /* Windows std::rename fails if destination exists; remove destination first if present */
    if (std::rename(tmp_path.c_str(), path) != 0) {
        std::remove(path);
        if (std::rename(tmp_path.c_str(), path) != 0) {
            std::remove(tmp_path.c_str());
            return fail(std::string("ts_usage_profile_save: rename failed to ") + path);
        }
    }
#else
    if (std::rename(tmp_path.c_str(), path) != 0) {
        std::remove(tmp_path.c_str());
        return fail(std::string("ts_usage_profile_save: atomic rename failed to ") + path);
    }
#endif
    return true;
}

bool ts_usage_profile_load(const char * path, ts_usage_profile & out, std::string * err) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    if (!path || path[0] == '\0') {
        return fail("ts_usage_profile_load: empty path");
    }

    FILE* fp = std::fopen(path, "rb");
    if (!fp) {
        return fail(std::string("ts_usage_profile_load: failed to open ") + path);
    }

    if (ts_fseek64(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: seek end failed");
    }
    const int64_t fsz64 = ts_ftell64(fp);
    if (fsz64 < static_cast<int64_t>(sizeof(ts_usage_header_t) + sizeof(uint32_t))) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: file too small for TSUSAGE1 header + footer");
    }
    if (ts_fseek64(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: seek start failed");
    }

    const uint64_t file_size = static_cast<uint64_t>(fsz64);
    ts_usage_header_t hdr{};
    if (std::fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: failed reading header");
    }

    if (std::memcmp(hdr.magic, TS_USAGE_MAGIC, 8) != 0) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: invalid magic (expected TSUSAGE1)");
    }
    if (hdr.version != TS_USAGE_VERSION) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: unsupported version " + std::to_string(hdr.version));
    }
    if (hdr.n_layers == 0 || hdr.n_experts == 0) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: invalid zero n_layers or n_experts");
    }
    if ((hdr.flags & ~(TS_USAGE_FLAG_HAS_PROMPT_COUNTS | TS_USAGE_FLAG_HAS_EXPERT_CRC)) != 0u) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: unrecognized flags");
    }

    const uint64_t total_entries_u64 = static_cast<uint64_t>(hdr.n_layers) * static_cast<uint64_t>(hdr.n_experts);
    if (total_entries_u64 > (1ULL << 28)) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: unreasonably large entry count");
    }

    const bool has_prompt = (hdr.flags & TS_USAGE_FLAG_HAS_PROMPT_COUNTS) != 0u;
    const bool has_crc    = (hdr.flags & TS_USAGE_FLAG_HAS_EXPERT_CRC) != 0u;

    const uint64_t layer_table_bytes   = static_cast<uint64_t>(hdr.n_layers) * sizeof(uint32_t);
    const uint64_t counts_gen_bytes    = total_entries_u64 * sizeof(uint64_t);
    const uint64_t counts_prompt_bytes = has_prompt ? (total_entries_u64 * sizeof(uint64_t)) : 0u;
    const uint64_t expert_crc_bytes    = has_crc    ? (total_entries_u64 * 2u * sizeof(uint32_t)) : 0u;

    const uint64_t expected_size =
        sizeof(ts_usage_header_t) + layer_table_bytes + counts_gen_bytes +
        counts_prompt_bytes + expert_crc_bytes + sizeof(uint32_t);

    if (file_size != expected_size) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: file size mismatch (got " +
                    std::to_string(file_size) + ", expected " + std::to_string(expected_size) + ")");
    }

    const size_t body_and_footer = static_cast<size_t>(file_size - sizeof(ts_usage_header_t));
    std::vector<uint8_t> buf(body_and_footer);
    if (std::fread(buf.data(), 1, body_and_footer, fp) != body_and_footer) {
        std::fclose(fp);
        return fail("ts_usage_profile_load: failed reading body/footer");
    }
    std::fclose(fp);

    const size_t body_bytes = body_and_footer - sizeof(uint32_t);
    uint32_t stored_crc = 0u;
    std::memcpy(&stored_crc, buf.data() + body_bytes, sizeof(stored_crc));

    uint32_t calc_crc = ts_crc32c_hw_update(0u, &hdr, sizeof(hdr));
    calc_crc = ts_crc32c_hw_update(calc_crc, buf.data(), body_bytes);
    if (calc_crc != stored_crc) {
        return fail("ts_usage_profile_load: footer CRC32C mismatch");
    }

    ts_usage_profile parsed{};
    parsed.n_layers          = hdr.n_layers;
    parsed.n_experts         = hdr.n_experts;
    parsed.n_tokens          = hdr.n_tokens;
    parsed.has_prompt_counts = has_prompt;
    parsed.has_expert_crc    = has_crc;
    std::memcpy(parsed.model_digest, hdr.model_tensor_digest, 32);

    const size_t total_entries = static_cast<size_t>(total_entries_u64);
    size_t pos = 0;

    parsed.block_indices.resize(hdr.n_layers);
    std::memcpy(parsed.block_indices.data(), buf.data() + pos, static_cast<size_t>(layer_table_bytes));
    pos += static_cast<size_t>(layer_table_bytes);

    parsed.counts_gen.resize(total_entries);
    std::memcpy(parsed.counts_gen.data(), buf.data() + pos, static_cast<size_t>(counts_gen_bytes));
    pos += static_cast<size_t>(counts_gen_bytes);

    if (has_prompt) {
        parsed.counts_prompt.resize(total_entries);
        std::memcpy(parsed.counts_prompt.data(), buf.data() + pos, static_cast<size_t>(counts_prompt_bytes));
        pos += static_cast<size_t>(counts_prompt_bytes);
    }

    if (has_crc) {
        parsed.crc_gu.resize(total_entries);
        parsed.crc_dn.resize(total_entries);
        for (size_t i = 0; i < total_entries; ++i) {
            std::memcpy(&parsed.crc_gu[i], buf.data() + pos, sizeof(uint32_t));
            pos += sizeof(uint32_t);
            std::memcpy(&parsed.crc_dn[i], buf.data() + pos, sizeof(uint32_t));
            pos += sizeof(uint32_t);
        }
    }

    out = std::move(parsed);
    return true;
}

void ts_select_experts_by_hits_per_byte(
    const std::vector<ts_expert_candidate> & cands,
    uint64_t                                 pin_budget_bytes,
    uint64_t                                 warm_budget_bytes,
    std::vector<uint8_t> &                   out_tier)
{
    const size_t n = cands.size();
    out_tier.assign(n, 0u);
    if (n == 0) return;

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0u);

    std::sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
        const ts_expert_candidate& a = cands[ia];
        const ts_expert_candidate& b = cands[ib];
        const bool a_valid = (a.bytes > 0u);
        const bool b_valid = (b.bytes > 0u);
        if (a_valid != b_valid) {
            return a_valid; /* Valid candidates before invalid 0-byte ones */
        }
        if (a_valid && b_valid) {
#if defined(__SIZEOF_INT128__)
            __extension__ using ts_u128_t = unsigned __int128;
            const ts_u128_t lhs = static_cast<ts_u128_t>(a.count) * static_cast<ts_u128_t>(b.bytes);
            const ts_u128_t rhs = static_cast<ts_u128_t>(b.count) * static_cast<ts_u128_t>(a.bytes);
            if (lhs != rhs) {
                return lhs > rhs;
            }
#else
            const double sa = static_cast<double>(a.count) / static_cast<double>(a.bytes);
            const double sb = static_cast<double>(b.count) / static_cast<double>(b.bytes);
            if (sa != sb) {
                return sa > sb;
            }
#endif
        }
        if (a.layer_idx != b.layer_idx) return a.layer_idx < b.layer_idx;
        if (a.expert_id != b.expert_id) return a.expert_id < b.expert_id;
        return ia < ib;
    });

    uint64_t pin_used  = 0u;
    uint64_t warm_used = 0u;
    for (size_t idx : order) {
        const ts_expert_candidate& c = cands[idx];
        if (c.bytes == 0u) continue;
        if (c.bytes <= pin_budget_bytes - pin_used) {
            out_tier[idx] = 2u; /* pinned */
            pin_used += c.bytes;
        } else if (c.bytes <= warm_budget_bytes - warm_used) {
            out_tier[idx] = 1u; /* warm arena */
            warm_used += c.bytes;
        } else {
            out_tier[idx] = 0u; /* cold */
        }
    }
}
