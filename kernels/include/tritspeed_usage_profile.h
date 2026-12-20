#ifndef TRITSPEED_USAGE_PROFILE_H
#define TRITSPEED_USAGE_PROFILE_H

#include "tritspeed_common.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * TritSpeed Expert Usage Profile Sidecar (`TSUSAGE1` v1)
 *
 * Exact binary layout (little-endian):
 *   header (64 B):
 *     magic[8]               = "TSUSAGE1"
 *     version                = 1 (u32)
 *     n_layers               = MoE layer count (u32)
 *     n_experts              = experts per layer (u32)
 *     flags                  = bit 0: has_prompt_counts, bit 1: has_expert_crc (u32)
 *     n_tokens               = total tokens profiled (u64)
 *     model_tensor_digest[32]= SHA-256 over router tensor bytes
 *   layer table:   n_layers * u32 block_index
 *   counts:        n_layers * n_experts * u64 (generation-style picks)
 *   counts_prompt: n_layers * n_experts * u64 (optional; if flags & 1)
 *   expert_crc:    n_layers * n_experts * { u32 gate_up, u32 down } (optional; if flags & 2)
 *   footer:        u32 crc32c over all preceding bytes
 * ========================================================================== */

#define TS_USAGE_MAGIC                   "TSUSAGE1"
#define TS_USAGE_VERSION                 1u
#define TS_USAGE_FLAG_HAS_PROMPT_COUNTS  (1u << 0)
#define TS_USAGE_FLAG_HAS_EXPERT_CRC     (1u << 1)

typedef struct {
    char     magic[8];                /* offset  0..7:  "TSUSAGE1" */
    uint32_t version;                 /* offset  8..11: 1 */
    uint32_t n_layers;                /* offset 12..15: MoE layers */
    uint32_t n_experts;               /* offset 16..19: experts per layer */
    uint32_t flags;                   /* offset 20..23: TS_USAGE_FLAG_* */
    uint64_t n_tokens;                /* offset 24..31: tokens profiled */
    uint8_t  model_tensor_digest[32]; /* offset 32..63: SHA-256 over router bytes */
} ts_usage_header_t;                  /* EXACTLY 64 bytes */

TS_STATIC_ASSERT(sizeof(ts_usage_header_t) == 64, "ts_usage_header_t must be 64 bytes");
TS_STATIC_ASSERT(offsetof(ts_usage_header_t, n_tokens) == 24, "ts_usage_header_t.n_tokens must be at 24");
TS_STATIC_ASSERT(offsetof(ts_usage_header_t, model_tensor_digest) == 32, "ts_usage_header_t.model_tensor_digest must be at 32");

/* Hardware-accelerated CRC32C (SSE4.2 / ARMv8 CRC32C with Castagnoli scalar fallback) */
uint32_t ts_crc32c_bytes(const void * data, size_t len);

/* Self-contained FIPS 180-4 SHA-256 (zero external OpenSSL dependency) */
typedef struct {
    uint32_t state[8];
    uint64_t bit_count;
    uint8_t  buf[64];
    size_t   buf_len;
} ts_sha256_ctx_t;

void ts_sha256_init(ts_sha256_ctx_t * ctx);
void ts_sha256_update(ts_sha256_ctx_t * ctx, const void * data, size_t len);
void ts_sha256_final(ts_sha256_ctx_t * ctx, uint8_t out32[32]);
void ts_sha256_bytes(const void * data, size_t len, uint8_t out32[32]);

#ifdef __cplusplus
} /* extern "C" */

#include <string>
#include <vector>

struct ts_usage_profile {
    uint32_t n_layers{0};
    uint32_t n_experts{0};
    uint64_t n_tokens{0};
    uint8_t  model_digest[32]{};
    std::vector<uint32_t> block_indices;
    std::vector<uint64_t> counts_gen;
    std::vector<uint64_t> counts_prompt;
    std::vector<uint32_t> crc_gu;
    std::vector<uint32_t> crc_dn;
    bool has_prompt_counts{false};
    bool has_expert_crc{false};
};

/* Load and validate a TSUSAGE1 sidecar file (magic, version, exact file size, footer CRC32C). */
bool ts_usage_profile_load(const char * path, ts_usage_profile & out, std::string * err = nullptr);

/* Atomically save a TSUSAGE1 sidecar file (write temp + flush/fsync + rename). */
bool ts_usage_profile_save(const char * path, const ts_usage_profile & prof, std::string * err = nullptr);

struct ts_expert_candidate {
    uint32_t layer_idx{0};
    uint32_t expert_id{0};
    uint64_t count{0};
    uint64_t bytes{0};
    uint8_t  gear_gu{0};
    uint8_t  gear_dn{0};
};

/* Deterministically score experts by hits/byte (count / bytes) with (layer_idx, expert_id)
 * tie-break and greedily assign residency tiers:
 *   2 = pinned (up to pin_budget_bytes)
 *   1 = warm arena (up to warm_budget_bytes)
 *   0 = cold (on SSD)
 */
void ts_select_experts_by_hits_per_byte(
    const std::vector<ts_expert_candidate> & cands,
    uint64_t                                 pin_budget_bytes,
    uint64_t                                 warm_budget_bytes,
    std::vector<uint8_t> &                   out_tier);

#endif /* __cplusplus */

#endif /* TRITSPEED_USAGE_PROFILE_H */
