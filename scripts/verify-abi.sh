#!/usr/bin/env bash
# Verify the frozen TritSpeed v2 Binary ABI:
#   1. Compile-time _Static_assert / static_assert checks in BOTH C11 and C++17
#      for every block struct size, .tses v2 header/index/block struct size and
#      exact field offset (zero implicit padding), TSV5 v2 header size/offsets,
#      and collision-proof GGML type IDs (200..215, COUNT=216).
#   2. Exhaustive mathematical proofs:
#      - 0 / 59,049 errors for TS_LM9 unsigned reciprocal base-9 unpack
#        (both sequential and depth-1 parallel pow9 forms)
#      - 0 / 243 errors for stock TQ1_0 qs (27, 9) mixed-radix unpack
#      - 0 / 81 errors for stock TQ1_0 qh 4-trit unpack
#      - 0 / 65,536 errors for Arm NEON signed-shift odd-radix invariance
#        ((vqdmulhq_s16(s, 9) + 9) >> 1) vs unsigned mulhi(w, 9)
#      - Saturation-free int16 guarantee for non-VNNI AVX2 LUTs (M=61, M=64)
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
inc="$root/kernels/include"
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/ts-verify-abi.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT

cat > "$tmpdir/verify_abi.c" << 'EOF'
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#include "tritspeed_common.h"

/* ---- Type ID & range checks ---- */
TS_STATIC_ASSERT(TS_GGML_TYPE_TQ1_0     == 34,  "TQ1_0 must reuse mainline ID 34");
TS_STATIC_ASSERT(TS_GGML_TYPE_TS_LM9    == 200, "TS_LM9 must be ID 200");
TS_STATIC_ASSERT(TS_GGML_TYPE_TS_LM16   == 201, "TS_LM16 must be ID 201");
TS_STATIC_ASSERT(TS_GGML_TYPE_TS_TP2_0  == 202, "TS_TP2_0 must be ID 202");
TS_STATIC_ASSERT(TS_GGML_TYPE_TS_PTQ1_0 == 203, "TS_PTQ1_0 must be ID 203");
TS_STATIC_ASSERT(TS_GGML_TYPE_TS_PTQ2_0 == 204, "TS_PTQ2_0 must be ID 204");
TS_STATIC_ASSERT(TS_GGML_TYPE_TS_V5_PLE == 205, "TS_V5_PLE must be ID 205");
TS_STATIC_ASSERT(TS_GGML_TYPE_TS_TQ2_0  == 206, "TS_TQ2_0 must be ID 206");
TS_STATIC_ASSERT(TS_GGML_TYPE_COUNT     == 216, "GGML_TYPE_COUNT must be 216");
TS_STATIC_ASSERT(TS_GGML_TYPE_TS_LM9    >= TS_GGML_TYPE_PRIVATE_MIN &&
                 TS_GGML_TYPE_TS_TQ2_0  <= TS_GGML_TYPE_PRIVATE_MAX, "private IDs out of 200..215 range");

/* ---- Block struct layout & offset checks ---- */
TS_STATIC_ASSERT(sizeof(ts_block_tq1_0_t)   == 54,  "block_tq1_0 size");
TS_STATIC_ASSERT(offsetof(ts_block_tq1_0_t, qh) == 48, "block_tq1_0.qh offset");
TS_STATIC_ASSERT(offsetof(ts_block_tq1_0_t, d)  == 52, "block_tq1_0.d offset");

TS_STATIC_ASSERT(sizeof(ts_block_ts_lm9_t)  == 106, "block_ts_lm9 size");
TS_STATIC_ASSERT(offsetof(ts_block_ts_lm9_t, qs) == 0,   "block_ts_lm9.qs offset");
TS_STATIC_ASSERT(offsetof(ts_block_ts_lm9_t, qh) == 96,  "block_ts_lm9.qh offset");
TS_STATIC_ASSERT(offsetof(ts_block_ts_lm9_t, d)  == 104, "block_ts_lm9.d offset");

TS_STATIC_ASSERT(sizeof(ts_block_ts_lm16_t) == 130, "block_ts_lm16 size");
TS_STATIC_ASSERT(offsetof(ts_block_ts_lm16_t, qs) == 0,   "block_ts_lm16.qs offset");
TS_STATIC_ASSERT(offsetof(ts_block_ts_lm16_t, d)  == 128, "block_ts_lm16.d offset");

TS_STATIC_ASSERT(sizeof(ts_block_tp2_0_t)   == 68,  "block_tp2_0 size");
TS_STATIC_ASSERT(sizeof(ts_block_ptq1_0_t)  == 28,  "block_ptq1_0 size");
TS_STATIC_ASSERT(sizeof(ts_block_ptq2_0_t)  == 56,  "block_ptq2_0 size");

TS_STATIC_ASSERT(sizeof(ts_block_ts_tq2_0_t)     == 108, "block_ts_tq2_0 size");
TS_STATIC_ASSERT(offsetof(ts_block_ts_tq2_0_t, qs1) == 0,   "block_ts_tq2_0.qs1 offset");
TS_STATIC_ASSERT(offsetof(ts_block_ts_tq2_0_t, qh1) == 48,  "block_ts_tq2_0.qh1 offset");
TS_STATIC_ASSERT(offsetof(ts_block_ts_tq2_0_t, qs2) == 52,  "block_ts_tq2_0.qs2 offset");
TS_STATIC_ASSERT(offsetof(ts_block_ts_tq2_0_t, qh2) == 100, "block_ts_tq2_0.qh2 offset");
TS_STATIC_ASSERT(offsetof(ts_block_ts_tq2_0_t, d1)  == 104, "block_ts_tq2_0.d1 offset");
TS_STATIC_ASSERT(offsetof(ts_block_ts_tq2_0_t, d2)  == 106, "block_ts_tq2_0.d2 offset");

/* ---- .tses v2 struct sizes & zero-padding offset checks ---- */
TS_STATIC_ASSERT(sizeof(ts_ssd_store_header_t) == 128, "ts_ssd_store_header_t size");
TS_STATIC_ASSERT(offsetof(ts_ssd_store_header_t, align_bytes)   == 96,  "store_header.align_bytes offset");
TS_STATIC_ASSERT(offsetof(ts_ssd_store_header_t, crc_mode)      == 100, "store_header.crc_mode offset");
TS_STATIC_ASSERT(offsetof(ts_ssd_store_header_t, index_crc32c)  == 120, "store_header.index_crc32c offset");
TS_STATIC_ASSERT(offsetof(ts_ssd_store_header_t, header_crc32c) == 124, "store_header.header_crc32c offset");

TS_STATIC_ASSERT(sizeof(ts_ssd_index_entry_t) == 64, "ts_ssd_index_entry_t size");
TS_STATIC_ASSERT(offsetof(ts_ssd_index_entry_t, file_offset)        == 8,  "index_entry.file_offset offset");
TS_STATIC_ASSERT(offsetof(ts_ssd_index_entry_t, popularity_rank)    == 40, "index_entry.popularity_rank offset");
TS_STATIC_ASSERT(offsetof(ts_ssd_index_entry_t, shadow_block_bytes) == 44, "index_entry.shadow_block_bytes offset");
TS_STATIC_ASSERT(offsetof(ts_ssd_index_entry_t, shadow_file_offset) == 48, "index_entry.shadow_file_offset offset");

TS_STATIC_ASSERT(sizeof(ts_expert_block_header_t) == 256, "ts_expert_block_header_t size");
TS_STATIC_ASSERT(offsetof(ts_expert_block_header_t, checksum_crc32c)    == 36,  "block_header.checksum_crc32c offset");
TS_STATIC_ASSERT(offsetof(ts_expert_block_header_t, align_bytes)        == 60,  "block_header.align_bytes offset");
TS_STATIC_ASSERT(offsetof(ts_expert_block_header_t, packed_offset)      == 64,  "block_header.packed_offset offset");
TS_STATIC_ASSERT(offsetof(ts_expert_block_header_t, shadow_file_offset) == 208, "block_header.shadow_file_offset offset");
TS_STATIC_ASSERT(offsetof(ts_expert_block_header_t, shadow_block_bytes) == 216, "block_header.shadow_block_bytes offset");

/* ---- TSV5PLE2 v2 header size & offset checks (exact match to PR 6 write_tsv5_v2) ---- */
TS_STATIC_ASSERT(sizeof(ts_tsv5_ple2_header_t) == 128, "ts_tsv5_ple2_header_t size");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, n_rows)        == 16,  "tsv5_ple2.n_rows offset");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, off_plan)      == 48,  "tsv5_ple2.off_plan offset");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, off_q)         == 64,  "tsv5_ple2.off_q offset");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, off_ckpt)      == 80,  "tsv5_ple2.off_ckpt offset");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, off_pay)       == 88,  "tsv5_ple2.off_pay offset");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, off_l2_ids)    == 104, "tsv5_ple2.off_l2_ids offset");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, off_l2_pay)    == 112, "tsv5_ple2.off_l2_pay offset");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, header_crc32c) == 120, "tsv5_ple2.header_crc32c offset");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, body_crc32c)   == 124, "tsv5_ple2.body_crc32c offset");

/* Exact software model of Arm NEON vqdmulhq_s16(int16_t a, int16_t b) */
static inline int16_t neon_vqdmulh_s16(int16_t a, int16_t b) {
    int32_t prod = 2 * (int32_t)a * (int32_t)b;
    if (prod == (int32_t)0x80000000u) return 32767;
    return (int16_t)(prod >> 16);
}

int main(void) {
    int lm9_err = 0;
    const uint32_t pow9[5] = { 1u, 9u, 81u, 729u, 6561u };

    /* 1. Exhaustive 0 / 59,049 TS_LM9 pack/unpack proof (sequential + depth-1 parallel) */
    for (uint32_t v = 0; v < 59049u; ++v) {
        uint8_t d[5];
        uint32_t tmp = v;
        for (int n = 4; n >= 0; --n) {
            d[n] = (uint8_t)(tmp % 9u);
            tmp /= 9u;
        }
        uint16_t q = ts_lm9_pack5(d[0], d[1], d[2], d[3], d[4]);
        uint8_t seq[5];
        ts_lm9_unpack5(q, seq);
        for (int n = 0; n < 5; ++n) {
            uint8_t par = (uint8_t)(((((uint32_t)q * pow9[n]) & 0xFFFFu) * 9u) >> 16);
            if (seq[n] != d[n] || par != d[n]) {
                ++lm9_err;
                break;
            }
        }
    }

    /* 2. Exhaustive 0 / 243 stock TQ1_0 qs (27, 9) mixed-radix warp-LUT proof */
    int tq1_243_err = 0;
    for (uint32_t v = 0; v < 243u; ++v) {
        uint8_t t[5];
        uint32_t tmp = v;
        for (int n = 4; n >= 0; --n) {
            t[n] = (uint8_t)(tmp % 3u);
            tmp /= 3u;
        }
        uint8_t q = ts_tq1_0_pack5(t[0], t[1], t[2], t[3], t[4]);
        uint32_t w = (uint32_t)q << 24;
        uint32_t d012 = (uint32_t)(((uint64_t)w * 27u) >> 32);
        w *= 27u;
        uint32_t d34  = (uint32_t)(((uint64_t)w * 9u) >> 32);

        uint32_t ref012 = (uint32_t)t[0] * 9u + (uint32_t)t[1] * 3u + (uint32_t)t[2];
        uint32_t ref34  = (uint32_t)t[3] * 3u + (uint32_t)t[4];
        if (d012 != ref012 || d34 != ref34) {
            ++tq1_243_err;
        }
    }

    /* 3. Exhaustive 0 / 81 stock TQ1_0 qh 4-trit unpack proof */
    int tq1_81_err = 0;
    for (uint32_t v = 0; v < 81u; ++v) {
        uint8_t t[4];
        uint32_t tmp = v;
        for (int n = 3; n >= 0; --n) {
            t[n] = (uint8_t)(tmp % 3u);
            tmp /= 3u;
        }
        uint8_t q = ts_tq1_0_pack4(t[0], t[1], t[2], t[3]);
        uint32_t w = (uint32_t)q;
        int bad = 0;
        for (int n = 0; n < 4; ++n) {
            uint32_t p = w * 3u;
            uint8_t dec = (uint8_t)(p >> 8);
            if (dec != t[n]) bad = 1;
            w = p & 0xFFu;
        }
        tq1_81_err += bad;
    }

    /* 4. Exhaustive 0 / 65,536 Arm NEON odd-radix signed-shift invariance proof */
    int neon_err = 0;
    for (uint32_t q_u32 = 0; q_u32 < 65536u; ++q_u32) {
        uint16_t wu = (uint16_t)q_u32;
        int16_t  ws = (int16_t)(wu ^ 0x8000u); /* single XOR at load; 0 XORs in 5-step loop */
        int bad = 0;
        for (int step = 0; step < 5; ++step) {
            uint16_t du = (uint16_t)(((uint32_t)wu * 9u) >> 16);
            int16_t  ds = (int16_t)((neon_vqdmulh_s16(ws, 9) + 9) >> 1);
            if ((int32_t)du != (int32_t)ds) {
                bad = 1;
                break;
            }
            wu = (uint16_t)(wu * 9u);
            ws = (int16_t)((uint16_t)ws * 9u);
        }
        neon_err += bad;
    }

    /* 5. Non-VNNI AVX2 vpmaddubsw saturation-free guarantee (M=61, M=64) */
    int max_pair_lm9_m61  = 2 * (2 * TS_LM9_LUT_I8_M61[8])   * 127;
    int max_pair_lm16_m64 = 2 * (2 * TS_LM16_LUT_I8_M64[15]) * 127;
    int sat_err = (max_pair_lm9_m61 > 32767) || (max_pair_lm16_m64 > 32767);

    printf("tritspeed v2 ABI verification:\n");
    printf("  block sizes: TQ1_0=%zu TS_LM9=%zu TS_LM16=%zu TP2_0=%zu PTQ1_0=%zu PTQ2_0=%zu\n",
           sizeof(ts_block_tq1_0_t), sizeof(ts_block_ts_lm9_t), sizeof(ts_block_ts_lm16_t),
           sizeof(ts_block_tp2_0_t), sizeof(ts_block_ptq1_0_t), sizeof(ts_block_ptq2_0_t));
    printf("  store/header sizes: tses_store=%zu tses_idx=%zu tses_blk=%zu tsv5_ple2=%zu\n",
           sizeof(ts_ssd_store_header_t), sizeof(ts_ssd_index_entry_t),
           sizeof(ts_expert_block_header_t), sizeof(ts_tsv5_ple2_header_t));
    printf("  TS_LM9 base-9 reciprocal:     %d / 59049 errors\n", lm9_err);
    printf("  TQ1_0 qs (27,9) warp-LUT:     %d / 243 errors\n", tq1_243_err);
    printf("  TQ1_0 qh 4-trit reciprocal:   %d / 81 errors\n", tq1_81_err);
    printf("  Arm NEON bias-invariance:     %d / 65536 errors\n", neon_err);
    printf("  AVX2 saturation-free bounds:  LM9_M61=%d<=32767 LM16_M64=%d<=32767 (err=%d)\n",
           max_pair_lm9_m61, max_pair_lm16_m64, sat_err);

    if (lm9_err || tq1_243_err || tq1_81_err || neon_err || sat_err) {
        fprintf(stderr, "ABI VERIFICATION FAILED\n");
        return 1;
    }
    printf("ALL ABI STATIC ASSERTS AND EXHAUSTIVE PROOFS PASSED (0 errors).\n");
    return 0;
}
EOF

cp "$tmpdir/verify_abi.c" "$tmpdir/verify_abi.cpp"

CC=${CC:-cc}
CXX=${CXX:-c++}

echo "[1/2] Compiling and running C11 ABI verification..."
"$CC" -std=c11 -O2 -Wall -Wextra -Werror -I"$inc" "$tmpdir/verify_abi.c" -lm -o "$tmpdir/verify_abi_c"
"$tmpdir/verify_abi_c"

echo "[2/2] Compiling and running C++17 ABI verification..."
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -I"$inc" "$tmpdir/verify_abi.cpp" -lm -o "$tmpdir/verify_abi_cxx"
"$tmpdir/verify_abi_cxx"
