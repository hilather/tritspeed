#ifndef TRITSPEED_COMMON_H
#define TRITSPEED_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * TritSpeed v2 Frozen Binary ABI (llama.cpp b13085+ / Qwen4-35B-A3B Champion)
 *
 * All multi-byte integers and IEEE-754 floats (fp16, fp32) are little-endian.
 * ========================================================================== */

#define TS_ABI_VERSION              2u
#define TS_GGUF_FORMAT_VERSION      2u
#define TS_GGUF_ALIGNMENT_DEFAULT   16384u  /* 16 KiB: exact Apple Silicon VM page + zero expert padding */

/* --------------------------------------------------------------------------
 * Collision-Proof Private GGML / GGUF Type IDs (200..215, GGML_TYPE_COUNT=216)
 *
 * Mainline llama.cpp b13085 ends at GGML_TYPE_F8_E4M3 = 43 (COUNT = 44), and
 * ik_llama.cpp occupies 100..199. TritSpeed v2 reserves 200..215 (~19 KiB
 * static trait table) and ALWAYS embeds `tritspeed.type_registry` JSON in
 * GGUF headers for hard-fail validation on load.
 * -------------------------------------------------------------------------- */
#define TS_GGML_TYPE_PRIVATE_MIN    200
#define TS_GGML_TYPE_PRIVATE_MAX    215
#define TS_GGML_TYPE_COUNT          216

#define TS_GGML_TYPE_TQ1_0          34   /* Mainline stock reuse! QK=256,  54 B = 1.6875 bpw */
#define TS_GGML_TYPE_TS_LM9         200  /* QK=256, 106 B = 3.3125 bpw: unsigned base-9 (48*u16) + 16 nibbles (8*u8) + raw fp16 d */
#define TS_GGML_TYPE_TS_LM16        201  /* QK=256, 130 B = 4.0625 bpw: 8x32 split-half nibbles (128*u8) + raw fp16 d */
#define TS_GGML_TYPE_TS_TP2_0       202  /* Legacy compat: QK=128, 68 B = 4.2500 bpw (2-plane 2-bit ternary) */
#define TS_GGML_TYPE_TS_PTQ1_0      203  /* First-class 128-wide ternary (PLE n-gram & 0.5B): QK=128, 28 B = 1.7500 bpw */
#define TS_GGML_TYPE_TS_PTQ2_0      204  /* First-class 2-plane 128-wide ternary (PLE / MoE): QK=128, 56 B = 3.5000 bpw */
#define TS_GGML_TYPE_TS_V5_PLE      205  /* Variable-rate Table v5.4 ternary PLE marker for GGUF / TSV5 v2 */
#define TS_GGML_TYPE_TS_TQ2_0       206  /* First-class 2-plane 256-wide ternary (MiniCPM5 MoE): QK=256, 108 B = 3.3750 bpw */

/* Legacy macro aliases pointing to safe v2 IDs (never colliding 44..46) */
#define TS_GGML_TYPE_TP2_0          TS_GGML_TYPE_TS_TP2_0
#define TS_GGML_TYPE_PTQ1_0         TS_GGML_TYPE_TS_PTQ1_0
#define TS_GGML_TYPE_PTQ2_0         TS_GGML_TYPE_TS_PTQ2_0

/* Block group sizes (QK) and exact byte sizes */
#define TS_QK_TQ1_0                 256
#define TS_QK_TS_LM9                256
#define TS_QK_TS_LM16               256
#define TS_QK_TP2_0                 128
#define TS_QK_PTQ1_0                128
#define TS_QK_PTQ2_0                128
#define TS_QK_TS_TQ2_0              256

#define TS_BLOCK_TQ1_0_BYTES        54
#define TS_BLOCK_TS_LM9_BYTES       106
#define TS_BLOCK_TS_LM16_BYTES      130
#define TS_BLOCK_TP2_0_BYTES        68
#define TS_BLOCK_PTQ1_0_BYTES       28
#define TS_BLOCK_PTQ2_0_BYTES       56
#define TS_BLOCK_TS_TQ2_0_BYTES     108

#define TS_GGUF_TYPE_REGISTRY_JSON \
    "{\"TQ1_0\":{\"id\":34,\"qk\":256,\"bytes\":54}," \
    "\"TS_LM9\":{\"id\":200,\"qk\":256,\"bytes\":106}," \
    "\"TS_LM16\":{\"id\":201,\"qk\":256,\"bytes\":130}," \
    "\"TS_TP2_0\":{\"id\":202,\"qk\":128,\"bytes\":68}," \
    "\"TS_PTQ1_0\":{\"id\":203,\"qk\":128,\"bytes\":28}," \
    "\"TS_PTQ2_0\":{\"id\":204,\"qk\":128,\"bytes\":56}," \
    "\"TS_V5_PLE\":{\"id\":205,\"qk\":128,\"bytes\":0}," \
    "\"TS_TQ2_0\":{\"id\":206,\"qk\":256,\"bytes\":108}}"

/* --------------------------------------------------------------------------
 * Canonical On-Disk / In-Memory Quantized Block Structs
 *
 * CRITICAL INVARIANT — RAW UNSCALED FP16 `d`:
 *   The on-disk `uint16_t d` field in `ts_block_ts_lm9_t` and `ts_block_ts_lm16_t`
 *   MUST ALWAYS store the RAW, UNSCALED FP16 group scale verbatim!
 *   NEVER pre-divide or pre-scale `d` by any Int8-grid constant (e.g. M=81, M=61,
 *   M=127, M=64): small scales (d <= 1e-3) would underflow into FP16 subnormals
 *   (< 6.1e-5), causing 0.8-1.4% precision loss or silent FTZ on CUDA/Metal and
 *   breaking exact TRITSPEED_FAST=0 parity. Always apply the FP32 LUT scale
 *   `alpha` once in FP32 at the K-loop epilogue.
 * -------------------------------------------------------------------------- */
#pragma pack(push, 1)

/* Mainline stock GGML_TYPE_TQ1_0 (ID=34, QK=256, 54 B = 1.6875 bpw) */
typedef struct {
    uint8_t  qs[48]; /* 48 bytes: 5 trits/byte (240 w), unsigned reciprocal base-3: q = (v*256 + 242)/243 */
    uint8_t  qh[4];  /*  4 bytes: 4 trits/byte ( 16 w), unsigned reciprocal base-3: q = (v*256 + 80)/81 */
    uint16_t d;      /*  2 bytes: RAW UNSCALED fp16 scale (LE) */
} ts_block_tq1_0_t;  /* TOTAL = 54 bytes */

/* Canonical GGML_TYPE_TS_LM9 (ID=200, QK=256, 106 B = 3.3125 bpw)
 *   - qs[ 0..31] (64 B = 4x uint4 / 2x AVX2 / 4x NEON): w[m + 32*n]       for m in 0..31, n in 0..4 (160 w)
 *   - qs[32..47] (32 B = 2x uint4 / 1x AVX2 / 2x NEON): w[160 + m + 16*n] for m in 0..15, n in 0..4 ( 80 w)
 *   - UNSIGNED reciprocal-scaled base-9 word: q = (v * 65536 + 59048) / 59049  (verified 0/59,049 errors!)
 *     where v = d0*9^4 + d1*9^3 + d2*9^2 + d3*9 + d4, d_n in {0..8}.
 *   - qh[j] & 0x0F -> w[240 + j], qh[j] >> 4 -> w[248 + j] for j in 0..7 (16 w, ZERO mulhi!)
 *   - d: RAW UNSCALED fp16 scale (LE) — NEVER pre-bake Int8-grid scaling!
 */
typedef struct {
    uint16_t qs[48]; /* 96 bytes (exact 16-byte SIMD / uint4 multiple) */
    uint8_t  qh[8];  /*  8 bytes (split-half 4-bit nibble tail, values 0..8) */
    uint16_t d;      /*  2 bytes: RAW UNSCALED fp16 scale (LE) */
} ts_block_ts_lm9_t; /* TOTAL = 106 bytes */

/* Canonical GGML_TYPE_TS_LM16 (ID=201, QK=256, 130 B = 4.0625 bpw)
 *   - 8 x 32-weight split-half nibble sub-groups matching Q4_0 / IQ4_NL:
 *     sub-group g in 0..7, j in 0..15:
 *       qs[16*g + j] & 0x0F -> w[32*g + j],
 *       qs[16*g + j] >> 4   -> w[32*g + 16 + j]
 *   - d: RAW UNSCALED fp16 scale (LE) — NEVER pre-bake Int8-grid scaling!
 */
typedef struct {
    uint8_t  qs[128]; /* 128 bytes (exact 8x uint4 / 4x AVX2 / 8x NEON) */
    uint16_t d;       /*   2 bytes: RAW UNSCALED fp16 scale (LE) */
} ts_block_ts_lm16_t; /* TOTAL = 130 bytes */

typedef struct {
    uint16_t d1;                      /* fp16 scale plane 1 (LE) */
    uint16_t d2;                      /* fp16 scale plane 2 (LE) */
    uint8_t  qs1[TS_QK_TP2_0 / 4];    /* 32 bytes: 4 trits/byte, code = trit + 1 in {0,1,2} */
    uint8_t  qs2[TS_QK_TP2_0 / 4];    /* 32 bytes: 4 trits/byte, code = trit + 1 in {0,1,2} */
} ts_block_tp2_0_t;                   /* TOTAL = 68 bytes */

typedef struct {
    uint8_t  qs[26]; /* bytes 0-15: 16x5 trits (0..79); 16-23: 8x5 (80..119); 24-25: 2x4 (120..127) */
    uint16_t d;      /* bytes 26-27: RAW UNSCALED fp16 scale (LE) */
} ts_block_ptq1_0_t; /* TOTAL = 28 bytes */

typedef struct {
    ts_block_ptq1_0_t p1;
    ts_block_ptq1_0_t p2;
} ts_block_ptq2_0_t; /* TOTAL = 56 bytes */

/* First-class 2-plane 256-wide ternary with independent fp16 scales (MiniCPM5 MoE, 4B-aligned) */
typedef struct {
    uint8_t  qs1[48]; /* plane 1: 5 trits/byte (240 w) */
    uint8_t  qh1[4];  /* plane 1: 4 trits/byte ( 16 w) */
    uint8_t  qs2[48]; /* plane 2: 5 trits/byte (240 w) */
    uint8_t  qh2[4];  /* plane 2: 4 trits/byte ( 16 w) */
    uint16_t d1;      /* plane 1 fp16 scale (LE, offset 104, 4-byte aligned) */
    uint16_t d2;      /* plane 2 fp16 scale (LE, offset 106) */
} ts_block_ts_tq2_0_t; /* TOTAL = 108 bytes */

#pragma pack(pop)

/* --------------------------------------------------------------------------
 * Canonical Codebooks (FP32) & Verified Int8-Grid LUTs
 *
 * Remember: NEVER bake `TS_*_ALPHA_*` into on-disk `fp16 d`! Apply `alpha`
 * once in FP32 at the K-loop epilogue after integer dot accumulation.
 * -------------------------------------------------------------------------- */

/* Canonical 9-level symmetric N(0,1) Gaussian Lloyd-Max codebook */
static const float TS_LM9_CB_F32[9] = {
    -2.2515f, -1.4738f, -0.9171f, -0.4424f, 0.0f,
     0.4424f,  0.9171f,  1.4738f,  2.2515f
};

/* Optional pure 2-plane balanced-ternary codebook (t1 + 0.33*t2) via GGUF metadata */
static const float TS_T2P_R33_CB_F32[9] = {
    -1.33f, -1.00f, -0.67f, -0.33f, 0.0f,
     0.33f,  0.67f,  1.00f,  1.33f
};

/* Canonical 16-level symmetric N(0,1) Gaussian Lloyd-Max codebook (Max 1960, SQNR = 20.22 dB) */
static const float TS_LM16_CB_F32[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

/* Int8-Grid LUT for TS_LM9 — VNNI vpdpbusd / Arm vdotq_s32 / i8mm / CUDA __dp4a (M=81)
 * Exact LS rel L2 = 0.0841%, SQNR delta = -0.00009 dB. */
static const int8_t TS_LM9_LUT_I8_M81[9] = {
    -81, -53, -33, -16, 0, 16, 33, 53, 81
};
#define TS_LM9_ALPHA_M81_F32        0.027795203f  /* LS-optimal sum(c*q)/sum(q^2); applied in FP32 epilogue ONLY */

/* Int8-Grid LUT for TS_LM9 — Legacy non-VNNI AVX2 vpmaddubsw (M=61, SATURATION-FREE!)
 * Max shifted-u8 * s8 pairwise sum = 2 * (2*61) * 127 = 30,988 <= 32,767 (int16_t max). */
static const int8_t TS_LM9_LUT_I8_M61[9] = {
    -61, -40, -25, -12, 0, 12, 25, 40, 61
};
#define TS_LM9_ALPHA_M61_F32        0.036868604f  /* LS-optimal sum(c*q)/sum(q^2); applied in FP32 epilogue ONLY */

/* Int8-Grid LUT for TS_LM16 — VNNI / Arm dotprod / i8mm / CUDA __dp4a (M=127) */
static const int8_t TS_LM16_LUT_I8_M127[16] = {
    -127, -96, -75, -58, -44, -31, -18, -6,
       6,  18,  31,  44,  58,  75,  96, 127
};
#define TS_LM16_ALPHA_M127_F32      0.021533250f  /* LS-optimal sum(c*q)/sum(q^2); applied in FP32 epilogue ONLY */

/* Int8-Grid LUT for TS_LM16 — Legacy non-VNNI AVX2 vpmaddubsw (M=64, SATURATION-FREE!)
 * Max shifted-u8 * s8 pairwise sum = 2 * (2*64) * 127 = 32,512 <= 32,767 (int16_t max). */
static const int8_t TS_LM16_LUT_I8_M64[16] = {
    -64, -48, -38, -29, -22, -15, -9, -3,
      3,   9,  15,  22,  29,  38, 48, 64
};
#define TS_LM16_ALPHA_M64_F32       0.042869580f  /* LS-optimal sum(c*q)/sum(q^2); applied in FP32 epilogue ONLY */

/* --------------------------------------------------------------------------
 * Shared Enums for Packing, Rotation, Dtype, and CRC Modes
 * -------------------------------------------------------------------------- */
typedef enum {
    TS_PACK_2BIT    = 0,  /* 4 trits/byte, code = trit + 1 in {0,1,2}, bits 0-1,2-3,4-5,6-7 */
    TS_PACK_PTQ1_0  = 1,  /* 28 B / 128 trits, 5-trit PTQ1_0 blocks */
    TS_PACK_TQ1_0   = 2,  /* 54 B / 256 trits, mainline stock TQ1_0 blocks */
    TS_PACK_TS_LM9  = 3,  /* 106 B / 256 w, base-9 reciprocal-multiply TS_LM9 blocks */
    TS_PACK_TS_LM16 = 4,  /* 130 B / 256 w, split-half nibble TS_LM16 blocks */
    TS_PACK_PTQ2_0  = 5,  /* 56 B / 128 w, 2-plane PTQ1_0 blocks */
    TS_PACK_V5_PLE  = 6   /* Variable-rate Table v5.4 ternary PLE encoding */
} ts_packing_t;

typedef enum {
    TS_ROT_NONE              = 0, /* No rotation */
    TS_ROT_SIGNED_R128       = 1, /* R = diag(s) * H128 / sqrt(128), sha256 prefix 9131a05cc39c8ea0 */
    TS_ROT_PLAIN_H128        = 2, /* R = H128 / sqrt(128), no sign flip */
    TS_ROT_SIGNED_H2048_S404 = 3, /* Qwen4 expert input:  R = diag(s404) * H2048 / sqrt(2048) */
    TS_ROT_SIGNED_H256_S505  = 4, /* Qwen4 expert middle: R = diag(s505) * H256  / sqrt(256) */
    TS_ROT_PLE_EIGEN128      = 5, /* 128x128 FP32 Gram eigenbasis for qwen4_ngram_v5.py PLE */
    TS_ROT_EXPLICIT_SIGNS    = 6  /* Explicit GGUF I8 sign tensor (zero runtime RNG drift) */
} ts_rotation_t;

typedef enum {
    TS_DTYPE_FP32 = 0,
    TS_DTYPE_FP16 = 1,
    TS_DTYPE_BF16 = 2
} ts_dtype_t;

typedef enum {
    TS_CRC_SCRUB_ON_LOAD = 0, /* Verify CRC32C on load/scrub, skip per-read hot-path CRC */
    TS_CRC_HEADER_ONLY   = 1, /* Verify block header magic/ids/sizes on read */
    TS_CRC_FULL_HOT_PATH = 2  /* Full payload CRC32C on every read (external USB/SD) */
} ts_crc_mode_t;

/* Canonical SHA-256 digests of Qwen4 explicit sign tensors (zero RNG drift) */
#define TS_ROT_IN_2048_S404_SHA256  "e70e9166a770d10d93d7558c65956b102e034f8da1daa9cd38a7ea826fda61df"
#define TS_ROT_MID_256_S505_SHA256  "b668c211262b8d6b6cb414aca07b31dd63239292eaaa6f7ed54ae8c9895bb1f3"

/* Stock R128 sign vector: np.random.RandomState(2).choice([-1, 1], 128)
 * SHA-256: 9131a05cc39c8ea0c13036e1413e46ef6a10a3001611e218367a249e33a27749 */
static const int8_t TS_R128_SIGNS_I8[128] = {
    -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1,  1,  1,  1,
     1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1,  1, -1,
    -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1,  1, -1,
    -1, -1, -1, -1, -1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,
    -1,  1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1,
    -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  1,
    -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1,  1, -1
};

/* --------------------------------------------------------------------------
 * Shared SSD Expert Store (.tses v2) & Block ABI
 *
 * Upgraded in v2:
 *   - Parameterized `align_bytes` (default TS_SSD_ALIGN = 16384 B for Apple
 *     Silicon 16 KiB pages and zero-padding Qwen4 expert slices).
 *   - Exact verified sizes with ZERO implicit struct padding:
 *       sizeof(ts_ssd_store_header_t)    == 128
 *       sizeof(ts_ssd_index_entry_t)     ==  64
 *       sizeof(ts_expert_block_header_t) == 256
 *   - Optional HOBBIT miss-shadow fields (`shadow_file_offset`, `shadow_block_bytes`).
 * -------------------------------------------------------------------------- */
#define TS_SSD_ALIGN_V1        4096u
#define TS_SSD_ALIGN           16384u
#define TS_SSD_STORE_MAGIC_V1  0x3153455354524954ULL  /* "TRITSES1" LE */
#define TS_SSD_STORE_MAGIC_V2  0x3253455354524954ULL  /* "TRITSES2" LE */
#define TS_SSD_STORE_MAGIC     TS_SSD_STORE_MAGIC_V2
#define TS_SSD_BLOCK_MAGIC     0x42455354u            /* "TSEB" LE */
#define TS_SSD_FORMAT_VER_V1   1u
#define TS_SSD_FORMAT_VER      2u
#define TS_MAX_PLANES          3u

/* Store / entry flags */
#define TS_SSD_FLAG_HAS_HOBBIT_SHADOW  (1u << 0)
#define TS_SSD_FLAG_GATE_UP_FUSED      (1u << 1)

typedef struct {
    uint64_t magic;              /* offset   0: TS_SSD_STORE_MAGIC ("TRITSES2") */
    uint32_t version;            /* offset   8: TS_SSD_FORMAT_VER (2) */
    uint32_t header_bytes;       /* offset  12: align_bytes-padded header size (e.g. 16384) */
    uint32_t n_layers;           /* offset  16 */
    uint32_t total_experts;      /* offset  20: sum of experts across layers */
    uint32_t default_packing;    /* offset  24: ts_packing_t */
    uint32_t default_rotation;   /* offset  28: ts_rotation_t */
    uint32_t default_group_size; /* offset  32: e.g. 256 or 128 */
    uint32_t flags;              /* offset  36: TS_SSD_FLAG_* */
    uint64_t index_offset;       /* offset  40: align_bytes-aligned offset to ts_ssd_index_entry_t[] */
    uint64_t index_bytes;        /* offset  48: total bytes of index table */
    uint64_t data_offset;        /* offset  56: align_bytes-aligned offset to first expert block */
    uint8_t  model_sha256[32];   /* offset  64: model digest */
    uint32_t align_bytes;        /* offset  96: block/page alignment in bytes (default 16384; power of 2 >= 4096) */
    uint32_t crc_mode;           /* offset 100: default ts_crc_mode_t */
    uint32_t reserved[4];        /* offset 104..119: must be 0 in v2 */
    uint32_t index_crc32c;       /* offset 120: CRC32C of index table bytes */
    uint32_t header_crc32c;      /* offset 124: CRC32C of bytes [0 .. 124) */
} ts_ssd_store_header_t;         /* EXACTLY 128 bytes */

typedef struct {
    uint32_t layer_id;           /* offset  0 */
    uint32_t expert_id;          /* offset  4 */
    uint64_t file_offset;        /* offset  8: align_bytes-aligned offset in store file */
    uint32_t block_bytes;        /* offset 16: align_bytes-aligned size on disk */
    uint32_t payload_bytes;      /* offset 20: exact unpadded bytes inside block */
    uint32_t checksum_crc32c;    /* offset 24: CRC32C of block[0..payload_bytes) with header crc zeroed */
    uint16_t hidden_dim;         /* offset 28: D */
    uint16_t expert_width;       /* offset 30: I */
    uint16_t group_size;         /* offset 32: e.g. 256 or 128 */
    uint8_t  packing;            /* offset 34: ts_packing_t */
    uint8_t  rotation;           /* offset 35: ts_rotation_t */
    uint8_t  gate_planes;        /* offset 36: 1, 2, or 3 (or 0 for non-plane gear) */
    uint8_t  up_planes;          /* offset 37 */
    uint8_t  down_planes;        /* offset 38 */
    uint8_t  flags;              /* offset 39: TS_SSD_FLAG_* */
    uint32_t popularity_rank;    /* offset 40: offline popularity rank within layer */
    uint32_t shadow_block_bytes; /* offset 44: optional HOBBIT TQ1_0 shadow block size (0 if absent) */
    uint64_t shadow_file_offset; /* offset 48: optional HOBBIT TQ1_0 shadow aligned file offset (0 if absent) */
    uint32_t reserved[2];        /* offset 56..63: must be 0 in v2 */
} ts_ssd_index_entry_t;          /* EXACTLY 64 bytes */

/* Contiguous per-expert block header (placed at offset 0 of every aligned block).
 * All sub-tensor offsets are relative to block start and 64-byte aligned.
 * Projection index: 0 = gate [I, D] (or fused gate_up [2*I, D] if TS_SSD_FLAG_GATE_UP_FUSED),
 *                   1 = up   [I, D] (0 bytes if fused),
 *                   2 = down [D, I].
 * For block-embedded scale formats (PTQ1_0, TQ1_0, TS_LM9, TS_LM16), scale_offset/scale_bytes == 0.
 */
typedef struct {
    uint32_t magic;                            /* offset   0: TS_SSD_BLOCK_MAGIC ("TSEB") */
    uint32_t version;                          /* offset   4: TS_SSD_FORMAT_VER (2) */
    uint32_t layer_id;                         /* offset   8 */
    uint32_t expert_id;                        /* offset  12 */
    uint32_t hidden_dim;                       /* offset  16: D */
    uint32_t expert_width;                     /* offset  20: I */
    uint32_t group_size;                       /* offset  24: G (256 or 128) */
    uint32_t payload_bytes;                    /* offset  28: exact unpadded bytes covered by checksum */
    uint32_t block_bytes;                      /* offset  32: align_bytes-aligned total bytes */
    uint32_t checksum_crc32c;                  /* offset  36: CRC32C of [0..payload_bytes) with this field 0 */
    uint8_t  packing;                          /* offset  40: ts_packing_t */
    uint8_t  rotation;                         /* offset  41: ts_rotation_t */
    uint8_t  proj_planes[3];                   /* offset  42..44: [gate, up, down] planes */
    uint8_t  flags;                            /* offset  45: bit 0 = folded_gain_applied, bit 1 = gate_up_fused */
    uint16_t reserved0;                        /* offset  46..47 */
    float    folded_gain[3];                   /* offset  48..59: Bussgang gain (1.0 if already folded) */
    uint32_t align_bytes;                      /* offset  60..63: block alignment (default 16384) */
    uint32_t packed_offset[3][TS_MAX_PLANES];  /* offset  64..99: byte offset from block start */
    uint32_t packed_bytes[3][TS_MAX_PLANES];   /* offset 100..135 */
    uint32_t scale_offset[3][TS_MAX_PLANES];   /* offset 136..171: 0 for embedded-scale formats */
    uint32_t scale_bytes[3][TS_MAX_PLANES];    /* offset 172..207 */
    uint64_t shadow_file_offset;               /* offset 208..215: optional HOBBIT shadow offset (0 if absent) */
    uint32_t shadow_block_bytes;               /* offset 216..219: optional HOBBIT shadow bytes (0 if absent) */
    uint32_t reserved1[9];                     /* offset 220..255: must be 0 in v2 */
} ts_expert_block_header_t;                    /* EXACTLY 256 bytes */

/* --------------------------------------------------------------------------
 * TSV5 v2 (`TSV5PLE2`) Header Constants & ABI (Table v5.4 Ternary PLE)
 *
 * Canonical 100%-CRC-protected 128-byte header matching PR 6 `write_tsv5_v2()`
 * (`<8sIIQIIIIIIQIIQQQQQQQII`) byte-for-byte for > 4 GiB 160M-row Qwen4 PLE:
 *   - 64-row uint64_t byte-offset checkpoint table (`off_ckpt`, `checkpoint_stride`)
 *   - 128x128 FP32 Gram eigenbasis (`off_q`, `TSV5_PLE2_FLAG_HAS_EIGEN128`)
 *   - N_TIERS <= 255 (`TSV5_UNUSED_TIER = 255`), 3 bands [32, 32, 64],
 *     6-bit log scales, and 28-bit/uint32 sparse L2 row IDs (`off_l2_ids`).
 *   - Dual CRC32C: `header_crc32c` over [0..120) and `body_crc32c` over [128..EOF).
 * Keep `"TSV50001"` for v1 `word_table.py`.
 * -------------------------------------------------------------------------- */
#define TSV5_MAGIC_V1               "TSV50001"
#define TSV5_PLE2_MAGIC             "TSV5PLE2"
#define TSV5_VERSION_V1             1u
#define TSV5_PLE2_VERSION           2u
#define TSV5_HEADER_BYTES           128u
#define TSV5_MAX_TIERS              255u
#define TSV5_UNUSED_TIER            255u
#define TSV5_NO_EOS                 0xFFFFFFFFu

/* Qwen4 PLE Table v5.4 canonical defaults (matching qwen4_ngram_v5.py) */
#define TSV5_V2_CHECKPOINT_STRIDE   64u    /* uint64_t byte offset every 64 rows (>4 GiB safe) */
#define TSV5_PLE_DEFAULT_N_BANDS    3u     /* 3 eigenbasis spectral bands */
#define TSV5_PLE_BAND0_WIDTH        32u
#define TSV5_PLE_BAND1_WIDTH        32u
#define TSV5_PLE_BAND2_WIDTH        64u
#define TSV5_PLE_SCALE_BITS         6u     /* 6-bit log scale indices (64 entries) */
#define TSV5_PLE_ROW_ID_BITS        28u    /* 28-bit / uint32 sparse L2 row IDs (2^28 = 268,435,456 > 160,003,584) */
#define TSV5_PLE_MAX_ROW_ID         ((1u << TSV5_PLE_ROW_ID_BITS) - 1u)
#define TSV5_PLE_EIGEN_DIM          128u   /* 128x128 FP32 eigenbasis = 65,536 bytes */

/* TSV5 v1 flags bitmask (word_table.py) */
#define TSV5_FLAG_TIER_SCALE_LUT    (1u << 0)
#define TSV5_FLAG_TIER_BAND_GAINS   (1u << 1)
#define TSV5_FLAG_GLOBAL_MEAN       (1u << 2)
#define TSV5_FLAG_CUSTOM_ROT_SIGNS  (1u << 3)

/* TSV5PLE2 v2 flags bitmask (exact match to PR 6 write_tsv5_v2()) */
#define TSV5_PLE2_FLAG_HAS_L2           (1u << 0) /* Sparse L2 residual layer present */
#define TSV5_PLE2_FLAG_HAS_EIGEN128     (1u << 1) /* 128x128 FP32 eigenbasis matrix at off_q */
#define TSV5_PLE2_FLAG_RECIPROCAL_TRITS (1u << 2) /* Reciprocal base-3 trit packing */
#define TSV5_PLE2_FLAG_BW16_LATTICE     (1u << 3) /* BW_16-family pure balanced-ternary lattice */

#define TSV5_LUT_DTYPE_FP32         0u
#define TSV5_LUT_DTYPE_FP16         1u

typedef struct {
    char     magic[8];          /* offset   0..7:   "TSV5PLE2" */
    uint32_t version;           /* offset   8..11:  TSV5_PLE2_VERSION (2) */
    uint32_t flags;             /* offset  12..15:  TSV5_PLE2_FLAG_* */
    uint64_t n_rows;            /* offset  16..23:  total rows (e.g. 160,003,584) */
    uint32_t hdim;              /* offset  24..27:  embedding width (e.g. 128) */
    uint32_t n_tiers;           /* offset  28..31:  <= TSV5_MAX_TIERS (255) */
    uint32_t n_bands;           /* offset  32..35:  e.g. 3 ([32, 32, 64]) */
    uint32_t checkpoint_stride; /* offset  36..39:  rows per uint64_t checkpoint (e.g. 64) */
    uint32_t scale_bits;        /* offset  40..43:  log-scale bit width (e.g. 6) */
    uint32_t l2_n_rows;         /* offset  44..47:  number of sparse L2 residual rows */
    uint64_t off_plan;          /* offset  48..55:  file offset to JSON/binary rate plan */
    uint32_t len_plan;          /* offset  56..59:  byte length of rate plan */
    uint32_t reserved;          /* offset  60..63:  must be 0 in v2 */
    uint64_t off_q;             /* offset  64..71:  file offset to 128x128 FP32 eigenbasis Q (0 if absent) */
    uint64_t off_tm;            /* offset  72..79:  file offset to uint8[(n_rows+1)/2] 4-bit packed tier map */
    uint64_t off_ckpt;          /* offset  80..87:  file offset to uint64[] checkpoint offsets */
    uint64_t off_pay;           /* offset  88..95:  file offset to Layer 1 packed ternary payload */
    uint64_t len_pay;           /* offset  96..103: byte length of Layer 1 payload (>4 GiB safe) */
    uint64_t off_l2_ids;        /* offset 104..111: file offset to uint32[l2_n_rows] sparse L2 row IDs */
    uint64_t off_l2_pay;        /* offset 112..119: file offset to sparse L2 payload */
    uint32_t header_crc32c;     /* offset 120..123: CRC32C of header bytes [0..120) */
    uint32_t body_crc32c;       /* offset 124..127: CRC32C of body bytes [128..EOF) */
} ts_tsv5_ple2_header_t;        /* EXACTLY 128 bytes */

/* Compile-time ABI size assertions (C11 / C++11+) */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
#  define TS_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#  define TS_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#  define TS_STATIC_ASSERT(cond, msg)
#endif

TS_STATIC_ASSERT(sizeof(ts_block_tq1_0_t)          == TS_BLOCK_TQ1_0_BYTES,   "ts_block_tq1_0_t must be 54 bytes");
TS_STATIC_ASSERT(sizeof(ts_block_ts_lm9_t)         == TS_BLOCK_TS_LM9_BYTES,  "ts_block_ts_lm9_t must be 106 bytes");
TS_STATIC_ASSERT(sizeof(ts_block_ts_lm16_t)        == TS_BLOCK_TS_LM16_BYTES, "ts_block_ts_lm16_t must be 130 bytes");
TS_STATIC_ASSERT(sizeof(ts_block_tp2_0_t)          == TS_BLOCK_TP2_0_BYTES,   "ts_block_tp2_0_t must be 68 bytes");
TS_STATIC_ASSERT(sizeof(ts_block_ptq1_0_t)         == TS_BLOCK_PTQ1_0_BYTES,  "ts_block_ptq1_0_t must be 28 bytes");
TS_STATIC_ASSERT(sizeof(ts_block_ptq2_0_t)         == TS_BLOCK_PTQ2_0_BYTES,  "ts_block_ptq2_0_t must be 56 bytes");
TS_STATIC_ASSERT(sizeof(ts_ssd_store_header_t)     == 128,                    "ts_ssd_store_header_t must be 128 bytes");
TS_STATIC_ASSERT(sizeof(ts_ssd_index_entry_t)      == 64,                     "ts_ssd_index_entry_t must be 64 bytes");
TS_STATIC_ASSERT(sizeof(ts_expert_block_header_t)  == 256,                    "ts_expert_block_header_t must be 256 bytes");
TS_STATIC_ASSERT(sizeof(ts_tsv5_ple2_header_t)     == TSV5_HEADER_BYTES,      "ts_tsv5_ple2_header_t must be 128 bytes");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, header_crc32c) == 120,       "ts_tsv5_ple2_header_t.header_crc32c must be at 120");
TS_STATIC_ASSERT(offsetof(ts_tsv5_ple2_header_t, body_crc32c)   == 124,       "ts_tsv5_ple2_header_t.body_crc32c must be at 124");

/* --------------------------------------------------------------------------
 * Canonical Mixed-Radix Reciprocal Pack/Unpack Inline Helpers
 * -------------------------------------------------------------------------- */

/* Pack 5 base-9 digits d0..d4 in {0..8} into UNSIGNED reciprocal u16 word (0/59,049 error) */
static inline uint16_t ts_lm9_pack5(uint8_t d0, uint8_t d1, uint8_t d2, uint8_t d3, uint8_t d4) {
    const uint32_t v = (uint32_t)d0 * 6561u + (uint32_t)d1 * 729u + (uint32_t)d2 * 81u +
                       (uint32_t)d3 * 9u + (uint32_t)d4;
    return (uint16_t)((v * 65536u + 59048u) / 59049u);
}

/* Unpack 5 base-9 digits from UNSIGNED reciprocal u16 word (zero division, zero modulo) */
static inline void ts_lm9_unpack5(uint16_t q, uint8_t out[5]) {
    uint32_t w = (uint32_t)q;
    for (int n = 0; n < 5; ++n) {
        const uint32_t p = w * 9u;
        out[n] = (uint8_t)(p >> 16);
        w = p & 0xFFFFu;
    }
}

/* Pack 5 trits t0..t4 in {0,1,2} (representing {-1,0,+1}) into TQ1_0 reciprocal u8 */
static inline uint8_t ts_tq1_0_pack5(uint8_t t0, uint8_t t1, uint8_t t2, uint8_t t3, uint8_t t4) {
    const uint32_t v = (uint32_t)t0 * 81u + (uint32_t)t1 * 27u + (uint32_t)t2 * 9u +
                       (uint32_t)t3 * 3u + (uint32_t)t4;
    return (uint8_t)((v * 256u + 242u) / 243u);
}

/* Pack 4 trits t0..t3 in {0,1,2} into TQ1_0 qh reciprocal u8 */
static inline uint8_t ts_tq1_0_pack4(uint8_t t0, uint8_t t1, uint8_t t2, uint8_t t3) {
    const uint32_t v = (uint32_t)t0 * 27u + (uint32_t)t1 * 9u + (uint32_t)t2 * 3u + (uint32_t)t3;
    return (uint8_t)((v * 256u + 80u) / 81u);
}

/* Portable software CRC32C (Castagnoli, poly 0x82F63B78) */
static inline uint32_t ts_crc32c_sw(uint32_t crc, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *)data;
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

/* IEEE-754 binary16 -> binary32 conversion (exact for all finite/inf/nan) */
static inline float ts_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t ts_fp32_to_fp16(float f) {
    uint32_t x;
    __builtin_memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        uint32_t shift = (uint32_t)(1 - exp) + 13u;
        uint32_t full  = mant | 0x00800000u;
        uint32_t half  = 1u << (shift - 1u);
        uint32_t rem   = full & ((1u << shift) - 1u);
        uint32_t q     = full >> shift;
        if (rem > half || (rem == half && (q & 1u))) {
            q += 1u;
        }
        return (uint16_t)(sign + q);
    } else if (exp >= 31) {
        if (exp == (255 - 127 + 15) && mant != 0) {
            return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    /* IEEE-754 round-to-nearest-even with carry into exponent */
    uint32_t lsb   = (mant >> 13) & 1u;
    uint32_t rbias = 0x00000FFFu + lsb;
    uint32_t m_rnd = (mant + rbias) >> 13;
    return (uint16_t)(sign + ((uint32_t)exp << 10) + m_rnd);
}

static inline uint16_t ts_fp32_to_bf16(float f) {
    uint32_t x;
    __builtin_memcpy(&x, &f, sizeof(x));
    /* round-to-nearest-even */
    uint32_t lsb = (x >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0) {
        return (uint16_t)((x >> 16) | 0x0040u);
    }
    return (uint16_t)((x + rounding_bias) >> 16);
}

#ifdef __cplusplus
}
#endif

#endif /* TRITSPEED_COMMON_H */
