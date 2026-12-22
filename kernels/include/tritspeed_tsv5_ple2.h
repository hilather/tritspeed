#ifndef TRITSPEED_TSV5_PLE2_H
#define TRITSPEED_TSV5_PLE2_H

#include "tritspeed_common.h"
#include "tritspeed_direct_io.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * TritSpeed v2 `TSV5PLE2` Reader API (Table v5.4 Variable-Rate Ternary PLE)
 *
 * Byte-for-byte ABI-compatible with PR 6 `write_tsv5_v2_streaming()` and
 * `ts_tsv5_ple2_header_t` in `tritspeed_common.h`:
 *   - 128-byte header with dual CRC32C (`header_crc32c` + `body_crc32c`)
 *   - 4-bit packed `tier_map` (`(n_rows + 1) / 2` bytes)
 *   - `uint64_t` 64-row checkpoint table (`O(1)` `< 50 ns` offset lookup for
 *     `> 4 GiB` 160M-row tables!)
 *   - Layer-1 reciprocal base-3 bands + 6-bit log scales (`scale_lut[64]`)
 *   - Sparse sorted `uint32_t` Layer-2 FP16-scale ternary residual
 *   - Optional `128x128` FP32 Gram eigenbasis `Q_ple` unrotation (`y @ Q_ple^T`)
 *   - Dual read mode: `mmap` (zero-copy RAM) OR `ts_direct_io` (direct NVMe!)
 * ========================================================================== */

typedef enum {
    TS_TSV5_MODE_MMAP      = 0, /* Zero-copy mmap of payload & L2 residual */
    TS_TSV5_MODE_DIRECT_IO = 1  /* Direct NVMe streaming via ts_direct_io (O_DIRECT / io_uring / MTLIO / IOCP) */
} ts_tsv5_read_mode_t;

typedef struct ts_tsv5_ple2_reader ts_tsv5_ple2_reader_t;

ts_tsv5_ple2_reader_t* ts_tsv5_ple2_open(
    const char*         path,
    ts_tsv5_read_mode_t mode,
    ts_crc_mode_t       crc_mode,
    const ts_io_open_opts_t* io_opts);

void ts_tsv5_ple2_close(ts_tsv5_ple2_reader_t* r);

int ts_tsv5_ple2_get_header(const ts_tsv5_ple2_reader_t* r, ts_tsv5_ple2_header_t* out);

/* Decode a single row in eigenbasis (before Q_ple^T unrotation) */
int ts_tsv5_ple2_decode_row_eigen(ts_tsv5_ple2_reader_t* r, uint64_t row_id, float* out_fp32);

/* Decode a single row in original embedding space (y_eig @ Q_ple^T if HAS_EIGEN128) */
int ts_tsv5_ple2_decode_row(ts_tsv5_ple2_reader_t* r, uint64_t row_id, float* out_fp32);

/* Batch decode (issues parallel direct-NVMe SQEs in DIRECT_IO mode!) */
int ts_tsv5_ple2_decode_batch(
    ts_tsv5_ple2_reader_t* r,
    const uint64_t*        row_ids,
    size_t                 count,
    float*                 out_fp32,
    int                    unrotate);

#ifdef __cplusplus
} /* extern "C" */
#endif

#ifdef __cplusplus

#include <cstdint>
#include <string>
#include <vector>

namespace tritspeed {

struct Tsv5BandDef {
    uint32_t lo{0};
    uint32_t hi{0};
    uint32_t gs{0};
    uint32_t width() const noexcept { return hi - lo; }
};

struct Tsv5TierBandMeta {
    uint32_t planes{0};
    uint32_t gs{0};
    uint32_t bytes{0};
};

struct Tsv5TierMeta {
    uint32_t row_bytes{0};
    std::vector<Tsv5TierBandMeta> bands;
    std::vector<float> scale_lut; /* 64 entries for scale_bits == 6 */
};

struct Tsv5L2BandMeta {
    uint32_t lo{0};
    uint32_t hi{0};
    uint32_t width{0};
    uint32_t gs{0};
    uint32_t planes{0};
    uint32_t bytes{0};
};

class Tsv5Ple2Reader {
public:
    Tsv5Ple2Reader() = default;
    ~Tsv5Ple2Reader();

    Tsv5Ple2Reader(const Tsv5Ple2Reader&) = delete;
    Tsv5Ple2Reader& operator=(const Tsv5Ple2Reader&) = delete;

    int open(
        const char* path,
        ts_tsv5_read_mode_t mode = TS_TSV5_MODE_MMAP,
        ts_crc_mode_t crc_mode = TS_CRC_SCRUB_ON_LOAD,
        const ts_io_open_opts_t* io_opts = nullptr);

    void close();

    bool is_open() const noexcept { return is_open_; }
    const ts_tsv5_ple2_header_t& header() const noexcept { return header_; }
    ts_tsv5_read_mode_t mode() const noexcept { return mode_; }
    ts_io_ctx_t* io_ctx() const noexcept { return io_; }

    /* O(1) nibble lookup from packed 4-bit tier_map */
    inline uint8_t tier_of(uint64_t row_id) const noexcept {
        const uint8_t b = tier_map_[row_id >> 1];
        return (row_id & 1u) ? static_cast<uint8_t>(b >> 4) : static_cast<uint8_t>(b & 0x0Fu);
    }

    /* O(1) (< 50 ns) payload byte offset & row byte length lookup (> 4 GiB safe) */
    void locate_row_l1(uint64_t row_id, uint64_t* out_file_off, uint32_t* out_row_bytes, uint8_t* out_tier) const noexcept;

    /* Binary search sparse sorted uint32 L2 row IDs; returns index in [0, l2_n_rows) or -1 */
    int64_t find_l2_index(uint64_t row_id) const noexcept;

    /* Decode single row in eigenbasis (bit-exact with Python TSV5v2Reader.decode_row_eigen) */
    int decode_row_eigen(uint64_t row_id, float* out_fp32);

    /* Decode single row unrotated via y_eig @ Q_ple^T */
    int decode_row(uint64_t row_id, float* out_fp32);

    /* Batch decode `count` rows (parallel direct-NVMe batch in DIRECT_IO mode!) */
    int decode_batch(const uint64_t* row_ids, size_t count, float* out_fp32, bool unrotate = true);

    /* Unpack one reciprocal base-3 trit plane matching PR 6 tsv5_unpack_trit_plane_reciprocal */
    static void unpack_trit_plane_reciprocal(const uint8_t* raw, uint32_t width, int8_t* out_trits) noexcept;
    static uint32_t packed_plane_bytes(uint32_t width) noexcept;

private:
    int parse_plan_json(const std::string& json_str);
    void decode_l1_from_bytes(uint8_t tier, const uint8_t* row_bytes, float* out_eig) const noexcept;
    void add_l2_from_bytes(const uint8_t* l2_bytes, float* inout_eig) const noexcept;

    bool is_open_{false};
    ts_tsv5_read_mode_t mode_{TS_TSV5_MODE_MMAP};
    ts_tsv5_ple2_header_t header_{};
    uint64_t file_size_{0};
    uint64_t checkpoint_base_offset_{0};

    /* Metadata kept resident in RAM (small even for 160M rows: tier_map=80MB, ckpt=20MB) */
    std::vector<Tsv5BandDef>  bands_;
    std::vector<Tsv5TierMeta> tiers_;
    std::vector<uint32_t>     tier_row_bytes_;
    uint32_t                  l2_row_bytes_{0};
    std::vector<Tsv5L2BandMeta> l2_bands_;

    std::vector<float>    q_ple_;       /* [hdim * hdim] row-major */
    std::vector<uint8_t>  tier_map_;    /* [(n_rows + 1) / 2] */
    std::vector<uint64_t> checkpoints_; /* [n_ckpt + 1] */
    std::vector<uint32_t> l2_row_ids_;  /* [l2_n_rows], strictly ascending */

    /* mmap mode */
    int     mmap_fd_{-1};
    uint8_t* mmap_base_{nullptr};
    size_t  mmap_len_{0};

    /* direct_io mode */
    ts_io_ctx_t* io_{nullptr};
    uint32_t io_align_{4096};
    void*    stage_buf_{nullptr};
    size_t   stage_slot_bytes_{0};
    uint32_t stage_slots_{0};
};

} /* namespace tritspeed */

#endif /* __cplusplus */

#endif /* TRITSPEED_TSV5_PLE2_H */
