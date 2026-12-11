#ifndef TRITSPEED_SSD_STORE_H
#define TRITSPEED_SSD_STORE_H

#include "tritspeed_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Return / error codes for SSD Expert Store (.tses) native API
 * -------------------------------------------------------------------------- */
typedef enum {
    TS_SSD_OK                =  0,
    TS_SSD_ERR_IO            = -1,
    TS_SSD_ERR_INVALID_ARG   = -2,
    TS_SSD_ERR_BAD_MAGIC     = -3,
    TS_SSD_ERR_BAD_VERSION   = -4,
    TS_SSD_ERR_CRC_MISMATCH  = -5,
    TS_SSD_ERR_NOT_FOUND     = -6,
    TS_SSD_ERR_BUF_TOO_SMALL = -7,
    TS_SSD_ERR_ALIGNMENT     = -8,
    TS_SSD_ERR_CORRUPT       = -9,
    TS_SSD_ERR_OOM           = -10,
    TS_SSD_ERR_POOL_EMPTY    = -11
} ts_ssd_status_t;

typedef struct ts_ssd_reader ts_ssd_reader_t;

/* --------------------------------------------------------------------------
 * Reader lifecycle
 * -------------------------------------------------------------------------- */

/* Open a .tses expert store file.
 * - use_o_direct: 1 to request O_DIRECT (falls back cleanly to buffered I/O
 *   if the filesystem rejects O_DIRECT with EINVAL/EOPNOTSUPP).
 * - num_io_threads: worker threads for concurrent batch pread (<=1 runs inline).
 * - pool_slots: number of pre-allocated page-aligned (hdr.align_bytes) buffers in internal pool.
 * - slot_bytes: capacity per pool slot (0 = auto-size to max_block_bytes).
 *
 * Strictly verifies store header magic/version/CRC32C and index CRC32C.
 * Returns NULL on any I/O, format, or checksum failure.
 */
ts_ssd_reader_t* ts_ssd_reader_open(
    const char* path,
    int         use_o_direct,
    int         num_io_threads,
    size_t      pool_slots,
    size_t      slot_bytes);

void ts_ssd_reader_close(ts_ssd_reader_t* r);

/* Returns 1 if the file descriptor is currently using O_DIRECT, 0 otherwise. */
int ts_ssd_reader_using_o_direct(const ts_ssd_reader_t* r);

/* --------------------------------------------------------------------------
 * Store metadata & index queries
 * -------------------------------------------------------------------------- */

int ts_ssd_reader_get_header(
    const ts_ssd_reader_t* r,
    ts_ssd_store_header_t* out);

int ts_ssd_reader_lookup(
    const ts_ssd_reader_t* r,
    uint32_t               layer_id,
    uint32_t               expert_id,
    ts_ssd_index_entry_t*  out);

size_t ts_ssd_reader_num_entries(const ts_ssd_reader_t* r);

int ts_ssd_reader_get_entry_at(
    const ts_ssd_reader_t* r,
    size_t                 idx,
    ts_ssd_index_entry_t*  out);

size_t ts_ssd_reader_max_block_bytes(const ts_ssd_reader_t* r);

/* --------------------------------------------------------------------------
 * Direct-I/O expert reads
 * -------------------------------------------------------------------------- */

/* Read one contiguous aligned (hdr.align_bytes) expert block with a single pread.
 * - aligned_buf MUST be aligned to hdr.align_bytes (default TS_SSD_ALIGN = 16 KiB)
 *   and have capacity >= entry.block_bytes.
 * - Verifies block magic, version, (layer_id, expert_id), sizes, and (when
 *   verify_crc != 0) CRC32C against both block header and index entry.
 * Returns TS_SSD_OK (0) on success, or negative ts_ssd_status_t on failure.
 */
int ts_ssd_reader_read_expert_into(
    ts_ssd_reader_t* r,
    uint32_t         layer_id,
    uint32_t         expert_id,
    void*            aligned_buf,
    size_t           buf_cap,
    size_t*          out_block_bytes,
    int              verify_crc);

/* Read `count` experts concurrently across the reader's I/O thread pool.
 * Returns TS_SSD_OK (0) only if EVERY expert read & verification succeeds;
 * otherwise returns the first negative error code encountered.
 */
int ts_ssd_reader_read_batch(
    ts_ssd_reader_t* r,
    const uint32_t*  layers,
    const uint32_t*  experts,
    void* const*     aligned_bufs,
    const size_t*    buf_caps,
    size_t           count,
    int              verify_crc);

/* --------------------------------------------------------------------------
 * Page-aligned (TS_SSD_ALIGN) buffer allocation & optional pool borrow/return
 * -------------------------------------------------------------------------- */

void* ts_ssd_alloc_aligned(size_t size);
void  ts_ssd_free_aligned(void* ptr);

int  ts_ssd_reader_pool_acquire(ts_ssd_reader_t* r, void** out_buf, size_t* out_cap);
void ts_ssd_reader_pool_release(ts_ssd_reader_t* r, void* buf);

/* --------------------------------------------------------------------------
 * Hardware-accelerated CRC32C (bit-exact with ts_crc32c_sw)
 * -------------------------------------------------------------------------- */

uint32_t ts_ssd_crc32c(const void* data, size_t len);
uint32_t ts_ssd_crc32c_update(uint32_t crc, const void* data, size_t len);

/* Human-readable error string for ts_ssd_status_t codes. */
const char* ts_ssd_strerror(int err_code);

#ifdef __cplusplus
}
#endif

#endif /* TRITSPEED_SSD_STORE_H */
