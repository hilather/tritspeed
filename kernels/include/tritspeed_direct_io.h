#ifndef TRITSPEED_DIRECT_IO_H
#define TRITSPEED_DIRECT_IO_H

#include "tritspeed_common.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * TritSpeed v2 Cross-Platform Async Direct I/O (`ts_direct_io`)
 *
 * Non-blocking direct NVMe I/O layer supporting:
 *   - Linux:   Interrupt-driven `io_uring` (`IORING_OP_READ_FIXED` +
 *              `IORING_REGISTER_FILES` + `O_DIRECT`), NEVER defaulting to
 *              `IORING_SETUP_SQPOLL` (opt-in only via `TS_IO_OPEN_OPT_IN_SQPOLL`).
 *              Automatic runtime fallback to `preadv2` thread pool on
 *              `EPERM`/`ENOSYS` (Docker/WSL2) and buffered `O_RDONLY` on
 *              `EINVAL` (`tmpfs`).
 *   - macOS:   `MTLIOCommandQueue` + `MTLResidencySet` + automatic fallback to
 *              `fcntl(F_NOCACHE, 1)` + `F_RDAHEAD=0` + `pread` thread pool.
 *   - Windows: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP +
 *              `IDXGIAdapter3::QueryVideoMemoryInfo` WDDM VRAM budget guard.
 * ========================================================================== */

typedef enum {
    TS_IO_OK                =  0,
    TS_IO_ERR_INVALID_ARG   = -1,
    TS_IO_ERR_IO            = -2,
    TS_IO_ERR_OOM           = -3,
    TS_IO_ERR_UNSUPPORTED   = -4,
    TS_IO_ERR_ALIGNMENT     = -5,
    TS_IO_ERR_QUEUE_FULL    = -6,
    TS_IO_ERR_BAD_FORMAT    = -7,
    TS_IO_ERR_CRC_MISMATCH  = -8,
    TS_IO_ERR_NOT_FOUND     = -9,
    TS_IO_ERR_BUF_TOO_SMALL = -10,
    TS_IO_ERR_POOL_EMPTY    = -11,
    TS_IO_ERR_WOULD_BLOCK   = -12,
    TS_IO_ERR_SHORT_READ    = -13
} ts_io_status_t;

typedef enum {
    TS_IO_BACKEND_AUTO           = 0,
    TS_IO_BACKEND_LINUX_URING    = 1,
    TS_IO_BACKEND_POSIX_PREADV2  = 2,
    TS_IO_BACKEND_APPLE_MTLIO    = 3,
    TS_IO_BACKEND_APPLE_FNOCACHE = 4,
    TS_IO_BACKEND_WIN_IOCP       = 5
} ts_io_backend_t;

/* Flags for ts_io_open_opts_t.flags */
#define TS_IO_OPEN_DIRECT         (1u << 0) /* Request O_DIRECT / F_NOCACHE / NO_BUFFERING */
#define TS_IO_OPEN_BUFFERED       (1u << 1) /* Force buffered OS page cache I/O */
#define TS_IO_OPEN_FORCE_PREADV2  (1u << 2) /* Force preadv2 fallback (Docker/WSL2 test) */
#define TS_IO_OPEN_OPT_IN_SQPOLL  (1u << 3) /* Explicit opt-in for IORING_SETUP_SQPOLL (NEVER default!) */
#define TS_IO_OPEN_FORCE_FNOCACHE (1u << 4) /* macOS: bypass MTLIO and use F_NOCACHE + pread */

typedef struct {
    uint32_t flags;          /* Bitmask of TS_IO_OPEN_* (0 => TS_IO_OPEN_DIRECT) */
    uint32_t queue_depth;    /* Ring / IOCP / worker queue depth (0 => default 128) */
    uint32_t num_threads;    /* Fallback worker thread count (0 => default 4) */
    uint32_t align_bytes;    /* Preferred alignment (0 => OS default: 4096 Linux/Win, 16384 macOS) */
    uint32_t crc_mode;       /* Default ts_crc_mode_t */
} ts_io_open_opts_t;

/* Registered DMA slab region (16 KiB-aligned base + length) */
typedef struct {
    void*  base;
    size_t length;
} ts_io_slab_t;

/* Single async read request */
typedef struct {
    uint64_t file_offset;    /* Byte offset in file (aligned when direct) */
    void*    dst;            /* Destination buffer (aligned when direct) */
    uint32_t length;         /* Bytes to read (aligned when direct) */
    int32_t  slab_index;     /* >= 0 if dst is inside registered slab[slab_index], -1 otherwise */
    uint64_t user_data;      /* Caller-opaque tag echoed back in ts_io_cqe_t */
} ts_io_req_t;

/* Completion queue entry */
typedef struct {
    uint64_t user_data;
    int32_t  status;         /* TS_IO_OK (0) or negative ts_io_status_t */
    uint32_t bytes_read;     /* Actual bytes transferred */
} ts_io_cqe_t;

typedef struct ts_io_ctx ts_io_ctx_t;

/* Process-wide test hooks to deterministically exercise fallback, concurrency & fault paths */
void ts_io_force_preadv2(int enable);
int  ts_io_is_preadv2_forced(void);
void ts_io_force_direct_einval(int enable);
int  ts_io_is_direct_einval_forced(void);
void ts_io_set_jitter_ms(uint32_t min_ms, uint32_t max_ms, uint64_t seed);
void ts_io_set_fault_inject(int64_t fail_after_ops, int err_code);
/* Internal backend helper: applies configured jitter & fault injection to a completed CQE */
void ts_io_apply_completion_hooks(ts_io_cqe_t* cqe);

/* Default optimal NVMe chunk size (2 MiB) for large direct reads */
#define TS_IO_DEFAULT_CHUNK_BYTES (2u * 1024u * 1024u)

/* Core async Direct I/O lifecycle & submission API */
ts_io_ctx_t* ts_io_open(const char* path, const ts_io_open_opts_t* opts);
int  ts_io_register_slabs(ts_io_ctx_t* ctx, const ts_io_slab_t* slabs, size_t n_slabs);
int  ts_io_submit_async(ts_io_ctx_t* ctx, const ts_io_req_t* reqs, size_t count);
int  ts_io_poll(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqes, size_t max_cqes);
int  ts_io_wait_one(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqe);
int  ts_io_wait_all(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqes, size_t max_cqes, size_t* out_count);
void ts_io_close(ts_io_ctx_t* ctx);

/* Chunked & sliding-window Direct I/O submission helpers (saturates NVMe QD without QUEUE_FULL) */
size_t ts_io_build_chunked_reqs(
    uint64_t     file_offset,
    void*        dst,
    size_t       total_len,
    size_t       chunk_bytes,
    int32_t      slab_index,
    uint64_t     base_user_data,
    ts_io_req_t* out_reqs,
    size_t       max_reqs);

int ts_io_submit_chunked_async(
    ts_io_ctx_t* ctx,
    uint64_t     file_offset,
    void*        dst,
    size_t       total_len,
    size_t       chunk_bytes,
    uint64_t     base_user_data,
    size_t*      out_submitted);

int ts_io_read_batch_blocking(
    ts_io_ctx_t*       ctx,
    const ts_io_req_t* reqs,
    size_t             n_reqs,
    size_t             chunk_bytes,
    ts_io_cqe_t*       out_err_cqe);

/* Context introspection */
ts_io_backend_t ts_io_backend_active(const ts_io_ctx_t* ctx);
int             ts_io_is_direct(const ts_io_ctx_t* ctx);
uint64_t        ts_io_file_size(const ts_io_ctx_t* ctx);
uint32_t        ts_io_align_bytes(const ts_io_ctx_t* ctx);
uint32_t        ts_io_queue_depth(const ts_io_ctx_t* ctx);
size_t          ts_io_inflight_count(const ts_io_ctx_t* ctx);
const char*     ts_io_backend_name(ts_io_backend_t backend);
const char*     ts_io_strerror(int status);

/* Aligned memory allocation helpers (power-of-2 alignment >= 4096, default 16 KiB) */
void* ts_io_alloc_aligned(size_t size, size_t align_bytes);
void  ts_io_free_aligned(void* ptr);

/* --------------------------------------------------------------------------
 * 3-Way Unrolled Hardware CRC32C (SSE4.2 / Armv8 + SW fallback)
 * Bit-exact with ts_crc32c_sw() in tritspeed_common.h.
 * -------------------------------------------------------------------------- */
uint32_t ts_crc32c_hw_update(uint32_t crc, const void* data, size_t len);
uint32_t ts_crc32c_hw(const void* data, size_t len);

/* --------------------------------------------------------------------------
 * Platform-Specific Helpers (macOS 16 KiB over-read & Windows WDDM DXGI guard)
 * -------------------------------------------------------------------------- */
typedef struct {
    uint64_t read_offset;    /* 16 KiB-aligned start offset */
    uint32_t read_length;    /* 16 KiB-aligned total read length */
    uint32_t head_skip;      /* Byte offset of requested slice inside read buffer */
    uint32_t valid_length;   /* Exact requested slice length */
} ts_apple_overread_plan_t;

/* Compute optional 16 KiB-bracketed over-read plan for odd 8 KiB down slices on macOS F_NOCACHE */
void ts_apple_bracket_16k_slice(
    uint64_t slice_offset,
    uint32_t slice_length,
    uint64_t file_size,
    ts_apple_overread_plan_t* out_plan);

typedef struct {
    uint64_t budget_bytes;       /* DXGI_QUERY_VIDEO_MEMORY_INFO.Budget */
    uint64_t current_usage_bytes;/* DXGI_QUERY_VIDEO_MEMORY_INFO.CurrentUsage */
    uint64_t available_bytes;    /* Safe headroom = max(0, budget - usage) */
    uint32_t adapter_index;
    int      valid;              /* 1 on Windows with DXGI 1.4+, 0 otherwise */
} ts_win_vram_budget_t;

/* Query Windows WDDM local VRAM budget via IDXGIAdapter3::QueryVideoMemoryInfo */
int ts_win_query_wddm_vram_budget(uint32_t adapter_index, ts_win_vram_budget_t* out);

/* Default Qwen4 3 Size-Class Slab Pool sizes (+16 KiB margin for Apple odd-8 KiB over-read brackets
 * and 256-B .tses v2 headers, zero 2.45x uniform slot waste!) */
#define TS_SLAB_APPLE_OVERREAD_MARGIN (16u * 1024u)
#define TS_SLAB_CLASS_TQ1_0_BYTES     ((648u  * 1024u) + TS_SLAB_APPLE_OVERREAD_MARGIN) /* 664 KiB -> 672 KiB @ 16K */
#define TS_SLAB_CLASS_LM9_BYTES       ((1272u * 1024u) + TS_SLAB_APPLE_OVERREAD_MARGIN) /* 1,288 KiB -> 1,296 KiB @ 16K */
#define TS_SLAB_CLASS_LM16_BYTES      ((1560u * 1024u) + TS_SLAB_APPLE_OVERREAD_MARGIN) /* 1,576 KiB -> 1,584 KiB @ 16K */

#define TS_FLASH_ROUTER_MAGIC       "TSFLRTR1"
#define TS_FLASH_ROUTER_VERSION     1u

#ifdef __cplusplus
} /* extern "C" */
#endif

/* ==========================================================================
 * C++17 Systems Engine:
 *   1. 3 Size-Class Slab Pools (16 KiB-aligned, io_uring fixed-buffer ready)
 *   2. Domain-Adaptive Global 40-Layer S3-FIFO Expert Cache
 *   3. 2-SQE split_gear_fused GGUF Reader & 1-SQE .tses v2 Reader (w/ HOBBIT)
 *   4. Prefill Cache-Bypass Ring (32 MB) + Layer-Major Prefill Scheduler
 *   5. Level-1 Hot+Shared-First Overlap + Level-2 flash-router.bin Predictor
 *   6. Parameterized Direct-NVMe PLE Streamer (IQ4_NL / Q2_0 / TS_PTQ1_0 / TS_PTQ2_0)
 * ========================================================================== */
#ifdef __cplusplus

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tritspeed {

/* --------------------------------------------------------------------------
 * 1. Three Size-Class 16 KiB-Aligned Slab Pools
 * -------------------------------------------------------------------------- */
enum class SlabClass : uint8_t {
    TQ1_0   = 0,  /* ~648 KiB (aligned up to 16 KiB -> 656 KiB per slot) */
    TS_LM9  = 1,  /* ~1,272 KiB (aligned up to 16 KiB -> 1,280 KiB per slot) */
    TS_LM16 = 2,  /* ~1,560 KiB (aligned up to 16 KiB -> 1,568 KiB per slot) */
    COUNT   = 3
};

struct SlabHandle {
    SlabClass cls{SlabClass::TQ1_0};
    int32_t   slab_index{-1};   /* Registered io_uring fixed buffer index */
    uint32_t  slot_index{0};
    void*     ptr{nullptr};
    size_t    capacity{0};

    bool valid() const noexcept { return ptr != nullptr && slab_index >= 0; }
};

class ThreeClassSlabPool {
public:
    struct Config {
        size_t slots_per_class[3]{0, 0, 0};
        size_t slot_bytes[3]{
            TS_SLAB_CLASS_TQ1_0_BYTES,
            TS_SLAB_CLASS_LM9_BYTES,
            TS_SLAB_CLASS_LM16_BYTES
        };
        size_t align_bytes{TS_SSD_ALIGN};
    };

    ThreeClassSlabPool() = default;
    ~ThreeClassSlabPool();

    ThreeClassSlabPool(const ThreeClassSlabPool&) = delete;
    ThreeClassSlabPool& operator=(const ThreeClassSlabPool&) = delete;

    int init(const Config& cfg);
    /* Bind externally allocated (e.g. GPU-visible / cudaHostAllocMapped) slabs without taking ownership */
    int init_external(void* const external_bases[3], const Config& cfg);
    void destroy();

    /* Register all 3 contiguous class arenas with a ts_io_ctx_t for IORING_OP_READ_FIXED */
    int register_with_io(ts_io_ctx_t* ctx) const;

    /* Append slab descriptors so decode slabs + PrefillBypassRing can be registered together */
    void append_slab_descriptors(std::vector<ts_io_slab_t>& out) const;

    static SlabClass class_for_packing(ts_packing_t packing) noexcept;
    static SlabClass class_for_bytes(size_t bytes) noexcept;

    SlabHandle acquire(SlabClass cls);
    void       release(const SlabHandle& h);

    size_t slot_capacity(SlabClass cls) const noexcept;
    size_t total_slots(SlabClass cls) const noexcept;
    size_t free_slots(SlabClass cls) const noexcept;
    size_t total_bytes() const noexcept;
    size_t allocated_bytes() const noexcept;

private:
    struct Arena {
        void*    base{nullptr};
        size_t   slot_stride{0};
        size_t   total_slots{0};
        size_t   arena_bytes{0};
        bool     owns_memory{true};
        std::vector<uint32_t> free_stack;
        std::vector<uint8_t>  in_use; /* Double-release guard */
    };
    Arena  arenas_[3]{};
    size_t align_bytes_{TS_SSD_ALIGN};
    bool   initialized_{false};
};

/* --------------------------------------------------------------------------
 * 2. Domain-Adaptive Global 40-Layer S3-FIFO Expert Cache
 *    - O(1) flat index `slot_of[L * E_max + e]` (40 KiB for 40x256!)
 *    - 15-25% cross-domain static pin (all LM16 + cross-domain core)
 *    - 75-85% unified S3-FIFO (10% small probation + 90% main + ghost queue)
 *    - Cache-bypass touch for prefill (never evicts decode entries!)
 * -------------------------------------------------------------------------- */
struct S3FifoConfig {
    uint32_t n_layers{40};
    uint32_t experts_per_layer{256};
    uint32_t total_dynamic_slots{4096};  /* Unified across all 40 layers */
    float    small_ratio{0.10f};         /* 10% probation FIFO */
    uint32_t ghost_capacity{0};          /* 0 => defaults to total_dynamic_slots */
    uint8_t  max_freq{3};                /* 2-bit frequency cap (3) */
};

struct S3FifoStats {
    uint64_t lookups{0};
    uint64_t pinned_hits{0};
    uint64_t s3_hits{0};
    uint64_t misses{0};
    uint64_t ghost_hits{0};
    uint64_t evictions{0};
    uint64_t bypass_touches{0};

    double hit_rate() const noexcept {
        return lookups ? static_cast<double>(pinned_hits + s3_hits) / static_cast<double>(lookups) : 0.0;
    }
};

struct S3FifoInsertResult {
    bool     evicted{false};
    uint32_t evicted_layer{0};
    uint32_t evicted_expert{0};
    uint64_t evicted_payload{0};
    bool     promoted_via_ghost{false};
    bool     inserted{false};
};

class GlobalS3FifoExpertCache {
public:
    GlobalS3FifoExpertCache() = default;

    int init(const S3FifoConfig& cfg);
    void reset_stats() noexcept { stats_ = {}; }

    /* Pin an expert statically (e.g. all LM16 + cross-domain core). Never evicted. */
    int pin_static(uint32_t layer, uint32_t expert, uint64_t payload_tag = 0);
    bool is_pinned(uint32_t layer, uint32_t expert) const noexcept;
    size_t pinned_count() const noexcept { return pinned_count_; }

    /* Active execution & DMA safety locks: locked or io_inflight slots are NEVER evicted. */
    bool lock_slot(uint32_t layer, uint32_t expert) noexcept;
    bool unlock_slot(uint32_t layer, uint32_t expert) noexcept;
    bool set_inflight(uint32_t layer, uint32_t expert, bool inflight) noexcept;
    bool is_inflight(uint32_t layer, uint32_t expert) const noexcept;
    size_t locked_count() const noexcept { return locked_count_; }

    /* Zero-cold-start warm population directly into Main queue M with initial frequency */
    bool warm_insert_main(
        uint32_t layer,
        uint32_t expert,
        uint8_t  gear_class,
        uint32_t slot_id,
        uint8_t  init_freq = 3);

    /* Periodic frequency aging: halves freq of all non-static entries in M and S */
    void decay_frequencies() noexcept;

    /* O(1) lookup: increments 2-bit freq (capped at max_freq) on dynamic hit */
    bool lookup(uint32_t layer, uint32_t expert, uint64_t* out_payload_tag = nullptr) noexcept;

    /* O(1) read-only presence probe (does not mutate stats or freq) */
    bool contains(uint32_t layer, uint32_t expert) const noexcept;

    /* Insert a newly fetched expert into S3-FIFO (Small or Main if in Ghost). */
    S3FifoInsertResult insert(uint32_t layer, uint32_t expert, uint64_t payload_tag = 0);

    /* Prefill cache-bypass touch: records domain activity in ghost/freq WITHOUT evicting decode entries! */
    void touch_bypass(uint32_t layer, uint32_t expert) noexcept;

    size_t dynamic_resident_count() const noexcept { return small_count_ + main_count_; }
    size_t small_count() const noexcept { return small_count_; }
    size_t main_count() const noexcept { return main_count_; }
    const S3FifoStats& stats() const noexcept { return stats_; }

private:
    enum class QueueLoc : uint8_t {
        NONE   = 0,
        PINNED = 1,
        SMALL  = 2,
        MAIN   = 3,
        GHOST  = 4
    };

    struct Node {
        uint32_t flat_id{0};
        uint64_t payload_tag{0};
        uint8_t  freq{0};
        QueueLoc loc{QueueLoc::NONE};
        int32_t  prev{-1};
        int32_t  next{-1};
        uint32_t lock_count{0};
        uint32_t io_inflight{0};
    };

    struct IntrusiveFifo {
        int32_t head{-1};
        int32_t tail{-1};
        uint32_t count{0};
    };

    bool is_evictable(const Node& nd) const noexcept {
        return pinned_flags_[nd.flat_id] == 0 && nd.lock_count == 0 && nd.io_inflight == 0;
    }

    void fifo_push_back(IntrusiveFifo& q, int32_t idx, QueueLoc loc) noexcept;
    int32_t fifo_pop_front(IntrusiveFifo& q) noexcept;
    void fifo_remove(IntrusiveFifo& q, int32_t idx) noexcept;
    bool evict_one(S3FifoInsertResult& res) noexcept;
    bool evict_from_small(S3FifoInsertResult& res) noexcept;
    bool evict_from_main(S3FifoInsertResult& res) noexcept;
    void ghost_insert(uint32_t flat_id) noexcept;
    bool ghost_consume(uint32_t flat_id) noexcept;

    uint32_t flat_id_of(uint32_t layer, uint32_t expert) const noexcept {
        return layer * cfg_.experts_per_layer + expert;
    }

    S3FifoConfig cfg_{};
    uint32_t small_cap_{0};
    uint32_t main_cap_{0};
    uint32_t ghost_cap_{0};
    size_t   pinned_count_{0};
    size_t   small_count_{0};
    size_t   main_count_{0};
    size_t   locked_count_{0};

    /* O(1) flat index: flat_id -> node index (or -1) */
    std::vector<int32_t>  flat_to_node_;
    std::vector<uint64_t> pinned_tags_;
    std::vector<uint8_t>  pinned_flags_;
    std::vector<Node>     nodes_;
    std::vector<int32_t>  free_nodes_;

    IntrusiveFifo small_q_{};
    IntrusiveFifo main_q_{};

    /* Fixed-size O(1) ghost ring + flat slot index for O(1) tombstoning on consume */
    std::vector<uint32_t> ghost_ring_;
    std::vector<int32_t>  ghost_slot_of_; /* flat_id -> index in ghost_ring_, or -1 */
    uint32_t ghost_head_{0};
    uint32_t ghost_count_{0};

    S3FifoStats stats_{};
};

/* --------------------------------------------------------------------------
 * 3A. 2-SQE split_gear_fused GGUF v3 Expert Streamer
 * -------------------------------------------------------------------------- */
struct SplitGearExpertSlice {
    uint32_t     layer_id{0};
    uint32_t     expert_id{0};
    ts_packing_t packing{TS_PACK_TS_LM9};
    uint64_t     gate_up_offset{0};
    uint32_t     gate_up_bytes{0};
    uint64_t     down_offset{0};
    uint32_t     down_bytes{0};
    uint32_t     total_bytes{0};
    bool         valid{false};
};

class SplitGearGgufStreamer {
public:
    SplitGearGgufStreamer() = default;
    ~SplitGearGgufStreamer();

    SplitGearGgufStreamer(const SplitGearGgufStreamer&) = delete;
    SplitGearGgufStreamer& operator=(const SplitGearGgufStreamer&) = delete;

    /* Open a split_gear_fused GGUF v3 file and build O(1) flat index[L * E + e] */
    int open(const char* gguf_path, const ts_io_open_opts_t* io_opts = nullptr);
    void close();

    int register_slab_pool(const ThreeClassSlabPool& pool);

    /* O(1) flat lookup */
    const SplitGearExpertSlice* lookup(uint32_t layer, uint32_t expert) const noexcept;

    /* Submit 2 batched async SQEs (gate_up + down) into dst_slot (16 KiB-aligned).
     * user_tag_base is encoded as: gate_up -> (tag << 1) | 0, down -> (tag << 1) | 1. */
    int submit_expert_2sqe(
        uint32_t layer,
        uint32_t expert,
        const SlabHandle& dst_slot,
        uint64_t user_tag_base);

    /* Synchronous helper using submit_expert_2sqe + wait_all (verifies both SQEs complete) */
    int read_expert_sync(uint32_t layer, uint32_t expert, const SlabHandle& dst_slot);

    ts_io_ctx_t* io_ctx() const noexcept { return io_; }
    uint32_t n_layers() const noexcept { return n_layers_; }
    uint32_t experts_per_layer() const noexcept { return experts_per_layer_; }
    uint32_t alignment() const noexcept { return gguf_alignment_; }

private:
    ts_io_ctx_t* io_{nullptr};
    uint32_t n_layers_{0};
    uint32_t experts_per_layer_{0};
    uint32_t gguf_alignment_{TS_SSD_ALIGN};
    std::vector<SplitGearExpertSlice> flat_index_; /* size = n_layers * experts_per_layer */
};

/* --------------------------------------------------------------------------
 * 3B. 1-SQE .tses v2 Expert Store Reader (O(1) Flat Index + HOBBIT Shadow + CRC)
 * -------------------------------------------------------------------------- */
class TsesV2Reader {
public:
    TsesV2Reader() = default;
    ~TsesV2Reader();

    TsesV2Reader(const TsesV2Reader&) = delete;
    TsesV2Reader& operator=(const TsesV2Reader&) = delete;

    int open(const char* tses_path, const ts_io_open_opts_t* io_opts = nullptr);
    void close();

    int register_slab_pool(const ThreeClassSlabPool& pool);

    const ts_ssd_store_header_t& header() const noexcept { return header_; }
    uint32_t n_layers() const noexcept { return header_.n_layers; }
    uint32_t experts_per_layer() const noexcept { return experts_per_layer_; }
    ts_io_ctx_t* io_ctx() const noexcept { return io_; }

    /* O(1) flat lookup (zero std::unordered_map on hot path!) */
    const ts_ssd_index_entry_t* lookup(uint32_t layer, uint32_t expert) const noexcept;

    /* Submit 1 async SQE for primary expert block (or HOBBIT TQ1_0 shadow if use_hobbit_shadow=true) */
    int submit_expert_1sqe(
        uint32_t layer,
        uint32_t expert,
        const SlabHandle& dst_slot,
        uint64_t user_tag,
        bool use_hobbit_shadow = false);

    /* Validate header / CRC32C after completion according to crc_mode */
    int verify_block(
        uint32_t layer,
        uint32_t expert,
        const void* aligned_buf,
        size_t buf_cap,
        ts_crc_mode_t crc_mode,
        bool is_hobbit_shadow = false) const;

    /* Synchronous 1-SQE read + verify */
    int read_expert_sync(
        uint32_t layer,
        uint32_t expert,
        const SlabHandle& dst_slot,
        ts_crc_mode_t crc_mode,
        bool use_hobbit_shadow = false);

private:
    ts_io_ctx_t* io_{nullptr};
    ts_ssd_store_header_t header_{};
    uint32_t experts_per_layer_{0};
    std::vector<ts_ssd_index_entry_t> entries_;
    std::vector<int32_t> flat_idx_; /* entry_idx[L * E_max + e] -> index in entries_ or -1 */
};

/* --------------------------------------------------------------------------
 * 4. Prefill Cache-Bypass Ring (32 MB) + Layer-Major Prefill Scheduler
 * -------------------------------------------------------------------------- */
class PrefillBypassRing {
public:
    PrefillBypassRing() = default;
    ~PrefillBypassRing();

    PrefillBypassRing(const PrefillBypassRing&) = delete;
    PrefillBypassRing& operator=(const PrefillBypassRing&) = delete;

    /* Default: 16 slots * 2 MiB = 32 MiB double-buffered scratch ring (16 KiB aligned) */
    int init(size_t n_slots = 16, size_t slot_bytes = 2u * 1024u * 1024u, size_t align_bytes = TS_SSD_ALIGN);
    void destroy();

    /* Register standalone, OR combine with ThreeClassSlabPool in one ts_io_register_slabs call */
    int register_with_io(ts_io_ctx_t* ctx, int32_t* out_slab_index = nullptr);
    int register_with_pool_and_io(const ThreeClassSlabPool& pool, ts_io_ctx_t* ctx);
    ts_io_slab_t slab_descriptor() const noexcept { return ts_io_slab_t{base_, arena_bytes_}; }
    void set_slab_index(int32_t idx) noexcept { slab_index_ = idx; }

    /* Acquire next free ring slot (returns invalid handle if all slots are still in flight) */
    SlabHandle next_slot() noexcept;
    void       release_slot(const SlabHandle& h) noexcept;

    size_t n_slots() const noexcept { return n_slots_; }
    size_t in_flight_slots() const noexcept { return in_flight_; }
    size_t slot_bytes() const noexcept { return slot_stride_; }
    size_t total_bytes() const noexcept { return arena_bytes_; }

private:
    void*  base_{nullptr};
    size_t n_slots_{0};
    size_t slot_stride_{0};
    size_t arena_bytes_{0};
    size_t cursor_{0};
    size_t in_flight_{0};
    int32_t slab_index_{0};
    std::vector<uint8_t> slot_in_use_;
};

struct LayerMajorPrefillReport {
    uint64_t total_tokens{0};
    uint64_t total_expert_activations{0};
    uint64_t resident_expert_hits{0};
    uint64_t cold_expert_ssd_reads{0};     /* Exact unique cold experts read (<= 1 per expert per layer!) */
    uint64_t cold_ssd_bytes_read{0};
    uint64_t naive_chunk512_ssd_reads{0};  /* Counterfactual chunk=512 reads for exact speedup ratio */
    uint64_t naive_chunk512_ssd_bytes{0};
    uint64_t s3fifo_evictions_during_prefill{0};
};

class LayerMajorPrefillScheduler {
public:
    /* Execute layer-major cache-bypass prefill schedule over `n_tokens` routed picks.
     * `picks[L][t * top_k + k]` gives the expert ID chosen at layer L, token t, slot k.
     * `expert_bytes[L * E + e]` gives on-disk expert byte size (e.g. 648/1272/1560 KiB).
     * Never evicts any entry from `cache` (uses `touch_bypass` + `PrefillBypassRing`). */
    static LayerMajorPrefillReport run_schedule(
        uint32_t n_layers,
        uint32_t n_experts,
        uint32_t n_tokens,
        uint32_t top_k,
        const uint32_t* picks_flat,         /* [n_layers * n_tokens * top_k] */
        const uint32_t* expert_bytes_flat,  /* [n_layers * n_experts] */
        GlobalS3FifoExpertCache& cache,
        PrefillBypassRing& ring,
        uint32_t naive_chunk_size = 512);
};

/* --------------------------------------------------------------------------
 * 5. Level-2 `flash-router.bin` (4-Stream Rank-8 FP16) Predictor Reader
 *    Matches PR 6 `TSFLRTR1` binary ABI + confidence gate + demand preemption
 * -------------------------------------------------------------------------- */
struct FlashRouterPrefetchPlan {
    uint32_t count{0};
    uint32_t experts[8]{};
    float    probs[8]{};
    bool     preempted_by_demand_miss{false};
};

class FlashRouterPredictor {
public:
    FlashRouterPredictor() = default;

    /* Load & CRC32C-verify a PR 6 `TSFLRTR1` flash-router.bin file or memory buffer */
    int load_file(const char* path);
    int load_buffer(const void* data, size_t size);

    /* Predict top cold experts for layer `next_layer` from 4-stream hidden state `H_streams[n_streams * d_model]`.
     * Applies confidence gate `theta` (0.15-0.20), caps at `max_prefetch` (2..4), skips experts already
     * resident in `cache`, and immediately preempts (returns count=0, preempted=true) if `active_demand_misses > 0`. */
    FlashRouterPrefetchPlan predict_prefetch(
        uint32_t next_layer,
        const float* h_streams,
        const GlobalS3FifoExpertCache* cache,
        uint32_t active_demand_misses,
        float theta_override = -1.0f,
        uint32_t max_prefetch_override = 0) const;

    bool     loaded() const noexcept { return loaded_; }
    uint32_t n_layers() const noexcept { return n_layers_; }
    uint32_t n_streams() const noexcept { return n_streams_; }
    uint32_t d_model() const noexcept { return d_model_; }
    uint32_t rank() const noexcept { return rank_; }
    uint32_t n_experts() const noexcept { return n_experts_; }
    float    theta_default() const noexcept { return theta_default_; }
    uint32_t max_prefetch_default() const noexcept { return max_prefetch_default_; }

private:
    bool     loaded_{false};
    uint32_t n_layers_{0};
    uint32_t n_streams_{0};
    uint32_t d_model_{0};
    uint32_t rank_{0};
    uint32_t n_experts_{0};
    float    theta_default_{0.18f};
    uint32_t max_prefetch_default_{4};

    std::vector<float> stream_weights_; /* [n_layers, n_streams] */
    std::vector<float> A_;              /* [n_layers, rank, d_model] */
    std::vector<float> B_;              /* [n_layers, n_experts, rank] */
};

/* --------------------------------------------------------------------------
 * 6. Parameterized Direct-NVMe Fixed-Width PLE Streamer
 *    Supports IQ4_NL (72 B), Q2_0 (36 B), TS_PTQ1_0 (28 B), TS_PTQ2_0 (56 B)
 *    + Hybrid Static+S3-FIFO PLE RAM Cache (70% bigram / 30% trigram)
 *    + Sorted QD=64 Prefill Batch + Optional 128x128 Q_ple / H128 Unrotation
 * -------------------------------------------------------------------------- */
enum class PleRowFormat : uint32_t {
    IQ4_NL    = 20,  /* 4 blocks * 18 B = 72 B/row for hdim=128 */
    Q2_0      = 42,  /* 2 blocks * 18 B = 36 B/row for hdim=128 */
    TS_PTQ1_0 = 203, /* 1 block  * 28 B = 28 B/row for hdim=128 */
    TS_PTQ2_0 = 204  /* 1 block  * 56 B = 56 B/row for hdim=128 */
};

struct DirectPleConfig {
    uint64_t      tensor_file_offset{0};
    uint64_t      n_rows{0};
    uint32_t      hdim{128};
    PleRowFormat  format{PleRowFormat::IQ4_NL};
    uint32_t      row_bytes{0};            /* 0 => auto from format & hdim */
    size_t        cache_budget_bytes{256u * 1024u * 1024u};
    float         bigram_budget_ratio{0.70f}; /* 70% bigram / 30% trigram split */
    uint64_t      bigram_row_boundary{0};  /* rows < boundary => bigram partition, else trigram */
    uint32_t      prefill_qd{64};          /* Sorted QD=64 prefill batch depth */
    ts_rotation_t unrot_mode{TS_ROT_NONE}; /* TS_ROT_NONE, TS_ROT_PLE_EIGEN128, or TS_ROT_SIGNED_R128 / EXPLICIT_SIGNS */
    const float*  q_ple_128x128{nullptr};  /* Optional row-major [128, 128] FP32 eigenbasis */
    const int8_t* h128_signs{nullptr};     /* Optional [128] int8 {-1, +1} signs */
};

struct DirectPleStats {
    uint64_t lookups{0};
    uint64_t cache_hits{0};
    uint64_t nvme_reads{0};
    uint64_t straddle_reads{0};
    uint64_t prefill_dedup_saved{0};
};

class DirectPleStreamer {
public:
    DirectPleStreamer();
    ~DirectPleStreamer();

    DirectPleStreamer(const DirectPleStreamer&) = delete;
    DirectPleStreamer& operator=(const DirectPleStreamer&) = delete;

    static uint32_t row_bytes_for(PleRowFormat fmt, uint32_t hdim = 128) noexcept;

    /* Compute single-SQE straddle-safe aligned read window */
    static void compute_straddle_window(
        uint64_t tensor_file_offset,
        uint64_t row_id,
        uint32_t row_bytes,
        uint32_t align_bytes,
        uint64_t* out_read_off,
        uint32_t* out_read_len,
        uint32_t* out_in_page_off) noexcept;

    int open(const char* path, const DirectPleConfig& cfg, const ts_io_open_opts_t* io_opts = nullptr);
    void close();

    /* Pin hot static rows in the bigram or trigram partition (upgrades existing dynamic entries) */
    int pin_hot_rows(const uint64_t* row_ids, size_t count);
    size_t pinned_count() const noexcept;

    /* Fetch raw quantized bytes for `count` rows (decode batch: 16 rows/tok, or prefill batch: deduped & sorted at QD=64) */
    int fetch_rows_raw(
        const uint64_t* row_ids,
        size_t count,
        uint8_t* out_raw_packed,   /* [count * row_bytes] */
        bool is_prefill = false,
        bool insert_into_cache = true);

    /* Fetch & dequantize (+ optional Q_ple / H128 unrotation) to FP32 [count * hdim] */
    int fetch_rows_fp32(
        const uint64_t* row_ids,
        size_t count,
        float* out_fp32,           /* [count * hdim] */
        bool is_prefill = false);

    /* Standalone row dequantizers (IQ4_NL, Q2_0, TS_PTQ1_0, TS_PTQ2_0) + unrotation helpers */
    static void dequant_row(PleRowFormat fmt, const uint8_t* raw, uint32_t hdim, float* out_fp32) noexcept;
    static void unrotate_eigen(const float* in_eig, const float* q_ple, uint32_t hdim, float* out_fp32) noexcept;
    static void unrotate_h128_signed(const float* in_rot, const int8_t* signs, uint32_t hdim, float* out_fp32) noexcept;

    const DirectPleStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = {}; }
    uint32_t row_bytes() const noexcept { return row_bytes_; }
    ts_io_ctx_t* io_ctx() const noexcept { return io_; }

private:
    struct PartitionCache;
    ts_io_ctx_t* io_{nullptr};
    DirectPleConfig cfg_{};
    uint32_t row_bytes_{0};
    uint32_t align_bytes_{4096};
    std::vector<float>  q_ple_;
    std::vector<int8_t> h128_signs_;

    /* Staging buffer registered with io_uring for QD=64 parallel straddle-safe reads */
    void*    stage_buf_{nullptr};
    size_t   stage_slot_bytes_{0};
    uint32_t stage_slots_{0};

    std::unique_ptr<PartitionCache> bigram_cache_;
    std::unique_ptr<PartitionCache> trigram_cache_;
    DirectPleStats stats_{};
};

} /* namespace tritspeed */

#endif /* __cplusplus */

#endif /* TRITSPEED_DIRECT_IO_H */
