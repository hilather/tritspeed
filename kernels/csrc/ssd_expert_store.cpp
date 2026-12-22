#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "tritspeed_ssd_store.h"

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) && defined(__SSE4_2__)
#include <nmmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

/* --------------------------------------------------------------------------
 * Compile-time ABI invariants against tritspeed_common.h
 * -------------------------------------------------------------------------- */
static_assert(sizeof(ts_ssd_store_header_t) == 128,
              "ts_ssd_store_header_t ABI size mismatch");
static_assert(offsetof(ts_ssd_store_header_t, header_crc32c) == 124,
              "ts_ssd_store_header_t header_crc32c offset mismatch");
static_assert(sizeof(ts_ssd_index_entry_t) == 64,
              "ts_ssd_index_entry_t ABI size mismatch");
static_assert(sizeof(ts_expert_block_header_t) == 256,
              "ts_expert_block_header_t ABI size mismatch");
static_assert(offsetof(ts_expert_block_header_t, checksum_crc32c) == 36,
              "ts_expert_block_header_t checksum_crc32c offset mismatch");

namespace {

inline size_t align_up(size_t n, size_t align) noexcept {
    return (n + align - 1u) & ~(align - 1u);
}

inline uint64_t align_up_u64(uint64_t n, uint64_t align) noexcept {
    return (n + align - 1u) & ~(align - 1u);
}

inline uint64_t make_key(uint32_t layer_id, uint32_t expert_id) noexcept {
    return (static_cast<uint64_t>(layer_id) << 32) | static_cast<uint64_t>(expert_id);
}

#if !(defined(__x86_64__) && defined(__SSE4_2__)) && \
    !(defined(__aarch64__) && defined(__ARM_FEATURE_CRC32))
struct Crc32cSwTable {
    uint32_t tbl[256];
    Crc32cSwTable() noexcept {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c >> 1) ^ ((c & 1u) ? 0x82F63B78u : 0u);
            }
            tbl[i] = c;
        }
    }
};

const Crc32cSwTable& get_crc32c_table() noexcept {
    static const Crc32cSwTable table;
    return table;
}
#endif

int pread_all(int fd, void* dst, size_t count, uint64_t offset) noexcept {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < count) {
        ssize_t n = ::pread(fd, out + done, count - done,
                            static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            errno = EIO;
            return -1;
        }
        done += static_cast<size_t>(n);
    }
    return 0;
}

struct BatchState {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<size_t> remaining{0};
    std::atomic<int> first_error{TS_SSD_OK};
    bool done{false};
};

struct ReadTask {
    uint32_t layer_id;
    uint32_t expert_id;
    void*    buf;
    size_t   cap;
    int      verify_crc;
    BatchState* state;
};

} // namespace

struct ts_ssd_reader {
    int fd{-1};
    int using_o_direct{0};
    uint64_t file_size{0};
    ts_ssd_store_header_t header{};
    std::vector<ts_ssd_index_entry_t> entries;
    std::unordered_map<uint64_t, size_t> index_map;
    size_t max_block_bytes{0};

    // Pre-allocated fixed aligned buffer pool
    size_t pool_slot_bytes{0};
    std::vector<void*> pool_all;
    std::vector<void*> pool_free;
    std::mutex pool_mu;

    // Persistent worker thread pool for concurrent direct-I/O preads
    int num_io_threads{1};
    std::vector<std::thread> workers;
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<ReadTask> queue;
    bool stop{false};
};

namespace {

int read_expert_impl(
    const ts_ssd_reader_t* r,
    uint32_t               layer_id,
    uint32_t               expert_id,
    void*                  aligned_buf,
    size_t                 buf_cap,
    size_t*                out_block_bytes,
    int                    verify_crc) noexcept
{
    if (!r || !aligned_buf) {
        return TS_SSD_ERR_INVALID_ARG;
    }
    const size_t align = static_cast<size_t>(r->header.align_bytes);
    if ((reinterpret_cast<uintptr_t>(aligned_buf) & (align - 1u)) != 0u) {
        return TS_SSD_ERR_ALIGNMENT;
    }

    auto it = r->index_map.find(make_key(layer_id, expert_id));
    if (it == r->index_map.end()) {
        return TS_SSD_ERR_NOT_FOUND;
    }
    const ts_ssd_index_entry_t& entry = r->entries[it->second];

    if (buf_cap < entry.block_bytes) {
        return TS_SSD_ERR_BUF_TOO_SMALL;
    }

    if (pread_all(r->fd, aligned_buf, entry.block_bytes, entry.file_offset) != 0) {
        return TS_SSD_ERR_IO;
    }

    ts_expert_block_header_t hdr;
    std::memcpy(&hdr, aligned_buf, sizeof(hdr));

    if (hdr.magic != TS_SSD_BLOCK_MAGIC) {
        return TS_SSD_ERR_BAD_MAGIC;
    }
    if (hdr.version != TS_SSD_FORMAT_VER) {
        return TS_SSD_ERR_BAD_VERSION;
    }
    if (hdr.layer_id != layer_id || hdr.expert_id != expert_id ||
        hdr.block_bytes != entry.block_bytes ||
        hdr.payload_bytes != entry.payload_bytes ||
        hdr.payload_bytes < sizeof(ts_expert_block_header_t) ||
        hdr.payload_bytes > hdr.block_bytes) {
        return TS_SSD_ERR_CORRUPT;
    }

    if (verify_crc != 0) {
        const uint8_t* bytes = static_cast<const uint8_t*>(aligned_buf);
        static const uint8_t zero4[4] = {0, 0, 0, 0};
        constexpr size_t crc_off = offsetof(ts_expert_block_header_t, checksum_crc32c);
        uint32_t computed = 0u;
        computed = ts_ssd_crc32c_update(computed, bytes, crc_off);
        computed = ts_ssd_crc32c_update(computed, zero4, sizeof(zero4));
        computed = ts_ssd_crc32c_update(
            computed,
            bytes + crc_off + sizeof(zero4),
            hdr.payload_bytes - (crc_off + sizeof(zero4)));
        if (computed != hdr.checksum_crc32c || computed != entry.checksum_crc32c) {
            return TS_SSD_ERR_CRC_MISMATCH;
        }
    }

    if (out_block_bytes) {
        *out_block_bytes = entry.block_bytes;
    }
    return TS_SSD_OK;
}

void worker_loop(ts_ssd_reader_t* r) {
    for (;;) {
        ReadTask task;
        {
            std::unique_lock<std::mutex> lk(r->q_mu);
            r->q_cv.wait(lk, [r] { return r->stop || !r->queue.empty(); });
            if (r->stop && r->queue.empty()) {
                return;
            }
            task = r->queue.front();
            r->queue.pop_front();
        }

        int rc = read_expert_impl(
            r, task.layer_id, task.expert_id, task.buf, task.cap, nullptr, task.verify_crc);
        if (rc != TS_SSD_OK) {
            int expected = TS_SSD_OK;
            task.state->first_error.compare_exchange_strong(
                expected, rc, std::memory_order_acq_rel);
        }
        if (task.state->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(task.state->mu);
            task.state->done = true;
            task.state->cv.notify_one();
        }
    }
}

} // namespace

extern "C" {

uint32_t ts_ssd_crc32c_update(uint32_t crc, const void* data, size_t len) {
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
    const auto& table = get_crc32c_table().tbl;
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
#endif
}

uint32_t ts_ssd_crc32c(const void* data, size_t len) {
    return ts_ssd_crc32c_update(0u, data, len);
}

void* ts_ssd_alloc_aligned(size_t size) {
    size_t sz = (size == 0) ? TS_SSD_ALIGN : align_up(size, TS_SSD_ALIGN);
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, TS_SSD_ALIGN, sz) != 0) {
        return nullptr;
    }
    return ptr;
}

void ts_ssd_free_aligned(void* ptr) {
    std::free(ptr);
}

ts_ssd_reader_t* ts_ssd_reader_open(
    const char* path,
    int         use_o_direct,
    int         num_io_threads,
    size_t      pool_slots,
    size_t      slot_bytes)
{
    if (!path || path[0] == '\0') {
        return nullptr;
    }

    int fd = -1;
    int direct = 0;
    if (use_o_direct != 0) {
        fd = ::open(path, O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            direct = 1;
        } else if (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOTSUP) {
            fd = ::open(path, O_RDONLY);
            direct = 0;
        } else {
            return nullptr;
        }
    } else {
        fd = ::open(path, O_RDONLY);
        direct = 0;
    }
    if (fd < 0) {
        return nullptr;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(TS_SSD_ALIGN_V1)) {
        ::close(fd);
        return nullptr;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    void* hdr_page = ts_ssd_alloc_aligned(TS_SSD_ALIGN_V1);
    if (!hdr_page) {
        ::close(fd);
        return nullptr;
    }

    if (pread_all(fd, hdr_page, TS_SSD_ALIGN_V1, 0) != 0) {
        // Some virtual/overlay filesystems accept O_DIRECT on open() but reject it on pread()
        if (direct && errno == EINVAL) {
            ::close(fd);
            fd = ::open(path, O_RDONLY);
            direct = 0;
            if (fd < 0 || pread_all(fd, hdr_page, TS_SSD_ALIGN_V1, 0) != 0) {
                ts_ssd_free_aligned(hdr_page);
                if (fd >= 0) ::close(fd);
                return nullptr;
            }
        } else {
            ts_ssd_free_aligned(hdr_page);
            ::close(fd);
            return nullptr;
        }
    }

    ts_ssd_store_header_t hdr{};
    std::memcpy(&hdr, hdr_page, sizeof(hdr));
    ts_ssd_free_aligned(hdr_page);

    const uint64_t align = static_cast<uint64_t>(hdr.align_bytes);
    if (hdr.magic != TS_SSD_STORE_MAGIC ||
        hdr.version != TS_SSD_FORMAT_VER ||
        align < TS_SSD_ALIGN_V1 ||
        (align & (align - 1u)) != 0u ||
        hdr.header_bytes != align ||
        file_size < align ||
        (hdr.index_offset % align) != 0 ||
        (hdr.data_offset % align) != 0 ||
        hdr.index_offset < align ||
        hdr.index_bytes != static_cast<uint64_t>(hdr.total_experts) * sizeof(ts_ssd_index_entry_t) ||
        hdr.index_offset + hdr.index_bytes > hdr.data_offset ||
        hdr.data_offset > file_size) {
        ::close(fd);
        return nullptr;
    }

    const uint32_t expected_hdr_crc = ts_ssd_crc32c(
        &hdr, offsetof(ts_ssd_store_header_t, header_crc32c));
    if (expected_hdr_crc != hdr.header_crc32c) {
        ::close(fd);
        return nullptr;
    }

    auto* r = new (std::nothrow) ts_ssd_reader_t();
    if (!r) {
        ::close(fd);
        return nullptr;
    }
    r->fd = fd;
    r->using_o_direct = direct;
    r->file_size = file_size;
    r->header = hdr;

    // Read & verify index table
    if (hdr.total_experts > 0) {
        const uint64_t index_read_bytes = align_up_u64(hdr.index_bytes, align);
        if (hdr.index_offset + index_read_bytes > file_size) {
            ts_ssd_reader_close(r);
            return nullptr;
        }
        void* idx_buf = nullptr;
        const size_t idx_alloc_align = std::max<size_t>(static_cast<size_t>(align), TS_SSD_ALIGN);
        if (::posix_memalign(&idx_buf, idx_alloc_align, static_cast<size_t>(index_read_bytes)) != 0 || !idx_buf) {
            ts_ssd_reader_close(r);
            return nullptr;
        }
        if (pread_all(r->fd, idx_buf, static_cast<size_t>(index_read_bytes), hdr.index_offset) != 0) {
            ts_ssd_free_aligned(idx_buf);
            ts_ssd_reader_close(r);
            return nullptr;
        }
        const uint32_t expected_idx_crc = ts_ssd_crc32c(idx_buf, static_cast<size_t>(hdr.index_bytes));
        if (expected_idx_crc != hdr.index_crc32c) {
            ts_ssd_free_aligned(idx_buf);
            ts_ssd_reader_close(r);
            return nullptr;
        }

        r->entries.resize(hdr.total_experts);
        std::memcpy(r->entries.data(), idx_buf, static_cast<size_t>(hdr.index_bytes));
        ts_ssd_free_aligned(idx_buf);

        r->index_map.reserve(static_cast<size_t>(hdr.total_experts) * 2u);
        for (size_t i = 0; i < r->entries.size(); ++i) {
            const auto& e = r->entries[i];
            if ((e.file_offset % align) != 0 ||
                (e.block_bytes % align) != 0 ||
                e.block_bytes < align ||
                e.payload_bytes < sizeof(ts_expert_block_header_t) ||
                e.payload_bytes > e.block_bytes ||
                e.file_offset < hdr.data_offset ||
                e.file_offset + e.block_bytes > file_size) {
                ts_ssd_reader_close(r);
                return nullptr;
            }
            const uint64_t key = make_key(e.layer_id, e.expert_id);
            if (!r->index_map.emplace(key, i).second) {
                // Duplicate (layer_id, expert_id)
                ts_ssd_reader_close(r);
                return nullptr;
            }
            if (e.block_bytes > r->max_block_bytes) {
                r->max_block_bytes = e.block_bytes;
            }
        }
    } else {
        // Empty store: verify empty CRC matches index_crc32c
        if (ts_ssd_crc32c(nullptr, 0) != hdr.index_crc32c) {
            ts_ssd_reader_close(r);
            return nullptr;
        }
    }

    // Pre-allocate fixed aligned buffer pool (honoring hdr.align_bytes)
    if (pool_slots > 0) {
        size_t sbytes = slot_bytes;
        if (sbytes == 0) {
            sbytes = (r->max_block_bytes > 0) ? r->max_block_bytes : static_cast<size_t>(align);
        }
        sbytes = align_up(sbytes, static_cast<size_t>(align));
        r->pool_slot_bytes = sbytes;
        r->pool_all.reserve(pool_slots);
        r->pool_free.reserve(pool_slots);
        const size_t pool_align = std::max<size_t>(static_cast<size_t>(align), TS_SSD_ALIGN);
        for (size_t i = 0; i < pool_slots; ++i) {
            void* p = nullptr;
            if (::posix_memalign(&p, pool_align, sbytes) != 0 || !p) {
                ts_ssd_reader_close(r);
                return nullptr;
            }
            r->pool_all.push_back(p);
            r->pool_free.push_back(p);
        }
    }

    // Spawn worker threads for concurrent batch preads
    r->num_io_threads = (num_io_threads > 1) ? num_io_threads : 1;
    if (r->num_io_threads > 1) {
        r->workers.reserve(static_cast<size_t>(r->num_io_threads));
        for (int t = 0; t < r->num_io_threads; ++t) {
            r->workers.emplace_back(worker_loop, r);
        }
    }

    return r;
}

void ts_ssd_reader_close(ts_ssd_reader_t* r) {
    if (!r) {
        return;
    }
    if (!r->workers.empty()) {
        {
            std::lock_guard<std::mutex> lk(r->q_mu);
            r->stop = true;
        }
        r->q_cv.notify_all();
        for (auto& th : r->workers) {
            if (th.joinable()) {
                th.join();
            }
        }
    }
    for (void* p : r->pool_all) {
        ts_ssd_free_aligned(p);
    }
    if (r->fd >= 0) {
        ::close(r->fd);
        r->fd = -1;
    }
    delete r;
}

int ts_ssd_reader_using_o_direct(const ts_ssd_reader_t* r) {
    return r ? r->using_o_direct : 0;
}

int ts_ssd_reader_get_header(const ts_ssd_reader_t* r, ts_ssd_store_header_t* out) {
    if (!r || !out) {
        return TS_SSD_ERR_INVALID_ARG;
    }
    *out = r->header;
    return TS_SSD_OK;
}

int ts_ssd_reader_lookup(
    const ts_ssd_reader_t* r,
    uint32_t               layer_id,
    uint32_t               expert_id,
    ts_ssd_index_entry_t*  out)
{
    if (!r || !out) {
        return TS_SSD_ERR_INVALID_ARG;
    }
    auto it = r->index_map.find(make_key(layer_id, expert_id));
    if (it == r->index_map.end()) {
        return TS_SSD_ERR_NOT_FOUND;
    }
    *out = r->entries[it->second];
    return TS_SSD_OK;
}

size_t ts_ssd_reader_num_entries(const ts_ssd_reader_t* r) {
    return r ? r->entries.size() : 0u;
}

int ts_ssd_reader_get_entry_at(
    const ts_ssd_reader_t* r,
    size_t                 idx,
    ts_ssd_index_entry_t*  out)
{
    if (!r || !out) {
        return TS_SSD_ERR_INVALID_ARG;
    }
    if (idx >= r->entries.size()) {
        return TS_SSD_ERR_NOT_FOUND;
    }
    *out = r->entries[idx];
    return TS_SSD_OK;
}

size_t ts_ssd_reader_max_block_bytes(const ts_ssd_reader_t* r) {
    return r ? r->max_block_bytes : 0u;
}

int ts_ssd_reader_read_expert_into(
    ts_ssd_reader_t* r,
    uint32_t         layer_id,
    uint32_t         expert_id,
    void*            aligned_buf,
    size_t           buf_cap,
    size_t*          out_block_bytes,
    int              verify_crc)
{
    return read_expert_impl(
        r, layer_id, expert_id, aligned_buf, buf_cap, out_block_bytes, verify_crc);
}

int ts_ssd_reader_read_batch(
    ts_ssd_reader_t* r,
    const uint32_t*  layers,
    const uint32_t*  experts,
    void* const*     aligned_bufs,
    const size_t*    buf_caps,
    size_t           count,
    int              verify_crc)
{
    if (!r) {
        return TS_SSD_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return TS_SSD_OK;
    }
    if (!layers || !experts || !aligned_bufs || !buf_caps) {
        return TS_SSD_ERR_INVALID_ARG;
    }

    if (count == 1 || r->workers.empty()) {
        int first_err = TS_SSD_OK;
        for (size_t i = 0; i < count; ++i) {
            int rc = read_expert_impl(
                r, layers[i], experts[i], aligned_bufs[i], buf_caps[i], nullptr, verify_crc);
            if (rc != TS_SSD_OK && first_err == TS_SSD_OK) {
                first_err = rc;
            }
        }
        return first_err;
    }

    BatchState state;
    state.remaining.store(count, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(r->q_mu);
        for (size_t i = 0; i < count; ++i) {
            r->queue.push_back(ReadTask{
                layers[i], experts[i], aligned_bufs[i], buf_caps[i], verify_crc, &state
            });
        }
    }
    r->q_cv.notify_all();

    std::unique_lock<std::mutex> lk(state.mu);
    state.cv.wait(lk, [&state] { return state.done; });
    return state.first_error.load(std::memory_order_acquire);
}

int ts_ssd_reader_pool_acquire(ts_ssd_reader_t* r, void** out_buf, size_t* out_cap) {
    if (!r || !out_buf) {
        return TS_SSD_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lk(r->pool_mu);
    if (r->pool_free.empty()) {
        return TS_SSD_ERR_POOL_EMPTY;
    }
    void* p = r->pool_free.back();
    r->pool_free.pop_back();
    *out_buf = p;
    if (out_cap) {
        *out_cap = r->pool_slot_bytes;
    }
    return TS_SSD_OK;
}

void ts_ssd_reader_pool_release(ts_ssd_reader_t* r, void* buf) {
    if (!r || !buf) {
        return;
    }
    std::lock_guard<std::mutex> lk(r->pool_mu);
    r->pool_free.push_back(buf);
}

const char* ts_ssd_strerror(int err_code) {
    switch (err_code) {
        case TS_SSD_OK:                return "OK";
        case TS_SSD_ERR_IO:            return "I/O error";
        case TS_SSD_ERR_INVALID_ARG:   return "Invalid argument";
        case TS_SSD_ERR_BAD_MAGIC:     return "Bad magic";
        case TS_SSD_ERR_BAD_VERSION:   return "Unsupported format version";
        case TS_SSD_ERR_CRC_MISMATCH:  return "CRC32C checksum mismatch";
        case TS_SSD_ERR_NOT_FOUND:     return "Expert not found";
        case TS_SSD_ERR_BUF_TOO_SMALL: return "Destination buffer too small";
        case TS_SSD_ERR_ALIGNMENT:     return "Buffer does not meet store alignment requirement";
        case TS_SSD_ERR_CORRUPT:       return "Corrupt block header or metadata";
        case TS_SSD_ERR_OOM:           return "Out of memory";
        case TS_SSD_ERR_POOL_EMPTY:    return "Buffer pool exhausted";
        default:                       return "Unknown error";
    }
}

} // extern "C"
