#if defined(__linux__)

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "tritspeed_direct_io.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if !defined(TS_HAVE_LIBURING) && defined(TS_DIRECT_IO_HAVE_URING)
#define TS_HAVE_LIBURING TS_DIRECT_IO_HAVE_URING
#endif

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
#include <liburing.h>
#define TS_URING_USE_LIBURING 1
#define TS_URING_USE_RAW      0
#define TS_HAVE_URING         1
#elif defined(__linux__) && defined(__NR_io_uring_setup) && \
      defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#include <linux/io_uring.h>
#define TS_URING_USE_LIBURING 0
#define TS_URING_USE_RAW      1
#define TS_HAVE_URING         1
#else
#define TS_URING_USE_LIBURING 0
#define TS_URING_USE_RAW      0
#define TS_HAVE_URING         0
#endif

namespace {

constexpr uint32_t kDefaultQueueDepth = 128u;
constexpr uint32_t kDefaultWorkers    = 4u;
constexpr uint32_t kLinuxDirectAlign  = 4096u;
/* Empirically verified on Linux 7.0 GB10: 2 GiB single iovec returns -EFAULT (-14),
 * whereas 512 MiB chunks succeed cleanly (rc = 0) with IORING_REGISTER_BUFFERS. */
constexpr size_t   kMaxUringIovBytes  = (512ULL * 1024ULL * 1024ULL);

struct PreadWorkItem {
    uint64_t file_offset;
    void*    dst;
    uint32_t length;
    uint64_t user_data;
};

struct UringOpMeta {
    uint64_t user_data{0};
    uint64_t file_offset{0};
    uint32_t length{0};
};

struct RegisteredIovSpan {
    uintptr_t base{0};
    size_t    length{0};
    int32_t   orig_slab_index{0};
    int32_t   iov_index{0};
};

int32_t read_all_preadv2(int fd, void* dst, uint32_t length, uint64_t file_offset,
                         uint64_t file_size, uint32_t* out_bytes) noexcept {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint32_t done = 0;
    const uint64_t expected_eof =
        (file_offset < file_size) ? std::min<uint64_t>(length, file_size - file_offset) : 0u;

    while (done < expected_eof) {
        const uint64_t off = file_offset + done;
        struct iovec iov{};
        iov.iov_base = p + done;
        iov.iov_len  = static_cast<size_t>(length - done);

        ssize_t n = ::preadv2(fd, &iov, 1, static_cast<off_t>(off), 0);
        if (n < 0 && errno == ENOSYS) {
            n = ::pread(fd, p + done, length - done, static_cast<off_t>(off));
        }
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EINVAL) {
                return TS_IO_ERR_ALIGNMENT;
            }
            return TS_IO_ERR_IO;
        }
        if (n == 0) {
            break;
        }
        done += static_cast<uint32_t>(n);
    }
    if (out_bytes) {
        *out_bytes = done;
    }
    if (static_cast<uint64_t>(done) < expected_eof) {
        return TS_IO_ERR_SHORT_READ;
    }
    return TS_IO_OK;
}

#if TS_URING_USE_LIBURING

using ts_uring_ring_t = struct io_uring;

inline int uring_queue_init_params(uint32_t entries, ts_uring_ring_t* ring,
                                   struct io_uring_params* params) noexcept {
    return ::io_uring_queue_init_params(entries, ring, params);
}
inline void uring_queue_exit(ts_uring_ring_t* ring) noexcept {
    ::io_uring_queue_exit(ring);
}
inline int uring_register_files(ts_uring_ring_t* ring, const int* fds, unsigned nr_files) noexcept {
    return ::io_uring_register_files(ring, fds, nr_files);
}
inline int uring_unregister_files(ts_uring_ring_t* ring) noexcept {
    return ::io_uring_unregister_files(ring);
}
inline int uring_register_buffers(ts_uring_ring_t* ring, const struct iovec* iovs, unsigned nr_iovs) noexcept {
    return ::io_uring_register_buffers(ring, iovs, nr_iovs);
}
inline int uring_unregister_buffers(ts_uring_ring_t* ring) noexcept {
    return ::io_uring_unregister_buffers(ring);
}
inline unsigned uring_sq_space_left(const ts_uring_ring_t* ring) noexcept {
    return ::io_uring_sq_space_left(ring);
}
inline unsigned uring_sq_ready(const ts_uring_ring_t* ring) noexcept {
    return ::io_uring_sq_ready(ring);
}
inline struct io_uring_sqe* uring_get_sqe(ts_uring_ring_t* ring) noexcept {
    return ::io_uring_get_sqe(ring);
}
inline void uring_prep_read_fixed(struct io_uring_sqe* sqe, int fd, void* buf,
                                  unsigned nbytes, uint64_t offset, int buf_index) noexcept {
    ::io_uring_prep_read_fixed(sqe, fd, buf, nbytes, offset, buf_index);
}
inline void uring_prep_read(struct io_uring_sqe* sqe, int fd, void* buf,
                            unsigned nbytes, uint64_t offset) noexcept {
    ::io_uring_prep_read(sqe, fd, buf, nbytes, offset);
}
inline void uring_sqe_set_data64(struct io_uring_sqe* sqe, uint64_t data) noexcept {
    ::io_uring_sqe_set_data64(sqe, data);
}
inline uint64_t uring_cqe_get_data64(const struct io_uring_cqe* cqe) noexcept {
    return ::io_uring_cqe_get_data64(cqe);
}
inline int uring_submit(ts_uring_ring_t* ring) noexcept {
    return ::io_uring_submit(ring);
}
inline int uring_peek_cqe(ts_uring_ring_t* ring, struct io_uring_cqe** cqe_ptr) noexcept {
    return ::io_uring_peek_cqe(ring, cqe_ptr);
}
inline int uring_wait_cqe(ts_uring_ring_t* ring, struct io_uring_cqe** cqe_ptr) noexcept {
    return ::io_uring_wait_cqe(ring, cqe_ptr);
}
inline void uring_cqe_seen(ts_uring_ring_t* ring, struct io_uring_cqe* cqe) noexcept {
    ::io_uring_cqe_seen(ring, cqe);
}

#elif TS_URING_USE_RAW

/* Zero-dependency inline raw kernel io_uring wrapper using <linux/io_uring.h> + syscalls + mmap().
 * Mirrors liburing's exact ring semantics, memory ordering (ARM64/x86_64 safe), and DEFER_TASKRUN handling. */
struct ts_raw_uring_sq {
    uint32_t*            khead{nullptr};
    uint32_t*            ktail{nullptr};
    uint32_t*            kflags{nullptr};
    uint32_t*            kdropped{nullptr};
    uint32_t*            array{nullptr};
    struct io_uring_sqe* sqes{nullptr};
    uint32_t             sqe_head{0};
    uint32_t             sqe_tail{0};
    uint32_t             ring_mask{0};
    uint32_t             ring_entries{0};
    void*                ring_ptr{nullptr};
    size_t               ring_sz{0};
    size_t               sqes_sz{0};
};

struct ts_raw_uring_cq {
    uint32_t*            khead{nullptr};
    uint32_t*            ktail{nullptr};
    uint32_t*            koverflow{nullptr};
    struct io_uring_cqe* cqes{nullptr};
    uint32_t             ring_mask{0};
    uint32_t             ring_entries{0};
    void*                ring_ptr{nullptr};
    size_t               ring_sz{0};
};

struct ts_raw_uring {
    ts_raw_uring_sq sq{};
    ts_raw_uring_cq cq{};
    int             ring_fd{-1};
    uint32_t        flags{0};
    uint32_t        features{0};
};

using ts_uring_ring_t = ts_raw_uring;

inline int raw_io_uring_setup(uint32_t entries, struct io_uring_params* params) noexcept {
    long rc = ::syscall(__NR_io_uring_setup, entries, params);
    return (rc < 0) ? -errno : static_cast<int>(rc);
}

inline int raw_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete,
                              uint32_t flags) noexcept {
    long rc = ::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags,
                        static_cast<const void*>(nullptr), static_cast<size_t>(0));
    return (rc < 0) ? -errno : static_cast<int>(rc);
}

inline int raw_io_uring_register(int fd, uint32_t opcode, const void* arg,
                                 uint32_t nr_args) noexcept {
    long rc = ::syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
    return (rc < 0) ? -errno : static_cast<int>(rc);
}

inline int uring_queue_init_params(uint32_t entries, ts_uring_ring_t* ring,
                                   struct io_uring_params* params) noexcept {
    *ring = ts_raw_uring{};
    int fd = raw_io_uring_setup(entries, params);
    if (fd < 0) {
        return fd;
    }

    size_t sq_ring_sz =
        static_cast<size_t>(params->sq_off.array) +
        static_cast<size_t>(params->sq_entries) * sizeof(uint32_t);
    size_t cq_ring_sz =
        static_cast<size_t>(params->cq_off.cqes) +
        static_cast<size_t>(params->cq_entries) * sizeof(struct io_uring_cqe);
    const bool single_mmap = ((params->features & IORING_FEAT_SINGLE_MMAP) != 0u);
    if (single_mmap) {
        if (cq_ring_sz > sq_ring_sz) {
            sq_ring_sz = cq_ring_sz;
        }
        cq_ring_sz = sq_ring_sz;
    }

    void* sq_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        int err = -errno;
        ::close(fd);
        return err;
    }

    void* cq_ptr = sq_ptr;
    if (!single_mmap) {
        cq_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            int err = -errno;
            ::munmap(sq_ptr, sq_ring_sz);
            ::close(fd);
            return err;
        }
    }

    const size_t sqes_sz =
        static_cast<size_t>(params->sq_entries) * sizeof(struct io_uring_sqe);
    void* sqes_ptr = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sqes_ptr == MAP_FAILED) {
        int err = -errno;
        if (!single_mmap) {
            ::munmap(cq_ptr, cq_ring_sz);
        }
        ::munmap(sq_ptr, sq_ring_sz);
        ::close(fd);
        return err;
    }

    auto* sq_base = static_cast<uint8_t*>(sq_ptr);
    auto* cq_base = static_cast<uint8_t*>(cq_ptr);

    ring->ring_fd         = fd;
    ring->flags           = params->flags;
    ring->features        = params->features;

    ring->sq.ring_ptr     = sq_ptr;
    ring->sq.ring_sz      = sq_ring_sz;
    ring->sq.sqes         = static_cast<struct io_uring_sqe*>(sqes_ptr);
    ring->sq.sqes_sz      = sqes_sz;
    ring->sq.khead        = reinterpret_cast<uint32_t*>(sq_base + params->sq_off.head);
    ring->sq.ktail        = reinterpret_cast<uint32_t*>(sq_base + params->sq_off.tail);
    ring->sq.ring_mask    = *reinterpret_cast<uint32_t*>(sq_base + params->sq_off.ring_mask);
    ring->sq.ring_entries = *reinterpret_cast<uint32_t*>(sq_base + params->sq_off.ring_entries);
    ring->sq.kflags       = reinterpret_cast<uint32_t*>(sq_base + params->sq_off.flags);
    ring->sq.kdropped     = reinterpret_cast<uint32_t*>(sq_base + params->sq_off.dropped);
    ring->sq.array        = reinterpret_cast<uint32_t*>(sq_base + params->sq_off.array);
    ring->sq.sqe_head     = 0;
    ring->sq.sqe_tail     = 0;

    ring->cq.ring_ptr     = cq_ptr;
    ring->cq.ring_sz      = cq_ring_sz;
    ring->cq.khead        = reinterpret_cast<uint32_t*>(cq_base + params->cq_off.head);
    ring->cq.ktail        = reinterpret_cast<uint32_t*>(cq_base + params->cq_off.tail);
    ring->cq.ring_mask    = *reinterpret_cast<uint32_t*>(cq_base + params->cq_off.ring_mask);
    ring->cq.ring_entries = *reinterpret_cast<uint32_t*>(cq_base + params->cq_off.ring_entries);
    ring->cq.koverflow    = reinterpret_cast<uint32_t*>(cq_base + params->cq_off.overflow);
    ring->cq.cqes         = reinterpret_cast<struct io_uring_cqe*>(cq_base + params->cq_off.cqes);
    return 0;
}

inline void uring_queue_exit(ts_uring_ring_t* ring) noexcept {
    if (ring->sq.sqes && ring->sq.sqes_sz > 0) {
        ::munmap(ring->sq.sqes, ring->sq.sqes_sz);
    }
    if (ring->cq.ring_ptr && ring->cq.ring_ptr != ring->sq.ring_ptr && ring->cq.ring_sz > 0) {
        ::munmap(ring->cq.ring_ptr, ring->cq.ring_sz);
    }
    if (ring->sq.ring_ptr && ring->sq.ring_sz > 0) {
        ::munmap(ring->sq.ring_ptr, ring->sq.ring_sz);
    }
    if (ring->ring_fd >= 0) {
        ::close(ring->ring_fd);
    }
    *ring = ts_raw_uring{};
}

inline int uring_register_files(ts_uring_ring_t* ring, const int* fds, unsigned nr_files) noexcept {
    return raw_io_uring_register(ring->ring_fd, IORING_REGISTER_FILES, fds, nr_files);
}

inline int uring_unregister_files(ts_uring_ring_t* ring) noexcept {
    return raw_io_uring_register(ring->ring_fd, IORING_UNREGISTER_FILES, nullptr, 0);
}

inline int uring_register_buffers(ts_uring_ring_t* ring, const struct iovec* iovs, unsigned nr_iovs) noexcept {
    return raw_io_uring_register(ring->ring_fd, IORING_REGISTER_BUFFERS, iovs, nr_iovs);
}

inline int uring_unregister_buffers(ts_uring_ring_t* ring) noexcept {
    return raw_io_uring_register(ring->ring_fd, IORING_UNREGISTER_BUFFERS, nullptr, 0);
}

inline uint32_t ts_raw_load_sq_head(const ts_raw_uring* ring) noexcept {
    if (ring->flags & IORING_SETUP_SQPOLL) {
        return __atomic_load_n(ring->sq.khead, __ATOMIC_ACQUIRE);
    }
    return __atomic_load_n(ring->sq.khead, __ATOMIC_RELAXED);
}

inline unsigned uring_sq_ready(const ts_uring_ring_t* ring) noexcept {
    return ring->sq.sqe_tail - ts_raw_load_sq_head(ring);
}

inline unsigned uring_sq_space_left(const ts_uring_ring_t* ring) noexcept {
    return ring->sq.ring_entries - uring_sq_ready(ring);
}

inline struct io_uring_sqe* uring_get_sqe(ts_uring_ring_t* ring) noexcept {
    const uint32_t head = ts_raw_load_sq_head(ring);
    const uint32_t next = ring->sq.sqe_tail + 1u;
    if (next - head <= ring->sq.ring_entries) {
        struct io_uring_sqe* sqe = &ring->sq.sqes[ring->sq.sqe_tail & ring->sq.ring_mask];
        ring->sq.sqe_tail = next;
        return sqe;
    }
    return nullptr;
}

inline void uring_prep_read_fixed(struct io_uring_sqe* sqe, int fd, void* buf,
                                  unsigned nbytes, uint64_t offset, int buf_index) noexcept {
    std::memset(sqe, 0, sizeof(*sqe));
    sqe->opcode    = IORING_OP_READ_FIXED;
    sqe->fd        = fd;
    sqe->off       = offset;
    sqe->addr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buf));
    sqe->len       = nbytes;
    sqe->buf_index = static_cast<__u16>(buf_index);
}

inline void uring_prep_read(struct io_uring_sqe* sqe, int fd, void* buf,
                            unsigned nbytes, uint64_t offset) noexcept {
    std::memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->fd     = fd;
    sqe->off    = offset;
    sqe->addr   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buf));
    sqe->len    = nbytes;
}

inline void uring_sqe_set_data64(struct io_uring_sqe* sqe, uint64_t data) noexcept {
    sqe->user_data = data;
}

inline uint64_t uring_cqe_get_data64(const struct io_uring_cqe* cqe) noexcept {
    return cqe->user_data;
}

inline uint32_t ts_raw_flush_sq(ts_raw_uring* ring) noexcept {
    const uint32_t to_submit = ring->sq.sqe_tail - ring->sq.sqe_head;
    uint32_t tail = __atomic_load_n(ring->sq.ktail, __ATOMIC_RELAXED);
    if (to_submit > 0) {
        const uint32_t mask = ring->sq.ring_mask;
        uint32_t head_idx = ring->sq.sqe_head;
        for (uint32_t i = 0; i < to_submit; ++i) {
            ring->sq.array[tail & mask] = head_idx & mask;
            ++tail;
            ++head_idx;
        }
        ring->sq.sqe_head = head_idx;
        __atomic_store_n(ring->sq.ktail, tail, __ATOMIC_RELEASE);
    }
    return to_submit;
}

inline int uring_submit(ts_uring_ring_t* ring) noexcept {
    const uint32_t flushed = ts_raw_flush_sq(ring);
    if (ring->flags & IORING_SETUP_SQPOLL) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        const uint32_t sq_flags = __atomic_load_n(ring->sq.kflags, __ATOMIC_RELAXED);
        if (sq_flags & IORING_SQ_NEED_WAKEUP) {
            int ret = raw_io_uring_enter(ring->ring_fd, flushed, 0, IORING_ENTER_SQ_WAKEUP);
            if (ret < 0) {
                return ret;
            }
        }
        return static_cast<int>(flushed);
    }

    const uint32_t khead = __atomic_load_n(ring->sq.khead, __ATOMIC_ACQUIRE);
    const uint32_t ktail = __atomic_load_n(ring->sq.ktail, __ATOMIC_RELAXED);
    const uint32_t pending = ktail - khead;
    if (pending == 0) {
        return 0;
    }

    uint32_t enter_flags = 0;
    if (ring->flags & IORING_SETUP_IOPOLL) {
        enter_flags |= IORING_ENTER_GETEVENTS;
    }
    return raw_io_uring_enter(ring->ring_fd, pending, 0, enter_flags);
}

inline int ts_raw_peek_cqe_fast(ts_raw_uring* ring, struct io_uring_cqe** cqe_ptr) noexcept {
    const uint32_t tail = __atomic_load_n(ring->cq.ktail, __ATOMIC_ACQUIRE);
    const uint32_t head = __atomic_load_n(ring->cq.khead, __ATOMIC_RELAXED);
    if (head != tail) {
        *cqe_ptr = &ring->cq.cqes[head & ring->cq.ring_mask];
        return 0;
    }
    *cqe_ptr = nullptr;
    return -EAGAIN;
}

inline int uring_peek_cqe(ts_uring_ring_t* ring, struct io_uring_cqe** cqe_ptr) noexcept {
    if (ts_raw_peek_cqe_fast(ring, cqe_ptr) == 0) {
        return 0;
    }
    const uint32_t sq_flags = __atomic_load_n(ring->sq.kflags, __ATOMIC_ACQUIRE);
    uint32_t flush_mask = IORING_SQ_CQ_OVERFLOW;
#if defined(IORING_SQ_TASKRUN)
    flush_mask |= IORING_SQ_TASKRUN;
#endif
    if ((ring->flags & IORING_SETUP_IOPOLL) || (sq_flags & flush_mask)) {
        int ret = 0;
        do {
            ret = raw_io_uring_enter(ring->ring_fd, 0, 0, IORING_ENTER_GETEVENTS);
        } while (ret == -EINTR);
        if (ret < 0) {
            return ret;
        }
        return ts_raw_peek_cqe_fast(ring, cqe_ptr);
    }
    return -EAGAIN;
}

inline int uring_wait_cqe(ts_uring_ring_t* ring, struct io_uring_cqe** cqe_ptr) noexcept {
    if (ts_raw_peek_cqe_fast(ring, cqe_ptr) == 0) {
        return 0;
    }
    for (;;) {
        int ret = raw_io_uring_enter(ring->ring_fd, 0, 1, IORING_ENTER_GETEVENTS);
        if (ret < 0) {
            if (ret == -EINTR) {
                continue;
            }
            return ret;
        }
        if (ts_raw_peek_cqe_fast(ring, cqe_ptr) == 0) {
            return 0;
        }
    }
}

inline void uring_cqe_seen(ts_uring_ring_t* ring, struct io_uring_cqe* /*cqe*/) noexcept {
    const uint32_t head = __atomic_load_n(ring->cq.khead, __ATOMIC_RELAXED);
    __atomic_store_n(ring->cq.khead, head + 1u, __ATOMIC_RELEASE);
}

#endif /* TS_URING_USE_LIBURING / TS_URING_USE_RAW */

} // namespace

struct ts_io_ctx {
    int                 fd{-1};
    ts_io_backend_t     backend{TS_IO_BACKEND_POSIX_PREADV2};
    int                 is_direct{0};
    uint64_t            file_size{0};
    uint32_t            align_bytes{kLinuxDirectAlign};
    uint32_t            queue_depth{kDefaultQueueDepth};
    std::atomic<size_t> inflight{0};

    std::vector<ts_io_slab_t>      slabs;
    std::vector<RegisteredIovSpan> iov_spans;

#if TS_HAVE_URING
    ts_uring_ring_t          ring{};
    bool                     ring_init{false};
    bool                     ring_fatal{false};
    bool                     files_registered{false};
    bool                     buffers_registered{false};
    bool                     single_issuer_mode{false};
    uint32_t                 open_flags{0};
    size_t                   pending_sq_count{0};
    std::vector<UringOpMeta> op_pool;
    std::vector<uint32_t>    op_free;
#endif

    /* Fallback preadv2 worker pool (Docker/WSL2 EPERM/ENOSYS or forced fallback) */
    std::vector<std::thread>  workers;
    std::mutex                work_mu;
    std::condition_variable   work_cv;
    std::deque<PreadWorkItem> work_q;
    bool                      stop_workers{false};

    std::mutex                comp_mu;
    std::condition_variable   comp_cv;
    std::deque<ts_io_cqe_t>   comp_q;
};

namespace {

void preadv2_worker_loop(ts_io_ctx_t* ctx) {
    for (;;) {
        PreadWorkItem item{};
        {
            std::unique_lock<std::mutex> lk(ctx->work_mu);
            ctx->work_cv.wait(lk, [ctx] { return ctx->stop_workers || !ctx->work_q.empty(); });
            if (ctx->stop_workers && ctx->work_q.empty()) {
                return;
            }
            item = ctx->work_q.front();
            ctx->work_q.pop_front();
        }

        uint32_t bytes_read = 0;
        const int32_t st = read_all_preadv2(
            ctx->fd, item.dst, item.length, item.file_offset, ctx->file_size, &bytes_read);

        ts_io_cqe_t cqe{};
        cqe.user_data  = item.user_data;
        cqe.status     = st;
        cqe.bytes_read = bytes_read;

        {
            std::lock_guard<std::mutex> lk(ctx->comp_mu);
            ctx->comp_q.push_back(cqe);
        }
        ctx->comp_cv.notify_one();
    }
}

#if TS_HAVE_URING
int32_t find_registered_iov(const ts_io_ctx_t* ctx, int32_t slab_index,
                            const void* dst, uint32_t len) noexcept {
    if (!dst || len == 0 || ctx->iov_spans.empty()) {
        return -1;
    }
    const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t d_hi = d_lo + len;
    if (d_hi < d_lo) return -1;

    /* First match exact slab_index when caller provided one; otherwise scan all spans.
     * Note: if a single read spans two 512 MiB chunk boundaries, neither span contains
     * [d_lo, d_hi], so this returns -1 and submit transparently falls back to IORING_OP_READ. */
    if (slab_index >= 0) {
        for (const auto& sp : ctx->iov_spans) {
            if (sp.orig_slab_index == slab_index &&
                d_lo >= sp.base && d_hi <= sp.base + sp.length) {
                return sp.iov_index;
            }
        }
        return -1;
    }

    for (const auto& sp : ctx->iov_spans) {
        if (d_lo >= sp.base && d_hi <= sp.base + sp.length) {
            return sp.iov_index;
        }
    }
    return -1;
}

bool init_uring_ring(ts_io_ctx_t* ctx, uint32_t open_flags, bool allow_single_issuer) noexcept {
    const uint32_t qd = ctx->queue_depth;
    int ret = -1;
    bool used_single_issuer = false;

    const bool want_sqpoll = ((open_flags & TS_IO_OPEN_OPT_IN_SQPOLL) != 0u);
    if (!want_sqpoll && allow_single_issuer) {
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
        struct io_uring_params params{};
        std::memset(&params, 0, sizeof(params));
        params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
#if defined(IORING_SETUP_TASKRUN_FLAG)
        params.flags |= IORING_SETUP_TASKRUN_FLAG;
#endif
        ret = uring_queue_init_params(qd, &ctx->ring, &params);
        if (ret == 0) {
            used_single_issuer = true;
        }
#endif
    }

    if (ret != 0) {
        struct io_uring_params params{};
        std::memset(&params, 0, sizeof(params));
        /* CRITICAL: NEVER default to IORING_SETUP_SQPOLL! Only opt-in explicitly. */
        if (want_sqpoll) {
            params.flags |= IORING_SETUP_SQPOLL;
            params.sq_thread_idle = 1000;
        }
        ret = uring_queue_init_params(qd, &ctx->ring, &params);
        used_single_issuer = false;
    }

    if (ret != 0) {
        return false;
    }

    ctx->ring_init          = true;
    ctx->ring_fatal         = false;
    ctx->single_issuer_mode = used_single_issuer;
    ctx->files_registered   = false;
    ctx->buffers_registered = false;
    ctx->pending_sq_count   = 0;
    ctx->backend            = TS_IO_BACKEND_LINUX_URING;

    ctx->op_pool.resize(qd);
    ctx->op_free.resize(qd);
    for (uint32_t i = 0; i < qd; ++i) {
        ctx->op_free[i] = qd - 1u - i;
    }

    int fds[1] = { ctx->fd };
    if (uring_register_files(&ctx->ring, fds, 1) == 0) {
        ctx->files_registered = true;
    }
    return true;
}

void teardown_uring_ring(ts_io_ctx_t* ctx) noexcept {
    if (!ctx->ring_init) return;
    if (ctx->buffers_registered) {
        uring_unregister_buffers(&ctx->ring);
        ctx->buffers_registered = false;
    }
    if (ctx->files_registered) {
        uring_unregister_files(&ctx->ring);
        ctx->files_registered = false;
    }
    uring_queue_exit(&ctx->ring);
    ctx->ring_init          = false;
    ctx->ring_fatal         = false;
    ctx->single_issuer_mode = false;
    ctx->pending_sq_count   = 0;
}

void register_current_iovs(ts_io_ctx_t* ctx) noexcept {
    if (!ctx->ring_init || ctx->iov_spans.empty()) return;
    std::vector<struct iovec> iovs;
    iovs.reserve(ctx->iov_spans.size());
    for (const auto& sp : ctx->iov_spans) {
        struct iovec iv{};
        iv.iov_base = reinterpret_cast<void*>(sp.base);
        iv.iov_len  = sp.length;
        iovs.push_back(iv);
    }
    int ret = uring_register_buffers(&ctx->ring, iovs.data(), static_cast<unsigned>(iovs.size()));
    if (ret == 0) {
        ctx->buffers_registered = true;
    }
}

void decode_uring_cqe(ts_io_ctx_t* ctx, struct io_uring_cqe* raw_cqe, ts_io_cqe_t* out) noexcept {
    const uint64_t slot = uring_cqe_get_data64(raw_cqe);
    UringOpMeta meta{};
    if (slot < ctx->op_pool.size()) {
        meta = ctx->op_pool[static_cast<size_t>(slot)];
        ctx->op_free.push_back(static_cast<uint32_t>(slot));
    } else {
        meta.user_data = slot;
    }

    out->user_data = meta.user_data;
    if (raw_cqe->res < 0) {
        out->status     = (raw_cqe->res == -EINVAL) ? TS_IO_ERR_ALIGNMENT : TS_IO_ERR_IO;
        out->bytes_read = 0;
    } else {
        const uint32_t got = static_cast<uint32_t>(raw_cqe->res);
        out->bytes_read = got;
        const uint64_t expected_eof =
            (meta.file_offset < ctx->file_size)
                ? std::min<uint64_t>(meta.length, ctx->file_size - meta.file_offset)
                : 0u;
        if (static_cast<uint64_t>(got) < expected_eof) {
            out->status = TS_IO_ERR_SHORT_READ;
        } else {
            out->status = TS_IO_OK;
        }
    }
}
#endif

} // namespace

extern "C" {

ts_io_ctx_t* ts_io_open(const char* path, const ts_io_open_opts_t* opts) {
    if (!path || path[0] == '\0') {
        return nullptr;
    }

    ts_io_open_opts_t cfg{};
    if (opts) {
        cfg = *opts;
    }
    const uint32_t qd = (cfg.queue_depth > 0u) ? cfg.queue_depth : kDefaultQueueDepth;
    const uint32_t n_workers = (cfg.num_threads > 0u) ? cfg.num_threads : kDefaultWorkers;
    const uint32_t align = (cfg.align_bytes >= kLinuxDirectAlign &&
                            (cfg.align_bytes & (cfg.align_bytes - 1u)) == 0u)
                               ? cfg.align_bytes
                               : kLinuxDirectAlign;

    /* P1-4: Default to O_DIRECT unless TS_IO_OPEN_BUFFERED is explicitly requested,
     * so passing TS_IO_OPEN_FORCE_PREADV2 never silently disables O_DIRECT! */
    const bool want_direct = ((cfg.flags & TS_IO_OPEN_BUFFERED) == 0u);

    int fd = -1;
    int direct = 0;
    if (want_direct) {
        if (ts_io_is_direct_einval_forced() != 0) {
            errno = EINVAL;
            fd = -1;
        } else {
            fd = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        }
        if (fd >= 0) {
            direct = 1;
        } else if (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOTSUP || errno == EPERM) {
            /* Automatic buffered fallback (e.g. tmpfs /dev/shm on <6.14 or overlayfs) */
            fd = ::open(path, O_RDONLY | O_CLOEXEC);
            direct = 0;
        } else {
            return nullptr;
        }
    } else {
        fd = ::open(path, O_RDONLY | O_CLOEXEC);
        direct = 0;
    }
    if (fd < 0) {
        return nullptr;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return nullptr;
    }
    const uint64_t fsize = static_cast<uint64_t>(st.st_size);

    /* Probe O_DIRECT read on offset 0: some virtual FS accept O_DIRECT on open()
     * but reject it with EINVAL on the first actual read. */
    if (direct && fsize > 0) {
        void* probe = ts_io_alloc_aligned(kLinuxDirectAlign, kLinuxDirectAlign);
        if (probe) {
            ssize_t pr = ::pread(fd, probe, kLinuxDirectAlign, 0);
            if (pr < 0 && (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOTSUP)) {
                ::close(fd);
                fd = ::open(path, O_RDONLY | O_CLOEXEC);
                direct = 0;
            }
            ts_io_free_aligned(probe);
            if (fd < 0) {
                return nullptr;
            }
        }
    }

    auto* ctx = new (std::nothrow) ts_io_ctx_t();
    if (!ctx) {
        ::close(fd);
        return nullptr;
    }
    ctx->fd          = fd;
    ctx->is_direct   = direct;
    ctx->file_size   = fsize;
    ctx->align_bytes = align;
    ctx->queue_depth = qd;

    const bool force_preadv2 =
        ts_io_is_preadv2_forced() != 0 || ((cfg.flags & TS_IO_OPEN_FORCE_PREADV2) != 0u);

#if TS_HAVE_URING
    ctx->open_flags = cfg.flags;
    if (!force_preadv2) {
        if (init_uring_ring(ctx, cfg.flags, /*allow_single_issuer=*/true)) {
            return ctx;
        }
        /* Automatic runtime fallback to preadv2 worker pool on EPERM/ENOSYS/EINVAL/ENOMEM */
    }
#else
    (void)force_preadv2;
#endif

    ctx->backend = TS_IO_BACKEND_POSIX_PREADV2;
    ctx->workers.reserve(n_workers);
    for (uint32_t i = 0; i < n_workers; ++i) {
        ctx->workers.emplace_back(preadv2_worker_loop, ctx);
    }
    return ctx;
}

int ts_io_register_slabs(ts_io_ctx_t* ctx, const ts_io_slab_t* slabs, size_t n_slabs) {
    if (!ctx) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (n_slabs > 0 && !slabs) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (ctx->inflight.load(std::memory_order_acquire) > 0) {
        return TS_IO_ERR_QUEUE_FULL;
    }
#if TS_HAVE_URING
    if (ctx->pending_sq_count > 0) {
        return TS_IO_ERR_QUEUE_FULL;
    }
#endif

    /* P1-2: Validate ALL slabs BEFORE mutating ctx->slabs or unregistering old buffers! */
    std::vector<struct iovec> iovs;
    std::vector<RegisteredIovSpan> spans;
    iovs.reserve(n_slabs);
    spans.reserve(n_slabs);

    for (size_t i = 0; i < n_slabs; ++i) {
        if (!slabs[i].base || slabs[i].length == 0) {
            return TS_IO_ERR_INVALID_ARG;
        }
        /* Split slabs into <= 512 MiB chunks for IORING_REGISTER_BUFFERS (empirical Linux 7.0 limit) */
        uint8_t* ptr = static_cast<uint8_t*>(slabs[i].base);
        size_t rem   = slabs[i].length;
        while (rem > 0) {
            const size_t chunk = std::min(rem, kMaxUringIovBytes);
            const int32_t iov_idx = static_cast<int32_t>(iovs.size());
            struct iovec iv{};
            iv.iov_base = ptr;
            iv.iov_len  = chunk;
            iovs.push_back(iv);
            spans.push_back(RegisteredIovSpan{
                reinterpret_cast<uintptr_t>(ptr), chunk, static_cast<int32_t>(i), iov_idx
            });
            ptr += chunk;
            rem -= chunk;
        }
    }

    ctx->slabs.assign(slabs, slabs + n_slabs);
    ctx->iov_spans = std::move(spans);

#if TS_HAVE_URING
    if (ctx->backend == TS_IO_BACKEND_LINUX_URING && ctx->ring_init) {
        if (ctx->buffers_registered) {
            uring_unregister_buffers(&ctx->ring);
            ctx->buffers_registered = false;
        }
        if (!iovs.empty()) {
            int ret = uring_register_buffers(&ctx->ring, iovs.data(), static_cast<unsigned>(iovs.size()));
            if (ret == 0) {
                ctx->buffers_registered = true;
            }
            /* Note: if RLIMIT_MEMLOCK prevents fixed buffer registration, we transparently
             * keep using IORING_OP_READ without failing open/register. */
        }
    }
#endif
    return TS_IO_OK;
}

int ts_io_submit_async(ts_io_ctx_t* ctx, const ts_io_req_t* reqs, size_t count) {
    if (!ctx) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return TS_IO_OK;
    }
    if (!reqs) {
        return TS_IO_ERR_INVALID_ARG;
    }

    const uint64_t eff_align =
        (ctx->align_bytes >= kLinuxDirectAlign && (ctx->align_bytes & (ctx->align_bytes - 1u)) == 0u)
            ? static_cast<uint64_t>(ctx->align_bytes)
            : static_cast<uint64_t>(kLinuxDirectAlign);
    const uint64_t align_mask = eff_align - 1u;
    for (size_t i = 0; i < count; ++i) {
        if (!reqs[i].dst || reqs[i].length == 0) {
            return TS_IO_ERR_INVALID_ARG;
        }
        if (ctx->is_direct) {
            if ((reqs[i].file_offset & align_mask) != 0u ||
                (reinterpret_cast<uintptr_t>(reqs[i].dst) & align_mask) != 0u ||
                (static_cast<uint64_t>(reqs[i].length) & align_mask) != 0u) {
                return TS_IO_ERR_ALIGNMENT;
            }
        }
    }

#if TS_HAVE_URING
    if (ctx->backend == TS_IO_BACKEND_LINUX_URING) {
        if (ctx->ring_fatal || !ctx->ring_init) {
            return TS_IO_ERR_IO;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            /* P0-2: Reject up front if batch exceeds remaining ring capacity (zero partial state!) */
            const size_t cur_inflight = ctx->inflight.load(std::memory_order_acquire);
            if (cur_inflight + ctx->pending_sq_count + count > ctx->queue_depth ||
                count > ctx->op_free.size() ||
                uring_sq_space_left(&ctx->ring) < count) {
                return TS_IO_ERR_QUEUE_FULL;
            }

            const unsigned saved_sqe_tail = ctx->ring.sq.sqe_tail;
            const unsigned saved_ktail    = *ctx->ring.sq.ktail;
            std::vector<uint32_t> alloc_slots;
            alloc_slots.reserve(count);

            for (size_t i = 0; i < count; ++i) {
                struct io_uring_sqe* sqe = uring_get_sqe(&ctx->ring);
                if (!sqe) {
                    /* Cleanly rewind un-flushed userspace SQEs and return slots to op_free */
                    ctx->ring.sq.sqe_tail = saved_sqe_tail;
                    for (uint32_t s : alloc_slots) {
                        ctx->op_free.push_back(s);
                    }
                    return TS_IO_ERR_QUEUE_FULL;
                }
                const uint32_t slot = ctx->op_free.back();
                ctx->op_free.pop_back();
                alloc_slots.push_back(slot);

                const ts_io_req_t& r = reqs[i];
                ctx->op_pool[slot] = UringOpMeta{ r.user_data, r.file_offset, r.length };

                const int target_fd = ctx->files_registered ? 0 : ctx->fd;
                const int32_t iov_idx = ctx->buffers_registered
                                            ? find_registered_iov(ctx, r.slab_index, r.dst, r.length)
                                            : -1;
                if (iov_idx >= 0) {
                    uring_prep_read_fixed(sqe, target_fd, r.dst, r.length, r.file_offset, iov_idx);
                } else {
                    uring_prep_read(sqe, target_fd, r.dst, r.length, r.file_offset);
                }
                if (ctx->files_registered) {
                    sqe->flags |= IOSQE_FIXED_FILE;
                }
                uring_sqe_set_data64(sqe, static_cast<uint64_t>(slot));
            }

            /* Conservation invariant: op_free.size() + inflight + pending_sq_count == queue_depth.
             * Once uring_submit() flushes SQEs into the kernel ring (*sq->ktail), any unsubmitted
             * SQEs remain owned by the SQ ring and WILL be consumed on the next submit; therefore
             * if *sq->ktail was advanced we poison the ring (ring_fatal = true) so no subsequent
             * unrelated submit can flush stale SQEs into freed memory! */
            ctx->pending_sq_count += count;

            size_t total_submitted = 0;
            int transient_retries = 0;
            bool need_non_single_issuer_reinit = false;

            auto handle_fatal_submit_failure = [&]() noexcept {
                if (total_submitted == 0 && *ctx->ring.sq.ktail == saved_ktail) {
                    ctx->ring.sq.sqe_tail = saved_sqe_tail;
                    for (uint32_t s : alloc_slots) {
                        ctx->op_free.push_back(s);
                    }
                    ctx->pending_sq_count -= count;
                } else {
                    ctx->ring_fatal = true;
                }
            };

            while (ctx->pending_sq_count > 0) {
                int sret = 0;
                do {
                    sret = uring_submit(&ctx->ring);
                } while (sret == -EINTR);

                if (sret == -EEXIST && attempt == 0 && ctx->single_issuer_mode &&
                    cur_inflight == 0 && total_submitted == 0) {
                    /* Caller opened ctx on one thread and submitted on another thread:
                     * transparently downgrade ring from SINGLE_ISSUER|DEFER_TASKRUN to flags=0. */
                    need_non_single_issuer_reinit = true;
                    break;
                }

                if (sret < 0) {
                    if ((sret == -EAGAIN || sret == -EBUSY) && transient_retries < 4) {
                        ++transient_retries;
                        continue;
                    }
                    handle_fatal_submit_failure();
                    return TS_IO_ERR_IO;
                }
                if (sret == 0) {
                    if (uring_sq_ready(&ctx->ring) == 0) {
                        break;
                    }
                    if (transient_retries < 4) {
                        ++transient_retries;
                        continue;
                    }
                    handle_fatal_submit_failure();
                    return TS_IO_ERR_IO;
                }

                const size_t sub = static_cast<size_t>(sret);
                const size_t accounted = std::min(sub, ctx->pending_sq_count);
                ctx->pending_sq_count -= accounted;
                ctx->inflight.fetch_add(accounted, std::memory_order_release);
                total_submitted += accounted;
            }

            if (need_non_single_issuer_reinit) {
                teardown_uring_ring(ctx);
                if (!init_uring_ring(ctx, ctx->open_flags, /*allow_single_issuer=*/false)) {
                    ctx->ring_fatal = true;
                    return TS_IO_ERR_IO;
                }
                register_current_iovs(ctx);
                continue;
            }

            if (ctx->pending_sq_count > 0) {
                handle_fatal_submit_failure();
                return TS_IO_ERR_IO;
            }
            return TS_IO_OK;
        }
        return TS_IO_ERR_IO;
    }
#endif

    {
        std::lock_guard<std::mutex> lk(ctx->work_mu);
        for (size_t i = 0; i < count; ++i) {
            ctx->work_q.push_back(PreadWorkItem{
                reqs[i].file_offset,
                reqs[i].dst,
                reqs[i].length,
                reqs[i].user_data
            });
        }
        ctx->inflight.fetch_add(count, std::memory_order_release);
    }
    ctx->work_cv.notify_all();
    return TS_IO_OK;
}

int ts_io_poll(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqes, size_t max_cqes) {
    if (!ctx || (!out_cqes && max_cqes > 0)) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (max_cqes == 0 || ctx->inflight.load(std::memory_order_acquire) == 0) {
        return 0;
    }

#if TS_HAVE_URING
    if (ctx->backend == TS_IO_BACKEND_LINUX_URING && ctx->ring_init) {
        size_t got = 0;
        while (got < max_cqes && ctx->inflight.load(std::memory_order_acquire) > 0) {
            struct io_uring_cqe* cqe = nullptr;
            int ret = uring_peek_cqe(&ctx->ring, &cqe);
            if (ret == -EAGAIN) {
                break;
            }
            if (ret < 0) {
                return TS_IO_ERR_IO;
            }
            if (!cqe) {
                break;
            }
            decode_uring_cqe(ctx, cqe, &out_cqes[got]);
            uring_cqe_seen(&ctx->ring, cqe);
            ctx->inflight.fetch_sub(1, std::memory_order_acq_rel);
            ts_io_apply_completion_hooks(&out_cqes[got]);
            ++got;
        }
        return static_cast<int>(got);
    }
#endif

    size_t got = 0;
    {
        std::lock_guard<std::mutex> lk(ctx->comp_mu);
        while (got < max_cqes && !ctx->comp_q.empty()) {
            out_cqes[got++] = ctx->comp_q.front();
            ctx->comp_q.pop_front();
            ctx->inflight.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    for (size_t i = 0; i < got; ++i) {
        ts_io_apply_completion_hooks(&out_cqes[i]);
    }
    return static_cast<int>(got);
}

int ts_io_wait_one(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqe) {
    if (!ctx || !out_cqe) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (ctx->inflight.load(std::memory_order_acquire) == 0) {
        return TS_IO_ERR_NOT_FOUND;
    }

#if TS_HAVE_URING
    if (ctx->backend == TS_IO_BACKEND_LINUX_URING && ctx->ring_init) {
        struct io_uring_cqe* cqe = nullptr;
        int ret = 0;
        do {
            ret = uring_wait_cqe(&ctx->ring, &cqe);
        } while (ret == -EINTR);
        if (ret < 0 || !cqe) {
            return TS_IO_ERR_IO;
        }
        decode_uring_cqe(ctx, cqe, out_cqe);
        uring_cqe_seen(&ctx->ring, cqe);
        ctx->inflight.fetch_sub(1, std::memory_order_acq_rel);
        ts_io_apply_completion_hooks(out_cqe);
        return TS_IO_OK;
    }
#endif

    {
        std::unique_lock<std::mutex> lk(ctx->comp_mu);
        ctx->comp_cv.wait(lk, [ctx] { return !ctx->comp_q.empty(); });
        *out_cqe = ctx->comp_q.front();
        ctx->comp_q.pop_front();
        ctx->inflight.fetch_sub(1, std::memory_order_acq_rel);
    }
    ts_io_apply_completion_hooks(out_cqe);
    return TS_IO_OK;
}

int ts_io_wait_all(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqes, size_t max_cqes, size_t* out_count) {
    if (!ctx) {
        return TS_IO_ERR_INVALID_ARG;
    }
    size_t completed = 0;
    int first_err = TS_IO_OK;
    while (ctx->inflight.load(std::memory_order_acquire) > 0) {
        ts_io_cqe_t cqe{};
        int rc = ts_io_wait_one(ctx, &cqe);
        if (rc != TS_IO_OK) {
            if (out_count) *out_count = completed;
            return rc;
        }
        if (cqe.status != TS_IO_OK && first_err == TS_IO_OK) {
            first_err = cqe.status;
        }
        if (out_cqes && completed < max_cqes) {
            out_cqes[completed] = cqe;
        }
        ++completed;
    }
    if (out_count) {
        *out_count = completed;
    }
    return first_err;
}

void ts_io_close(ts_io_ctx_t* ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->inflight.load(std::memory_order_acquire) > 0) {
        ts_io_wait_all(ctx, nullptr, 0, nullptr);
    }

    if (!ctx->workers.empty()) {
        {
            std::lock_guard<std::mutex> lk(ctx->work_mu);
            ctx->stop_workers = true;
        }
        ctx->work_cv.notify_all();
        for (auto& t : ctx->workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        ctx->workers.clear();
    }

#if TS_HAVE_URING
    teardown_uring_ring(ctx);
#endif

    if (ctx->fd >= 0) {
        ::close(ctx->fd);
        ctx->fd = -1;
    }
    delete ctx;
}

ts_io_backend_t ts_io_backend_active(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->backend : TS_IO_BACKEND_AUTO;
}

int ts_io_is_direct(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->is_direct : 0;
}

uint64_t ts_io_file_size(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->file_size : 0u;
}

uint32_t ts_io_align_bytes(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->align_bytes : kLinuxDirectAlign;
}

uint32_t ts_io_queue_depth(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->queue_depth : kDefaultQueueDepth;
}

size_t ts_io_inflight_count(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->inflight.load(std::memory_order_acquire) : 0u;
}

} // extern "C"

#endif /* __linux__ */
