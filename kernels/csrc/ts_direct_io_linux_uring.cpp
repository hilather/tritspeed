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
#include <sys/stat.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
#include <liburing.h>
#endif

namespace {

constexpr uint32_t kDefaultQueueDepth = 128u;
constexpr uint32_t kDefaultWorkers    = 4u;
constexpr uint32_t kLinuxDirectAlign  = 4096u;

struct PreadWorkItem {
    uint64_t file_offset;
    void*    dst;
    uint32_t length;
    uint64_t user_data;
};

int32_t read_all_preadv2(int fd, void* dst, uint32_t length, uint64_t file_offset,
                         uint64_t file_size, uint32_t* out_bytes) noexcept {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint32_t done = 0;
    while (done < length) {
        const uint64_t off = file_offset + done;
        if (off >= file_size) {
            break;
        }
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
        if (file_offset + done >= file_size) {
            break;
        }
    }
    if (out_bytes) {
        *out_bytes = done;
    }
    return TS_IO_OK;
}

} // namespace

struct ts_io_ctx {
    int             fd{-1};
    ts_io_backend_t backend{TS_IO_BACKEND_POSIX_PREADV2};
    int             is_direct{0};
    uint64_t        file_size{0};
    uint32_t        align_bytes{kLinuxDirectAlign};
    uint32_t        queue_depth{kDefaultQueueDepth};
    size_t          inflight{0};

    std::vector<ts_io_slab_t> slabs;

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
    struct io_uring ring{};
    bool            ring_init{false};
    bool            files_registered{false};
    bool            buffers_registered{false};
    std::vector<ts_io_req_t> uring_overflow; /* Safety spillover if batch > ring SQ */
#endif

    /* Fallback preadv2 worker pool (Docker/WSL2 EPERM/ENOSYS or forced fallback) */
    std::vector<std::thread> workers;
    std::mutex               work_mu;
    std::condition_variable  work_cv;
    std::deque<PreadWorkItem> work_q;
    bool                     stop_workers{false};

    std::mutex               comp_mu;
    std::condition_variable  comp_cv;
    std::deque<ts_io_cqe_t>  comp_q;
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

bool dst_within_slab(const ts_io_slab_t& slab, const void* dst, uint32_t len) noexcept {
    if (!slab.base || !dst) {
        return false;
    }
    const uintptr_t s_lo = reinterpret_cast<uintptr_t>(slab.base);
    const uintptr_t s_hi = s_lo + slab.length;
    const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t d_hi = d_lo + len;
    return d_lo >= s_lo && d_hi >= d_lo && d_hi <= s_hi;
}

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
    if (cfg.flags == 0u) {
        cfg.flags = TS_IO_OPEN_DIRECT;
    }
    const uint32_t qd = (cfg.queue_depth > 0u) ? cfg.queue_depth : kDefaultQueueDepth;
    const uint32_t n_workers = (cfg.num_threads > 0u) ? cfg.num_threads : kDefaultWorkers;
    uint32_t align = (cfg.align_bytes >= kLinuxDirectAlign &&
                      (cfg.align_bytes & (cfg.align_bytes - 1u)) == 0u)
                         ? cfg.align_bytes
                         : kLinuxDirectAlign;

    const bool want_direct =
        ((cfg.flags & TS_IO_OPEN_DIRECT) != 0u) && ((cfg.flags & TS_IO_OPEN_BUFFERED) == 0u);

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

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
    if (!force_preadv2) {
        struct io_uring_params params{};
        std::memset(&params, 0, sizeof(params));
        /* CRITICAL: NEVER default to IORING_SETUP_SQPOLL! Only opt-in explicitly. */
        if ((cfg.flags & TS_IO_OPEN_OPT_IN_SQPOLL) != 0u) {
            params.flags |= IORING_SETUP_SQPOLL;
            params.sq_thread_idle = 1000;
        }
        int ret = ::io_uring_queue_init_params(qd, &ctx->ring, &params);
        if (ret == 0) {
            ctx->ring_init = true;
            ctx->backend   = TS_IO_BACKEND_LINUX_URING;
            int fds[1] = { ctx->fd };
            if (::io_uring_register_files(&ctx->ring, fds, 1) == 0) {
                ctx->files_registered = true;
            }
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
    if (ctx->inflight > 0) {
        return TS_IO_ERR_QUEUE_FULL;
    }

    ctx->slabs.assign(slabs, slabs + n_slabs);

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
    if (ctx->backend == TS_IO_BACKEND_LINUX_URING && ctx->ring_init) {
        if (ctx->buffers_registered) {
            ::io_uring_unregister_buffers(&ctx->ring);
            ctx->buffers_registered = false;
        }
        if (n_slabs > 0) {
            std::vector<struct iovec> iovs(n_slabs);
            for (size_t i = 0; i < n_slabs; ++i) {
                if (!slabs[i].base || slabs[i].length == 0) {
                    return TS_IO_ERR_INVALID_ARG;
                }
                iovs[i].iov_base = slabs[i].base;
                iovs[i].iov_len  = slabs[i].length;
            }
            int ret = ::io_uring_register_buffers(&ctx->ring, iovs.data(), static_cast<unsigned>(n_slabs));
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

    const uint64_t align_mask = static_cast<uint64_t>(kLinuxDirectAlign - 1u);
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

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
    if (ctx->backend == TS_IO_BACKEND_LINUX_URING && ctx->ring_init) {
        size_t submitted_now = 0;
        while (submitted_now < count) {
            size_t batched = 0;
            while (submitted_now + batched < count) {
                struct io_uring_sqe* sqe = ::io_uring_get_sqe(&ctx->ring);
                if (!sqe) {
                    break;
                }
                const ts_io_req_t& r = reqs[submitted_now + batched];
                const int target_fd = ctx->files_registered ? 0 : ctx->fd;
                bool use_fixed_buf = false;
                if (ctx->buffers_registered && r.slab_index >= 0 &&
                    static_cast<size_t>(r.slab_index) < ctx->slabs.size()) {
                    if (dst_within_slab(ctx->slabs[static_cast<size_t>(r.slab_index)], r.dst, r.length)) {
                        use_fixed_buf = true;
                    }
                }
                if (use_fixed_buf) {
                    ::io_uring_prep_read_fixed(
                        sqe, target_fd, r.dst, r.length, r.file_offset, r.slab_index);
                } else {
                    ::io_uring_prep_read(sqe, target_fd, r.dst, r.length, r.file_offset);
                }
                if (ctx->files_registered) {
                    sqe->flags |= IOSQE_FIXED_FILE;
                }
                ::io_uring_sqe_set_data64(sqe, r.user_data);
                ++batched;
            }
            if (batched == 0) {
                return TS_IO_ERR_QUEUE_FULL;
            }
            int sret = ::io_uring_submit(&ctx->ring);
            if (sret < 0) {
                return TS_IO_ERR_IO;
            }
            ctx->inflight += batched;
            submitted_now += batched;
        }
        return TS_IO_OK;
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
        ctx->inflight += count;
    }
    ctx->work_cv.notify_all();
    return TS_IO_OK;
}

int ts_io_poll(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqes, size_t max_cqes) {
    if (!ctx || (!out_cqes && max_cqes > 0)) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (max_cqes == 0 || ctx->inflight == 0) {
        return 0;
    }

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
    if (ctx->backend == TS_IO_BACKEND_LINUX_URING && ctx->ring_init) {
        size_t got = 0;
        while (got < max_cqes && ctx->inflight > 0) {
            struct io_uring_cqe* cqe = nullptr;
            int ret = ::io_uring_peek_cqe(&ctx->ring, &cqe);
            if (ret == -EAGAIN || !cqe) {
                break;
            }
            if (ret < 0) {
                return TS_IO_ERR_IO;
            }
            out_cqes[got].user_data = ::io_uring_cqe_get_data64(cqe);
            if (cqe->res < 0) {
                out_cqes[got].status     = (cqe->res == -EINVAL) ? TS_IO_ERR_ALIGNMENT : TS_IO_ERR_IO;
                out_cqes[got].bytes_read = 0;
            } else {
                out_cqes[got].status     = TS_IO_OK;
                out_cqes[got].bytes_read = static_cast<uint32_t>(cqe->res);
            }
            ::io_uring_cqe_seen(&ctx->ring, cqe);
            --ctx->inflight;
            ++got;
        }
        return static_cast<int>(got);
    }
#endif

    std::lock_guard<std::mutex> lk(ctx->comp_mu);
    size_t got = 0;
    while (got < max_cqes && !ctx->comp_q.empty()) {
        out_cqes[got++] = ctx->comp_q.front();
        ctx->comp_q.pop_front();
        if (ctx->inflight > 0) {
            --ctx->inflight;
        }
    }
    return static_cast<int>(got);
}

int ts_io_wait_one(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqe) {
    if (!ctx || !out_cqe) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (ctx->inflight == 0) {
        return TS_IO_ERR_NOT_FOUND;
    }

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
    if (ctx->backend == TS_IO_BACKEND_LINUX_URING && ctx->ring_init) {
        struct io_uring_cqe* cqe = nullptr;
        int ret = 0;
        do {
            ret = ::io_uring_wait_cqe(&ctx->ring, &cqe);
        } while (ret == -EINTR);
        if (ret < 0 || !cqe) {
            return TS_IO_ERR_IO;
        }
        out_cqe->user_data = ::io_uring_cqe_get_data64(cqe);
        if (cqe->res < 0) {
            out_cqe->status     = (cqe->res == -EINVAL) ? TS_IO_ERR_ALIGNMENT : TS_IO_ERR_IO;
            out_cqe->bytes_read = 0;
        } else {
            out_cqe->status     = TS_IO_OK;
            out_cqe->bytes_read = static_cast<uint32_t>(cqe->res);
        }
        ::io_uring_cqe_seen(&ctx->ring, cqe);
        --ctx->inflight;
        return TS_IO_OK;
    }
#endif

    std::unique_lock<std::mutex> lk(ctx->comp_mu);
    ctx->comp_cv.wait(lk, [ctx] { return !ctx->comp_q.empty(); });
    *out_cqe = ctx->comp_q.front();
    ctx->comp_q.pop_front();
    if (ctx->inflight > 0) {
        --ctx->inflight;
    }
    return TS_IO_OK;
}

int ts_io_wait_all(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqes, size_t max_cqes, size_t* out_count) {
    if (!ctx) {
        return TS_IO_ERR_INVALID_ARG;
    }
    size_t completed = 0;
    int first_err = TS_IO_OK;
    while (ctx->inflight > 0) {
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
    /* Drain any in-flight completions cleanly before tearing down */
    if (ctx->inflight > 0) {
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

#if defined(TS_HAVE_LIBURING) && TS_HAVE_LIBURING
    if (ctx->ring_init) {
        if (ctx->buffers_registered) {
            ::io_uring_unregister_buffers(&ctx->ring);
            ctx->buffers_registered = false;
        }
        if (ctx->files_registered) {
            ::io_uring_unregister_files(&ctx->ring);
            ctx->files_registered = false;
        }
        ::io_uring_queue_exit(&ctx->ring);
        ctx->ring_init = false;
    }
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

size_t ts_io_inflight_count(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->inflight : 0u;
}

} // extern "C"

#endif /* __linux__ */
