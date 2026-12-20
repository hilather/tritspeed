#if defined(__APPLE__)

#include "tritspeed_direct_io.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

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
#include <thread>
#include <unistd.h>
#include <vector>

#if !__has_feature(objc_arc)
#error "ts_direct_io_apple_mtlio.mm MUST be compiled with -fobjc-arc!"
#endif

/* ==========================================================================
 * Apple Silicon Direct-NVMe Async Backend (`MTLIOCommandQueue` + `F_NOCACHE`)
 *
 * Compiled with `-fobjc-arc` for leak-free Metal object lifetime management.
 * - Primary path (internal APFS NVMe, unsandboxed CLI):
 *     `MTLIOCommandQueue` + `MTLIOFileHandle` reading directly into
 *     16 KiB-aligned `MTLBuffer` slabs pinned via `MTLResidencySet` (macOS 15+).
 * - Automatic fallback path (macOS App Sandbox / external USB SSD / non-Metal):
 *     `fcntl(fd, F_NOCACHE, 1)` + `fcntl(fd, F_RDAHEAD, 0)` + concurrent `pread`
 *     worker pool, zero Unified Buffer Cache (UBC) pollution, zero swap!
 * ========================================================================== */

namespace {

constexpr uint32_t kApplePageAlign    = 16384u;
constexpr uint32_t kDefaultWorkers    = 4u;
constexpr uint32_t kDefaultQueueDepth = 128u;

struct AppleWorkItem {
    uint64_t file_offset;
    void*    dst;
    uint32_t length;
    uint64_t user_data;
};

int32_t pread_all_apple(int fd, void* dst, uint32_t length, uint64_t offset,
                        uint64_t file_size, uint32_t* out_bytes) noexcept {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint32_t done = 0;
    const uint64_t expected_eof =
        (offset < file_size) ? std::min<uint64_t>(length, file_size - offset) : 0u;
    while (done < expected_eof) {
        const uint64_t off = offset + done;
        ssize_t n = ::pread(fd, p + done, length - done, static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            return TS_IO_ERR_IO;
        }
        if (n == 0) break;
        done += static_cast<uint32_t>(n);
    }
    if (out_bytes) *out_bytes = done;
    return (static_cast<uint64_t>(done) < expected_eof) ? TS_IO_ERR_SHORT_READ : TS_IO_OK;
}

} // namespace

struct ts_io_ctx {
    int                 fd{-1};
    ts_io_backend_t     backend{TS_IO_BACKEND_APPLE_FNOCACHE};
    int                 is_direct{0};
    uint64_t            file_size{0};
    uint32_t            align_bytes{kApplePageAlign};
    uint32_t            queue_depth{kDefaultQueueDepth};
    std::atomic<size_t> inflight{0};

    std::vector<ts_io_slab_t> slabs;

    /* ARC-managed Metal MTLIO objects */
    id<MTLDevice>              mtl_device{nil};
    id<MTLIOCommandQueue>      mtl_io_queue{nil};
    id<MTLIOFileHandle>        mtl_file_handle{nil};
    std::vector<id<MTLBuffer>> mtl_slab_buffers;
    id                         mtl_residency_set{nil}; /* id<MTLResidencySet> on macOS 15+ */

    /* F_NOCACHE + pread fallback thread pool */
    std::vector<std::thread>  workers;
    std::mutex                work_mu;
    std::condition_variable   work_cv;
    std::deque<AppleWorkItem> work_q;
    bool                      stop_workers{false};

    /* Unified completion queue (fed by MTLIO completion handlers OR pread workers) */
    std::mutex                comp_mu;
    std::condition_variable   comp_cv;
    std::deque<ts_io_cqe_t>   comp_q;
};

namespace {

void apple_pread_worker(ts_io_ctx_t* ctx) {
    for (;;) {
        AppleWorkItem item{};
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
        int32_t st = pread_all_apple(
            ctx->fd, item.dst, item.length, item.file_offset, ctx->file_size, &bytes_read);

        ts_io_cqe_t cqe{item.user_data, st, bytes_read};
        {
            std::lock_guard<std::mutex> lk(ctx->comp_mu);
            ctx->comp_q.push_back(cqe);
        }
        ctx->comp_cv.notify_one();
    }
}

bool try_init_mtlio(ts_io_ctx_t* ctx, const char* path) {
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            /* P0-3: Guard non-UTF8 path -> NSString == nil BEFORE [NSURL fileURLWithPath:]! */
            NSString* ns_path = [NSString stringWithUTF8String:path];
            if (!ns_path) {
                return false;
            }
            /* Share a single process-wide MTLDevice + MTLIOCommandQueue so repeated
             * open/close cycles never exhaust macOS's 64-thread com.Metal.IOThreads GCD soft limit. */
            static dispatch_once_t once_token;
            static id<MTLDevice> shared_dev = nil;
            static id<MTLIOCommandQueue> shared_queue = nil;
            dispatch_once(&once_token, ^{
                shared_dev = MTLCreateSystemDefaultDevice();
                if (shared_dev) {
                    MTLIOCommandQueueDescriptor* qdesc = [[MTLIOCommandQueueDescriptor alloc] init];
                    qdesc.type = MTLIOCommandQueueTypeConcurrent;
                    qdesc.priority = MTLIOPriorityHigh;
                    NSError* qerr = nil;
                    shared_queue = [shared_dev newIOCommandQueueWithDescriptor:qdesc error:&qerr];
                    if (qerr) {
                        shared_queue = nil;
                    }
                }
            });
            id<MTLDevice> dev = shared_dev;
            id<MTLIOCommandQueue> queue = shared_queue;
            if (!dev || !queue) {
                return false;
            }
            NSURL* url = [NSURL fileURLWithPath:ns_path];
            if (!url) {
                return false;
            }
            NSError* err = nil;
            id<MTLIOFileHandle> fh = nil;
            if (@available(macOS 14.0, *)) {
                fh = [dev newIOFileHandleWithURL:url error:&err];
            } else {
                #pragma clang diagnostic push
                #pragma clang diagnostic ignored "-Wdeprecated-declarations"
                fh = [dev newIOHandleWithURL:url error:&err];
                #pragma clang diagnostic pop
            }
            if (!fh || err) {
                return false;
            }
            ctx->mtl_device      = dev;
            ctx->mtl_io_queue    = queue;
            ctx->mtl_file_handle = fh;
            ctx->backend         = TS_IO_BACKEND_APPLE_MTLIO;
            ctx->is_direct       = 1;
            return true;
        }
        return false;
    }
}

} // namespace

extern "C" {

ts_io_ctx_t* ts_io_open(const char* path, const ts_io_open_opts_t* opts) {
    if (!path || path[0] == '\0') {
        return nullptr;
    }
    ts_io_open_opts_t cfg{};
    if (opts) cfg = *opts;

    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return nullptr;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return nullptr;
    }

    /* P1-4: Default direct unless TS_IO_OPEN_BUFFERED is explicitly set */
    int direct = 0;
    const bool want_direct = ((cfg.flags & TS_IO_OPEN_BUFFERED) == 0u);
    if (want_direct) {
        /* Disable macOS Unified Buffer Cache (UBC) & speculative read-ahead -> 0 MB/min swap! */
        if (::fcntl(fd, F_NOCACHE, 1) == 0) {
            direct = 1;
        }
        (void)::fcntl(fd, F_RDAHEAD, 0);
    }

    auto* ctx = new (std::nothrow) ts_io_ctx_t();
    if (!ctx) {
        ::close(fd);
        return nullptr;
    }
    ctx->fd          = fd;
    ctx->is_direct   = direct;
    ctx->file_size   = static_cast<uint64_t>(st.st_size);
    ctx->align_bytes = (cfg.align_bytes >= 4096u && (cfg.align_bytes & (cfg.align_bytes - 1u)) == 0u)
                           ? cfg.align_bytes
                           : kApplePageAlign;
    ctx->queue_depth = (cfg.queue_depth > 0u) ? cfg.queue_depth : kDefaultQueueDepth;

    const bool force_fnocache =
        ts_io_is_preadv2_forced() != 0 ||
        ((cfg.flags & (TS_IO_OPEN_FORCE_FNOCACHE | TS_IO_OPEN_FORCE_PREADV2)) != 0u);

    if (!force_fnocache && want_direct && try_init_mtlio(ctx, path)) {
        return ctx;
    }

    ctx->backend = TS_IO_BACKEND_APPLE_FNOCACHE;
    const uint32_t nw = (cfg.num_threads > 0u) ? cfg.num_threads : kDefaultWorkers;
    ctx->workers.reserve(nw);
    for (uint32_t i = 0; i < nw; ++i) {
        ctx->workers.emplace_back(apple_pread_worker, ctx);
    }
    return ctx;
}

int ts_io_register_slabs(ts_io_ctx_t* ctx, const ts_io_slab_t* slabs, size_t n_slabs) {
    if (!ctx || (n_slabs > 0 && !slabs)) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (ctx->inflight.load(std::memory_order_acquire) > 0) {
        return TS_IO_ERR_QUEUE_FULL;
    }
    /* P1-2: Validate ALL slabs BEFORE mutating ctx->slabs */
    for (size_t i = 0; i < n_slabs; ++i) {
        if (!slabs[i].base || slabs[i].length == 0) {
            return TS_IO_ERR_INVALID_ARG;
        }
    }
    ctx->slabs.assign(slabs, slabs + n_slabs);

    if (ctx->backend == TS_IO_BACKEND_APPLE_MTLIO && ctx->mtl_device) {
        @autoreleasepool {
            ctx->mtl_slab_buffers.clear();
            ctx->mtl_slab_buffers.reserve(n_slabs);
            for (size_t i = 0; i < n_slabs; ++i) {
                id<MTLBuffer> buf = [ctx->mtl_device
                    newBufferWithBytesNoCopy:slabs[i].base
                                      length:slabs[i].length
                                     options:MTLResourceStorageModeShared
                                 deallocator:nil];
                ctx->mtl_slab_buffers.push_back(buf);
            }
#if defined(__MAC_15_0)
            if (@available(macOS 15.0, *)) {
                if (ctx->mtl_residency_set) {
                    [(id<MTLResidencySet>)ctx->mtl_residency_set endResidency];
                    ctx->mtl_residency_set = nil;
                }
                MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
                rdesc.initialCapacity = n_slabs;
                NSError* err = nil;
                id<MTLResidencySet> rset = [ctx->mtl_device newResidencySetWithDescriptor:rdesc error:&err];
                if (rset && !err) {
                    for (id<MTLBuffer> b : ctx->mtl_slab_buffers) {
                        if (b) [rset addAllocation:b];
                    }
                    [rset commit];
                    [rset requestResidency];
                    ctx->mtl_residency_set = rset;
                }
            }
#endif
        }
    }
    return TS_IO_OK;
}

int ts_io_submit_async(ts_io_ctx_t* ctx, const ts_io_req_t* reqs, size_t count) {
    if (!ctx) return TS_IO_ERR_INVALID_ARG;
    if (count == 0) return TS_IO_OK;
    if (!reqs) return TS_IO_ERR_INVALID_ARG;

    for (size_t i = 0; i < count; ++i) {
        if (!reqs[i].dst || reqs[i].length == 0) return TS_IO_ERR_INVALID_ARG;
    }

    if (ctx->backend == TS_IO_BACKEND_APPLE_MTLIO && ctx->mtl_io_queue && ctx->mtl_file_handle) {
        @autoreleasepool {
            if (@available(macOS 13.0, *)) {
                const size_t cur_inflight = ctx->inflight.load(std::memory_order_acquire);
                if (cur_inflight + count > ctx->queue_depth) {
                    return TS_IO_ERR_QUEUE_FULL;
                }

                /* Pre-allocate all required MTLIOCommandBuffer objects before encoding/committing any
                 * so mid-batch allocation failure leaves zero partial commits or inflight increments. */
                std::vector<id<MTLIOCommandBuffer>> cbs(count, nil);
                for (size_t i = 0; i < count; ++i) {
                    if (reqs[i].file_offset < ctx->file_size) {
                        id<MTLIOCommandBuffer> cb = [ctx->mtl_io_queue commandBuffer];
                        if (!cb) {
                            return TS_IO_ERR_QUEUE_FULL;
                        }
                        cbs[i] = cb;
                    }
                }

                for (size_t i = 0; i < count; ++i) {
                    const ts_io_req_t& r = reqs[i];

                    /* P0-3: Clamp read size to EOF BEFORE encoding MTLIO! */
                    if (r.file_offset >= ctx->file_size) {
                        ctx->inflight.fetch_add(1, std::memory_order_release);
                        {
                            std::lock_guard<std::mutex> lk(ctx->comp_mu);
                            ctx->comp_q.push_back(ts_io_cqe_t{r.user_data, TS_IO_OK, 0u});
                        }
                        ctx->comp_cv.notify_one();
                        continue;
                    }
                    const uint32_t clamped_len = static_cast<uint32_t>(
                        std::min<uint64_t>(r.length, ctx->file_size - r.file_offset));

                    id<MTLIOCommandBuffer> cb = cbs[i];

                    bool used_mtl_buf = false;
                    if (r.slab_index >= 0 &&
                        static_cast<size_t>(r.slab_index) < ctx->mtl_slab_buffers.size() &&
                        ctx->mtl_slab_buffers[static_cast<size_t>(r.slab_index)] != nil) {
                        const ts_io_slab_t& s = ctx->slabs[static_cast<size_t>(r.slab_index)];
                        uintptr_t s_lo = reinterpret_cast<uintptr_t>(s.base);
                        uintptr_t d_lo = reinterpret_cast<uintptr_t>(r.dst);
                        if (d_lo >= s_lo && (d_lo - s_lo + clamped_len) <= s.length) {
                            size_t buf_off = static_cast<size_t>(d_lo - s_lo);
                            [cb loadBuffer:ctx->mtl_slab_buffers[static_cast<size_t>(r.slab_index)]
                                    offset:buf_off
                                      size:clamped_len
                              sourceHandle:ctx->mtl_file_handle
                        sourceHandleOffset:r.file_offset];
                            used_mtl_buf = true;
                        }
                    }
                    if (!used_mtl_buf) {
                        [cb loadBytes:r.dst
                                 size:clamped_len
                         sourceHandle:ctx->mtl_file_handle
                   sourceHandleOffset:r.file_offset];
                    }

                    const uint64_t tag = r.user_data;
                    [cb addCompletedHandler:^(id<MTLIOCommandBuffer> completed) {
                        ts_io_cqe_t cqe{};
                        cqe.user_data = tag;
                        if (completed.status == MTLIOStatusComplete) {
                            cqe.status     = TS_IO_OK;
                            cqe.bytes_read = clamped_len;
                        } else {
                            cqe.status     = TS_IO_ERR_IO;
                            cqe.bytes_read = 0;
                        }
                        {
                            std::lock_guard<std::mutex> lk(ctx->comp_mu);
                            ctx->comp_q.push_back(cqe);
                        }
                        ctx->comp_cv.notify_one();
                    }];

                    /* P0-3: Increment atomic inflight BEFORE [cb commit] to prevent completion race! */
                    ctx->inflight.fetch_add(1, std::memory_order_release);
                    [cb commit];
                }
                return TS_IO_OK;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(ctx->work_mu);
        for (size_t i = 0; i < count; ++i) {
            ctx->work_q.push_back(AppleWorkItem{
                reqs[i].file_offset, reqs[i].dst, reqs[i].length, reqs[i].user_data
            });
        }
        ctx->inflight.fetch_add(count, std::memory_order_release);
    }
    ctx->work_cv.notify_all();
    return TS_IO_OK;
}

int ts_io_poll(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqes, size_t max_cqes) {
    if (!ctx || (!out_cqes && max_cqes > 0)) return TS_IO_ERR_INVALID_ARG;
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
    if (!ctx || !out_cqe) return TS_IO_ERR_INVALID_ARG;
    if (ctx->inflight.load(std::memory_order_acquire) == 0) return TS_IO_ERR_NOT_FOUND;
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
    if (!ctx) return TS_IO_ERR_INVALID_ARG;
    size_t completed = 0;
    int first_err = TS_IO_OK;
    while (ctx->inflight.load(std::memory_order_acquire) > 0) {
        ts_io_cqe_t cqe{};
        int rc = ts_io_wait_one(ctx, &cqe);
        if (rc != TS_IO_OK) {
            if (out_count) *out_count = completed;
            return rc;
        }
        if (cqe.status != TS_IO_OK && first_err == TS_IO_OK) first_err = cqe.status;
        if (out_cqes && completed < max_cqes) out_cqes[completed] = cqe;
        ++completed;
    }
    if (out_count) *out_count = completed;
    return first_err;
}

void ts_io_close(ts_io_ctx_t* ctx) {
    if (!ctx) return;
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
            if (t.joinable()) t.join();
        }
        ctx->workers.clear();
    }
    @autoreleasepool {
#if defined(__MAC_15_0)
        if (@available(macOS 15.0, *)) {
            if (ctx->mtl_residency_set) {
                [(id<MTLResidencySet>)ctx->mtl_residency_set endResidency];
                ctx->mtl_residency_set = nil;
            }
        }
#endif
        ctx->mtl_slab_buffers.clear();
        ctx->mtl_file_handle = nil;
        ctx->mtl_io_queue = nil;
        ctx->mtl_device = nil;
    }
    if (ctx->fd >= 0) {
        ::close(ctx->fd);
        ctx->fd = -1;
    }
    delete ctx;
}

ts_io_backend_t ts_io_backend_active(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->backend : TS_IO_BACKEND_AUTO;
}
int ts_io_is_direct(const ts_io_ctx_t* ctx) { return ctx ? ctx->is_direct : 0; }
uint64_t ts_io_file_size(const ts_io_ctx_t* ctx) { return ctx ? ctx->file_size : 0u; }
uint32_t ts_io_align_bytes(const ts_io_ctx_t* ctx) { return ctx ? ctx->align_bytes : kApplePageAlign; }
uint32_t ts_io_queue_depth(const ts_io_ctx_t* ctx) { return ctx ? ctx->queue_depth : kDefaultQueueDepth; }
size_t ts_io_inflight_count(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->inflight.load(std::memory_order_acquire) : 0u;
}

} // extern "C"

#endif /* __APPLE__ */
