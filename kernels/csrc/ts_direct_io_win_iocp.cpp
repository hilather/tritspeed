#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "tritspeed_direct_io.h"

#include <windows.h>
#if !defined(_MSC_VER)
#include <initguid.h>
#endif
#include <dxgi1_4.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#ifdef _MSC_VER
#pragma comment(lib, "dxgi.lib")
#endif

/* ==========================================================================
 * Windows Direct-NVMe Async Backend (IOCP + FILE_FLAG_NO_BUFFERING)
 * + WDDM Local VRAM Budget Guard (`IDXGIAdapter3::QueryVideoMemoryInfo`)
 * ========================================================================== */

namespace {

constexpr uint32_t  kWinDirectAlign    = 4096u;
constexpr uint32_t  kDefaultQueueDepth = 128u;
constexpr ULONG_PTR kIocpKey           = 0x5453494Fu; /* "TSIO" */

struct WinOverlappedReq {
    OVERLAPPED ov{};
    uint64_t   user_data{0};
    uint64_t   file_offset{0};
    uint32_t   req_length{0};
};

std::wstring utf8_to_wide(const char* s) {
    if (!s || !s[0]) return {};
    int needed = ::MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s, -1, &out[0], needed);
    if (!out.empty() && out.back() == L'\0') out.pop_back();
    return out;
}

} // namespace

struct ts_io_ctx {
    HANDLE              file_handle{INVALID_HANDLE_VALUE};
    HANDLE              iocp{nullptr};
    ts_io_backend_t     backend{TS_IO_BACKEND_WIN_IOCP};
    int                 is_direct{0};
    uint64_t            file_size{0};
    uint32_t            align_bytes{kWinDirectAlign};
    uint32_t            queue_depth{kDefaultQueueDepth};
    std::atomic<size_t> inflight{0};
    std::vector<ts_io_slab_t> slabs;
    std::mutex                immediate_mu;
    std::deque<ts_io_cqe_t>   immediate_cqes;
};

extern "C" {

int ts_win_query_wddm_vram_budget(uint32_t adapter_index, ts_win_vram_budget_t* out) {
    if (!out) {
        return TS_IO_ERR_INVALID_ARG;
    }
    std::memset(out, 0, sizeof(*out));
    out->adapter_index = adapter_index;

    IDXGIFactory4* factory = nullptr;
#if defined(_MSC_VER)
    HRESULT hr = ::CreateDXGIFactory1(IID_PPV_ARGS(&factory));
#else
    HRESULT hr = ::CreateDXGIFactory1(IID_IDXGIFactory4, reinterpret_cast<void**>(&factory));
#endif
    if (FAILED(hr) || !factory) {
        return TS_IO_ERR_UNSUPPORTED;
    }

    IDXGIAdapter1* adapter1 = nullptr;
    hr = factory->EnumAdapters1(adapter_index, &adapter1);
    if (FAILED(hr) || !adapter1) {
        factory->Release();
        return TS_IO_ERR_NOT_FOUND;
    }

    IDXGIAdapter3* adapter3 = nullptr;
#if defined(_MSC_VER)
    hr = adapter1->QueryInterface(IID_PPV_ARGS(&adapter3));
#else
    hr = adapter1->QueryInterface(IID_IDXGIAdapter3, reinterpret_cast<void**>(&adapter3));
#endif
    adapter1->Release();
    factory->Release();
    if (FAILED(hr) || !adapter3) {
        return TS_IO_ERR_UNSUPPORTED;
    }

    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    hr = adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info);
    adapter3->Release();
    if (FAILED(hr)) {
        return TS_IO_ERR_IO;
    }

    out->budget_bytes        = static_cast<uint64_t>(info.Budget);
    out->current_usage_bytes = static_cast<uint64_t>(info.CurrentUsage);
    out->available_bytes     = (info.Budget > info.CurrentUsage)
                                   ? static_cast<uint64_t>(info.Budget - info.CurrentUsage)
                                   : 0u;
    out->valid               = 1;
    return TS_IO_OK;
}

ts_io_ctx_t* ts_io_open(const char* path, const ts_io_open_opts_t* opts) {
    if (!path || path[0] == '\0') return nullptr;

    ts_io_open_opts_t cfg{};
    if (opts) cfg = *opts;

    /* P1-4: Default direct unless TS_IO_OPEN_BUFFERED is explicitly set */
    const bool want_direct = ((cfg.flags & TS_IO_OPEN_BUFFERED) == 0u);

    std::wstring wpath = utf8_to_wide(path);
    if (wpath.empty()) return nullptr;

    /* P0-4: Use FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE */
    const DWORD share_mode = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (want_direct) {
        flags |= FILE_FLAG_NO_BUFFERING;
    }

    int direct = want_direct ? 1 : 0;
    HANDLE h = ::CreateFileW(
        wpath.c_str(), GENERIC_READ, share_mode, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE && want_direct) {
        flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        h = ::CreateFileW(
            wpath.c_str(), GENERIC_READ, share_mode, nullptr, OPEN_EXISTING, flags, nullptr);
        direct = 0;
    }
    if (h == INVALID_HANDLE_VALUE) {
        return nullptr;
    }

    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
        ::CloseHandle(h);
        return nullptr;
    }

    HANDLE iocp = ::CreateIoCompletionPort(h, nullptr, kIocpKey, 0);
    if (!iocp) {
        ::CloseHandle(h);
        return nullptr;
    }

    auto* ctx = new (std::nothrow) ts_io_ctx_t();
    if (!ctx) {
        ::CloseHandle(iocp);
        ::CloseHandle(h);
        return nullptr;
    }
    ctx->file_handle = h;
    ctx->iocp        = iocp;
    ctx->backend     = TS_IO_BACKEND_WIN_IOCP;
    ctx->is_direct   = direct;
    ctx->file_size   = static_cast<uint64_t>(li.QuadPart);
    ctx->align_bytes = (cfg.align_bytes >= kWinDirectAlign &&
                        (cfg.align_bytes & (cfg.align_bytes - 1u)) == 0u)
                           ? cfg.align_bytes
                           : kWinDirectAlign;
    ctx->queue_depth = (cfg.queue_depth > 0u) ? cfg.queue_depth : kDefaultQueueDepth;
    return ctx;
}

int ts_io_register_slabs(ts_io_ctx_t* ctx, const ts_io_slab_t* slabs, size_t n_slabs) {
    if (!ctx || (n_slabs > 0 && !slabs)) return TS_IO_ERR_INVALID_ARG;
    if (ctx->inflight.load(std::memory_order_acquire) > 0) return TS_IO_ERR_QUEUE_FULL;
    /* P1-2: Validate ALL slabs BEFORE mutating ctx->slabs */
    for (size_t i = 0; i < n_slabs; ++i) {
        if (!slabs[i].base || slabs[i].length == 0) return TS_IO_ERR_INVALID_ARG;
    }
    ctx->slabs.assign(slabs, slabs + n_slabs);
    return TS_IO_OK;
}

int ts_io_submit_async(ts_io_ctx_t* ctx, const ts_io_req_t* reqs, size_t count) {
    if (!ctx) return TS_IO_ERR_INVALID_ARG;
    if (count == 0) return TS_IO_OK;
    if (!reqs) return TS_IO_ERR_INVALID_ARG;

    const uint64_t eff_align =
        (ctx->align_bytes >= kWinDirectAlign && (ctx->align_bytes & (ctx->align_bytes - 1u)) == 0u)
            ? static_cast<uint64_t>(ctx->align_bytes)
            : static_cast<uint64_t>(kWinDirectAlign);
    const uint64_t mask = eff_align - 1u;
    for (size_t i = 0; i < count; ++i) {
        if (!reqs[i].dst || reqs[i].length == 0) return TS_IO_ERR_INVALID_ARG;
        if (ctx->is_direct) {
            if ((reqs[i].file_offset & mask) != 0u ||
                (reinterpret_cast<uintptr_t>(reqs[i].dst) & mask) != 0u ||
                (static_cast<uint64_t>(reqs[i].length) & mask) != 0u) {
                return TS_IO_ERR_ALIGNMENT;
            }
        }
    }

    /* Pre-allocate all WinOverlappedReq objects up front so OOM leaves zero partial submits */
    std::vector<WinOverlappedReq*> ovs;
    ovs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        auto* ov = new (std::nothrow) WinOverlappedReq();
        if (!ov) {
            for (WinOverlappedReq* p : ovs) {
                delete p;
            }
            return TS_IO_ERR_OOM;
        }
        ov->ov.Offset     = static_cast<DWORD>(reqs[i].file_offset & 0xFFFFFFFFULL);
        ov->ov.OffsetHigh = static_cast<DWORD>(reqs[i].file_offset >> 32);
        ov->user_data     = reqs[i].user_data;
        ov->file_offset   = reqs[i].file_offset;
        ov->req_length    = reqs[i].length;
        ovs.push_back(ov);
    }

    for (size_t i = 0; i < count; ++i) {
        WinOverlappedReq* ov = ovs[i];
        /* Increment inflight BEFORE ReadFile so an immediate IOCP completion cannot race ahead of it. */
        ctx->inflight.fetch_add(1, std::memory_order_release);

        /* P0-4: MUST pass nullptr (NOT &nread) for lpNumberOfBytesRead on FILE_FLAG_OVERLAPPED handles! */
        BOOL ok = ::ReadFile(ctx->file_handle, reqs[i].dst, reqs[i].length, nullptr, &ov->ov);
        if (!ok) {
            DWORD err = ::GetLastError();
            if (err != ERROR_IO_PENDING) {
                delete ov;
                ts_io_cqe_t cqe{};
                cqe.user_data  = reqs[i].user_data;
                cqe.status     = (err == ERROR_HANDLE_EOF) ? TS_IO_OK : TS_IO_ERR_IO;
                cqe.bytes_read = 0;
                {
                    std::lock_guard<std::mutex> lk(ctx->immediate_mu);
                    ctx->immediate_cqes.push_back(cqe);
                }
                /* Keep inflight incremented by 1 for the synthetic CQE queued in immediate_cqes;
                 * ts_io_poll / ts_io_wait_one will decrement it when draining immediate_cqes. */
                continue;
            }
        }
    }
    return TS_IO_OK;
}

namespace {
void decode_win_iocp_cqe(const ts_io_ctx_t* ctx, BOOL ok, DWORD err, DWORD bytes,
                         WinOverlappedReq* wov, ts_io_cqe_t* out) noexcept {
    out->user_data  = wov->user_data;
    out->bytes_read = static_cast<uint32_t>(bytes);
    if (ok) {
        const uint64_t expected_eof =
            (wov->file_offset < ctx->file_size)
                ? std::min<uint64_t>(wov->req_length, ctx->file_size - wov->file_offset)
                : 0u;
        out->status = (static_cast<uint64_t>(bytes) < expected_eof) ? TS_IO_ERR_SHORT_READ : TS_IO_OK;
    } else if (err == ERROR_HANDLE_EOF) {
        /* P0-4: Treat ERROR_HANDLE_EOF with raw_ov != nullptr as TS_IO_OK with bytes_read = 0! */
        out->status     = TS_IO_OK;
        out->bytes_read = 0u;
    } else {
        out->status = TS_IO_ERR_IO;
    }
}
} // namespace

int ts_io_poll(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqes, size_t max_cqes) {
    if (!ctx || (!out_cqes && max_cqes > 0)) return TS_IO_ERR_INVALID_ARG;
    size_t got = 0;
    {
        std::lock_guard<std::mutex> lk(ctx->immediate_mu);
        while (got < max_cqes && !ctx->immediate_cqes.empty()) {
            out_cqes[got++] = ctx->immediate_cqes.front();
            ctx->immediate_cqes.pop_front();
            ctx->inflight.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    for (size_t i = 0; i < got; ++i) {
        ts_io_apply_completion_hooks(&out_cqes[i]);
    }
    while (got < max_cqes && ctx->inflight.load(std::memory_order_acquire) > 0) {
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        LPOVERLAPPED raw_ov = nullptr;
        BOOL ok = ::GetQueuedCompletionStatus(ctx->iocp, &bytes, &key, &raw_ov, 0);
        if (!raw_ov) {
            break;
        }
        const DWORD err = ok ? ERROR_SUCCESS : ::GetLastError();
        auto* wov = reinterpret_cast<WinOverlappedReq*>(raw_ov);
        decode_win_iocp_cqe(ctx, ok, err, bytes, wov, &out_cqes[got]);
        delete wov;
        ctx->inflight.fetch_sub(1, std::memory_order_acq_rel);
        ts_io_apply_completion_hooks(&out_cqes[got]);
        ++got;
    }
    return static_cast<int>(got);
}

int ts_io_wait_one(ts_io_ctx_t* ctx, ts_io_cqe_t* out_cqe) {
    if (!ctx || !out_cqe) return TS_IO_ERR_INVALID_ARG;
    if (ctx->inflight.load(std::memory_order_acquire) == 0) return TS_IO_ERR_NOT_FOUND;
    bool got_immediate = false;
    {
        std::lock_guard<std::mutex> lk(ctx->immediate_mu);
        if (!ctx->immediate_cqes.empty()) {
            *out_cqe = ctx->immediate_cqes.front();
            ctx->immediate_cqes.pop_front();
            ctx->inflight.fetch_sub(1, std::memory_order_acq_rel);
            got_immediate = true;
        }
    }
    if (got_immediate) {
        ts_io_apply_completion_hooks(out_cqe);
        return TS_IO_OK;
    }
    DWORD bytes = 0;
    ULONG_PTR key = 0;
    LPOVERLAPPED raw_ov = nullptr;
    BOOL ok = ::GetQueuedCompletionStatus(ctx->iocp, &bytes, &key, &raw_ov, INFINITE);
    if (!raw_ov) {
        return TS_IO_ERR_IO;
    }
    const DWORD err = ok ? ERROR_SUCCESS : ::GetLastError();
    auto* wov = reinterpret_cast<WinOverlappedReq*>(raw_ov);
    decode_win_iocp_cqe(ctx, ok, err, bytes, wov, out_cqe);
    delete wov;
    ctx->inflight.fetch_sub(1, std::memory_order_acq_rel);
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
        int rc = ts_io_wait_all(ctx, nullptr, 0, nullptr);
        if (rc != TS_IO_OK && ctx->file_handle != INVALID_HANDLE_VALUE) {
            /* P0-4: Cancel any lingering overlapped I/O so kernel never writes freed memory */
            ::CancelIoEx(ctx->file_handle, nullptr);
            while (ctx->inflight.load(std::memory_order_acquire) > 0) {
                ts_io_cqe_t tmp{};
                if (ts_io_wait_one(ctx, &tmp) != TS_IO_OK) break;
            }
        }
    }
    if (ctx->iocp) {
        ::CloseHandle(ctx->iocp);
        ctx->iocp = nullptr;
    }
    if (ctx->file_handle != INVALID_HANDLE_VALUE) {
        ::CloseHandle(ctx->file_handle);
        ctx->file_handle = INVALID_HANDLE_VALUE;
    }
    delete ctx;
}

ts_io_backend_t ts_io_backend_active(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->backend : TS_IO_BACKEND_AUTO;
}
int ts_io_is_direct(const ts_io_ctx_t* ctx) { return ctx ? ctx->is_direct : 0; }
uint64_t ts_io_file_size(const ts_io_ctx_t* ctx) { return ctx ? ctx->file_size : 0u; }
uint32_t ts_io_align_bytes(const ts_io_ctx_t* ctx) { return ctx ? ctx->align_bytes : kWinDirectAlign; }
uint32_t ts_io_queue_depth(const ts_io_ctx_t* ctx) { return ctx ? ctx->queue_depth : kDefaultQueueDepth; }
size_t ts_io_inflight_count(const ts_io_ctx_t* ctx) {
    return ctx ? ctx->inflight.load(std::memory_order_acquire) : 0u;
}

} // extern "C"

#endif /* _WIN32 */
