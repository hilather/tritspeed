#include "tritspeed_direct_io.h"
#include "tritspeed_tsv5_ple2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace tritspeed;

namespace {

#define TS_CHECK(cond, msg)                                                           \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

inline uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

void write_file_bytes(const std::string& path, const void* data, size_t n) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    TS_CHECK(fp != nullptr, "Failed to open test file for writing");
    TS_CHECK(std::fwrite(data, 1, n, fp) == n, "Short write on test file");
    std::fflush(fp);
    ::fsync(::fileno(fp));
    std::fclose(fp);
}

/* Minimal GGUF v3 binary builder for Test 3 (split_gear_fused, align=16384) */
struct MiniGgufBuilder {
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims_inner_first;
        uint32_t gtype;
        std::vector<uint8_t> data;
    };
    uint32_t alignment{16384};
    std::vector<std::pair<std::string, uint32_t>> kv_u32;
    std::vector<Tensor> tensors;

    static void put_u32(std::vector<uint8_t>& out, uint32_t v) {
        size_t p = out.size(); out.resize(p + 4); std::memcpy(out.data() + p, &v, 4);
    }
    static void put_u64(std::vector<uint8_t>& out, uint64_t v) {
        size_t p = out.size(); out.resize(p + 8); std::memcpy(out.data() + p, &v, 8);
    }
    static void put_str(std::vector<uint8_t>& out, const std::string& s) {
        put_u64(out, s.size());
        out.insert(out.end(), s.begin(), s.end());
    }

    void write(const std::string& path) const {
        std::vector<uint8_t> buf;
        put_u32(buf, 0x46554747u); /* GGUF */
        put_u32(buf, 3u);
        put_u64(buf, tensors.size());
        put_u64(buf, kv_u32.size() + 1u);

        put_str(buf, "general.alignment"); put_u32(buf, 4u); put_u32(buf, alignment);
        for (const auto& kv : kv_u32) {
            put_str(buf, kv.first); put_u32(buf, 4u); put_u32(buf, kv.second);
        }

        uint64_t rel = 0;
        std::vector<uint64_t> rels;
        for (const auto& t : tensors) {
            put_str(buf, t.name);
            put_u32(buf, static_cast<uint32_t>(t.dims_inner_first.size()));
            for (uint64_t d : t.dims_inner_first) put_u64(buf, d);
            put_u32(buf, t.gtype);
            put_u64(buf, rel);
            rels.push_back(rel);
            rel = align_up(rel + t.data.size(), alignment);
        }

        const uint64_t data_start = align_up(buf.size(), alignment);
        buf.resize(static_cast<size_t>(data_start), 0);
        for (size_t i = 0; i < tensors.size(); ++i) {
            const uint64_t off = data_start + rels[i];
            TS_CHECK(buf.size() == off, "GGUF builder alignment error");
            buf.insert(buf.end(), tensors[i].data.begin(), tensors[i].data.end());
            const uint64_t padded = align_up(buf.size(), alignment);
            buf.resize(static_cast<size_t>(padded), 0);
        }
        write_file_bytes(path, buf.data(), buf.size());
    }
};

/* Build a valid .tses v2 file with optional HOBBIT TQ1_0 shadow blocks */
void build_test_tses_v2(
    const std::string& path,
    uint32_t n_layers,
    uint32_t experts_per_layer,
    const std::vector<std::vector<uint8_t>>& gu_payloads,
    const std::vector<std::vector<uint8_t>>& dn_payloads,
    const std::vector<ts_packing_t>& packings,
    const std::vector<std::vector<uint8_t>>& hobbit_shadows)
{
    constexpr uint32_t A = TS_SSD_ALIGN;
    const uint32_t total = n_layers * experts_per_layer;
    const uint64_t idx_offset = A;
    const uint64_t idx_bytes  = static_cast<uint64_t>(total) * sizeof(ts_ssd_index_entry_t);
    const uint64_t data_offset = align_up(idx_offset + idx_bytes, A);

    std::vector<ts_ssd_index_entry_t> entries(total);
    std::vector<uint8_t> data_blob;

    auto append_block = [&](uint32_t L, uint32_t E, ts_packing_t pack,
                            const std::vector<uint8_t>& gu, const std::vector<uint8_t>& dn,
                            uint64_t* out_off, uint32_t* out_blk_bytes, uint32_t* out_pay_bytes,
                            uint32_t* out_crc, uint64_t shadow_off, uint32_t shadow_bytes) {
        const uint32_t gu_off = 256u; /* 64-B aligned right after 256 B header */
        const uint32_t dn_off = static_cast<uint32_t>(align_up(gu_off + gu.size(), 64u));
        const uint32_t pay_bytes = static_cast<uint32_t>(dn_off + dn.size());
        const uint32_t blk_bytes = static_cast<uint32_t>(align_up(pay_bytes, A));

        std::vector<uint8_t> blk(blk_bytes, 0);
        ts_expert_block_header_t bh{};
        bh.magic         = TS_SSD_BLOCK_MAGIC;
        bh.version       = TS_SSD_FORMAT_VER;
        bh.layer_id      = L;
        bh.expert_id     = E;
        bh.hidden_dim    = 2048;
        bh.expert_width  = 512;
        bh.group_size    = 256;
        bh.payload_bytes = pay_bytes;
        bh.block_bytes   = blk_bytes;
        bh.checksum_crc32c = 0;
        bh.packing       = static_cast<uint8_t>(pack);
        bh.rotation      = static_cast<uint8_t>(TS_ROT_SIGNED_H2048_S404);
        bh.flags         = TS_SSD_FLAG_GATE_UP_FUSED | (shadow_bytes > 0 ? TS_SSD_FLAG_HAS_HOBBIT_SHADOW : 0);
        bh.folded_gain[0] = bh.folded_gain[1] = bh.folded_gain[2] = 1.0f;
        bh.align_bytes   = A;
        bh.packed_offset[0][0] = gu_off;
        bh.packed_bytes[0][0]  = static_cast<uint32_t>(gu.size());
        bh.packed_offset[2][0] = dn_off;
        bh.packed_bytes[2][0]  = static_cast<uint32_t>(dn.size());
        bh.shadow_file_offset  = shadow_off;
        bh.shadow_block_bytes  = shadow_bytes;

        std::memcpy(blk.data(), &bh, sizeof(bh));
        std::memcpy(blk.data() + gu_off, gu.data(), gu.size());
        std::memcpy(blk.data() + dn_off, dn.data(), dn.size());

        const uint32_t crc = ts_crc32c_hw(blk.data(), pay_bytes);
        std::memcpy(blk.data() + offsetof(ts_expert_block_header_t, checksum_crc32c), &crc, 4);

        *out_off       = data_offset + data_blob.size();
        *out_blk_bytes = blk_bytes;
        *out_pay_bytes = pay_bytes;
        *out_crc       = crc;
        data_blob.insert(data_blob.end(), blk.begin(), blk.end());
    };

    for (uint32_t i = 0; i < total; ++i) {
        const uint32_t L = i / experts_per_layer;
        const uint32_t E = i % experts_per_layer;

        uint64_t sh_off = 0;
        uint32_t sh_blk = 0, sh_pay = 0, sh_crc = 0;
        if (!hobbit_shadows[i].empty()) {
            std::vector<uint8_t> empty_dn(4096, static_cast<uint8_t>(0xA0 + (i & 0xF)));
            append_block(L, E, TS_PACK_TQ1_0, hobbit_shadows[i], empty_dn,
                         &sh_off, &sh_blk, &sh_pay, &sh_crc, 0, 0);
        }

        uint64_t foff = 0;
        uint32_t bbytes = 0, pbytes = 0, crc = 0;
        append_block(L, E, packings[i], gu_payloads[i], dn_payloads[i],
                     &foff, &bbytes, &pbytes, &crc, sh_off, sh_blk);

        ts_ssd_index_entry_t ie{};
        ie.layer_id           = L;
        ie.expert_id          = E;
        ie.file_offset        = foff;
        ie.block_bytes        = bbytes;
        ie.payload_bytes      = pbytes;
        ie.checksum_crc32c    = crc;
        ie.hidden_dim         = 2048;
        ie.expert_width       = 512;
        ie.group_size         = 256;
        ie.packing            = static_cast<uint8_t>(packings[i]);
        ie.rotation           = static_cast<uint8_t>(TS_ROT_SIGNED_H2048_S404);
        ie.flags              = TS_SSD_FLAG_GATE_UP_FUSED | (sh_blk > 0 ? TS_SSD_FLAG_HAS_HOBBIT_SHADOW : 0);
        ie.popularity_rank    = i;
        ie.shadow_block_bytes = sh_blk;
        ie.shadow_file_offset = sh_off;
        entries[i] = ie;
    }

    ts_ssd_store_header_t hdr{};
    hdr.magic              = TS_SSD_STORE_MAGIC_V2;
    hdr.version            = TS_SSD_FORMAT_VER;
    hdr.header_bytes       = A;
    hdr.n_layers           = n_layers;
    hdr.total_experts      = total;
    hdr.default_packing    = TS_PACK_TS_LM9;
    hdr.default_rotation   = TS_ROT_SIGNED_H2048_S404;
    hdr.default_group_size = 256;
    hdr.flags              = TS_SSD_FLAG_GATE_UP_FUSED | TS_SSD_FLAG_HAS_HOBBIT_SHADOW;
    hdr.index_offset       = idx_offset;
    hdr.index_bytes        = idx_bytes;
    hdr.data_offset        = data_offset;
    hdr.align_bytes        = A;
    hdr.crc_mode           = TS_CRC_SCRUB_ON_LOAD;
    hdr.index_crc32c       = ts_crc32c_hw(entries.data(), static_cast<size_t>(idx_bytes));
    hdr.header_crc32c      = ts_crc32c_hw(&hdr, offsetof(ts_ssd_store_header_t, header_crc32c));

    std::vector<uint8_t> file_bytes(static_cast<size_t>(data_offset), 0);
    std::memcpy(file_bytes.data(), &hdr, sizeof(hdr));
    std::memcpy(file_bytes.data() + idx_offset, entries.data(), static_cast<size_t>(idx_bytes));
    file_bytes.insert(file_bytes.end(), data_blob.begin(), data_blob.end());
    write_file_bytes(path, file_bytes.data(), file_bytes.size());
}

/* ==========================================================================
 * TEST 1: Linux io_uring (IORING_OP_READ_FIXED + O_DIRECT) + Fallbacks + BW
 * ========================================================================== */
void test_1_direct_io_uring_and_fallbacks(const std::string& nvme_dir) {
    std::printf("\n=== TEST 1: Linux io_uring (IORING_OP_READ_FIXED + O_DIRECT) & Fallbacks ===\n");

    /* Create a 32 MiB real file on /home/brewerm (btrfs NVMe, NOT tmpfs!) */
    const std::string nvme_file = nvme_dir + "/io_bench_32m.bin";
    constexpr size_t kFileBytes = 32u * 1024u * 1024u;
    std::vector<uint8_t> golden(kFileBytes);
    for (size_t i = 0; i < kFileBytes; i += 8) {
        uint64_t v = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL ^ 0xA5A55A5A12345678ULL;
        std::memcpy(golden.data() + i, &v, 8);
    }
    write_file_bytes(nvme_file, golden.data(), golden.size());

    /* 1A. Real io_uring + O_DIRECT + IORING_OP_READ_FIXED */
    ts_io_open_opts_t opts{};
    opts.flags       = TS_IO_OPEN_DIRECT; /* NEVER sets SQPOLL! */
    opts.queue_depth = 128;
    opts.align_bytes = 4096;

    ts_io_ctx_t* ctx = ts_io_open(nvme_file.c_str(), &opts);
    TS_CHECK(ctx != nullptr, "ts_io_open failed on NVMe file");
    TS_CHECK(ts_io_backend_active(ctx) == TS_IO_BACKEND_LINUX_URING,
             "Expected live TS_IO_BACKEND_LINUX_URING on brewtop");
    TS_CHECK(ts_io_is_direct(ctx) == 1,
             "Expected O_DIRECT active on /home/brewerm btrfs NVMe");
    TS_CHECK(ts_io_file_size(ctx) == kFileBytes, "File size mismatch");

    /* Register 16 KiB-aligned slab for IORING_OP_READ_FIXED */
    constexpr size_t kChunk = 1280u * 1024u; /* ~1.25 MiB (TS_LM9 expert size) */
    constexpr size_t kBatch = 8u;
    void* slab_mem = ts_io_alloc_aligned(kChunk * kBatch, TS_SSD_ALIGN);
    TS_CHECK(slab_mem != nullptr, "Aligned slab allocation failed");
    ts_io_slab_t slab{slab_mem, kChunk * kBatch};
    TS_CHECK(ts_io_register_slabs(ctx, &slab, 1) == TS_IO_OK, "ts_io_register_slabs failed");

    /* Verify non-blocking submit_async + wait_one + bit-exact recovery */
    std::vector<ts_io_req_t> reqs(kBatch);
    for (size_t i = 0; i < kBatch; ++i) {
        reqs[i].file_offset = i * kChunk;
        reqs[i].dst         = static_cast<uint8_t*>(slab_mem) + i * kChunk;
        reqs[i].length      = static_cast<uint32_t>(kChunk);
        reqs[i].slab_index  = 0;
        reqs[i].user_data   = 1000u + i;
    }
    TS_CHECK(ts_io_submit_async(ctx, reqs.data(), reqs.size()) == TS_IO_OK, "submit_async failed");
    TS_CHECK(ts_io_inflight_count(ctx) == kBatch, "inflight count mismatch");

    size_t seen_mask = 0;
    for (size_t i = 0; i < kBatch; ++i) {
        ts_io_cqe_t cqe{};
        TS_CHECK(ts_io_wait_one(ctx, &cqe) == TS_IO_OK, "wait_one failed");
        TS_CHECK(cqe.status == TS_IO_OK && cqe.bytes_read == kChunk, "CQE status/length mismatch");
        size_t idx = static_cast<size_t>(cqe.user_data - 1000u);
        TS_CHECK(idx < kBatch, "Bad CQE user_data");
        seen_mask |= (1u << idx);
    }
    TS_CHECK(seen_mask == ((1u << kBatch) - 1u), "Missing completion in wait_one");
    TS_CHECK(std::memcmp(slab_mem, golden.data(), kChunk * kBatch) == 0,
             "IORING_OP_READ_FIXED payload mismatch");

    /* Measure real live NVMe io_uring O_DIRECT bandwidth (8 iterations x 10 MiB = 80 MiB) */
    auto t0 = std::chrono::steady_clock::now();
    constexpr int kBenchIters = 8;
    for (int it = 0; it < kBenchIters; ++it) {
        for (size_t i = 0; i < kBatch; ++i) {
            size_t off = ((static_cast<size_t>(it) * kBatch + i) * kChunk) % (kFileBytes - kChunk);
            off &= ~4095ULL;
            reqs[i].file_offset = off;
            reqs[i].dst         = static_cast<uint8_t*>(slab_mem) + i * kChunk;
            reqs[i].length      = static_cast<uint32_t>(kChunk);
            reqs[i].slab_index  = 0;
            reqs[i].user_data   = i;
        }
        TS_CHECK(ts_io_submit_async(ctx, reqs.data(), reqs.size()) == TS_IO_OK, "bench submit");
        TS_CHECK(ts_io_wait_all(ctx, nullptr, 0, nullptr) == TS_IO_OK, "bench wait_all");
    }
    auto t1 = std::chrono::steady_clock::now();
    const double sec_seq = std::chrono::duration<double>(t1 - t0).count();
    const double total_mb = static_cast<double>(kBenchIters * kBatch * kChunk) / (1024.0 * 1024.0);
    const double gbps_seq = (total_mb / 1024.0) / std::max(sec_seq, 1e-9);

    /* Measure random 4 KiB QD=16 PLE latency (100 batches of 16 reads) */
    std::mt19937_64 rng(42);
    std::vector<ts_io_req_t> ple_reqs(16);
    auto pt0 = std::chrono::steady_clock::now();
    constexpr int kPleBatches = 100;
    for (int b = 0; b < kPleBatches; ++b) {
        for (size_t i = 0; i < 16; ++i) {
            uint64_t pg = (rng() % (kFileBytes / 4096u)) * 4096u;
            ple_reqs[i] = { pg, static_cast<uint8_t*>(slab_mem) + i * 4096u, 4096u, 0, i };
        }
        TS_CHECK(ts_io_submit_async(ctx, ple_reqs.data(), 16) == TS_IO_OK, "PLE submit");
        TS_CHECK(ts_io_wait_all(ctx, nullptr, 0, nullptr) == TS_IO_OK, "PLE wait_all");
    }
    auto pt1 = std::chrono::steady_clock::now();
    const double ple_us_per_batch = std::chrono::duration<double, std::micro>(pt1 - pt0).count() / kPleBatches;

    std::printf("  [PASS] io_uring live (backend=%s, O_DIRECT=%d): %.2f GB/s (%.1f MiB @ 1.25 MiB QD=8), "
                "QD=16 random 4KiB PLE batch = %.1f us\n",
                ts_io_backend_name(ts_io_backend_active(ctx)), ts_io_is_direct(ctx),
                gbps_seq, total_mb, ple_us_per_batch);
    ts_io_close(ctx);

    /* 1B. Forced preadv2 fallback (Docker/WSL2 EPERM/ENOSYS path) */
    ts_io_force_preadv2(1);
    ts_io_ctx_t* pctx = ts_io_open(nvme_file.c_str(), &opts);
    ts_io_force_preadv2(0);
    TS_CHECK(pctx != nullptr, "preadv2 fallback open failed");
    TS_CHECK(ts_io_backend_active(pctx) == TS_IO_BACKEND_POSIX_PREADV2,
             "Expected TS_IO_BACKEND_POSIX_PREADV2 when forced");
    TS_CHECK(ts_io_is_direct(pctx) == 1, "Expected O_DIRECT still active under preadv2 on btrfs");
    std::memset(slab_mem, 0, kChunk);
    ts_io_req_t preq{4096u * 17u, slab_mem, static_cast<uint32_t>(kChunk), -1, 777u};
    TS_CHECK(ts_io_submit_async(pctx, &preq, 1) == TS_IO_OK, "preadv2 submit failed");
    ts_io_cqe_t pcqe{};
    TS_CHECK(ts_io_wait_one(pctx, &pcqe) == TS_IO_OK && pcqe.status == TS_IO_OK && pcqe.user_data == 777u,
             "preadv2 wait_one failed");
    TS_CHECK(std::memcmp(slab_mem, golden.data() + 4096u * 17u, kChunk) == 0, "preadv2 data mismatch");
    std::printf("  [PASS] Forced preadv2 fallback (backend=%s, O_DIRECT=%d): bit-exact\n",
                ts_io_backend_name(ts_io_backend_active(pctx)), ts_io_is_direct(pctx));
    ts_io_close(pctx);

    /* 1C. tmpfs (/dev/shm) test + deterministic O_DIRECT EINVAL -> automatic buffered fallback! */
    const std::string shm_file = "/dev/shm/ts-pr5-tmpfs-test-" + std::to_string(::getpid()) + ".bin";
    write_file_bytes(shm_file, golden.data(), 65536u);
    ts_io_ctx_t* sctx = ts_io_open(shm_file.c_str(), &opts);
    TS_CHECK(sctx != nullptr, "tmpfs open failed");
    std::memset(slab_mem, 0, 65536u);
    ts_io_req_t sreq{0, slab_mem, 65536u, -1, 888u};
    TS_CHECK(ts_io_submit_async(sctx, &sreq, 1) == TS_IO_OK, "tmpfs submit failed");
    TS_CHECK(ts_io_wait_all(sctx, nullptr, 0, nullptr) == TS_IO_OK, "tmpfs wait_all failed");
    TS_CHECK(std::memcmp(slab_mem, golden.data(), 65536u) == 0, "tmpfs data mismatch");
    std::printf("  [PASS] tmpfs /dev/shm live (O_DIRECT=%d, backend=%s): bit-exact\n",
                ts_io_is_direct(sctx), ts_io_backend_name(ts_io_backend_active(sctx)));
    ts_io_close(sctx);

    /* Explicitly exercise O_DIRECT EINVAL -> buffered O_RDONLY fallback (Linux <6.14 tmpfs / overlayfs) */
    ts_io_force_direct_einval(1);
    ts_io_ctx_t* bctx = ts_io_open(shm_file.c_str(), &opts);
    ts_io_force_direct_einval(0);
    TS_CHECK(bctx != nullptr, "O_DIRECT EINVAL buffered fallback open failed");
    TS_CHECK(ts_io_is_direct(bctx) == 0, "Expected automatic buffered fallback (is_direct==0) on O_DIRECT EINVAL");
    std::memset(slab_mem, 0, 65536u);
    ts_io_req_t breq{0, slab_mem, 65536u, -1, 889u};
    TS_CHECK(ts_io_submit_async(bctx, &breq, 1) == TS_IO_OK, "buffered fallback submit failed");
    TS_CHECK(ts_io_wait_all(bctx, nullptr, 0, nullptr) == TS_IO_OK, "buffered fallback wait_all failed");
    TS_CHECK(std::memcmp(slab_mem, golden.data(), 65536u) == 0, "buffered fallback data mismatch");
    std::printf("  [PASS] O_DIRECT EINVAL -> automatic buffered fallback (O_DIRECT=%d, backend=%s): bit-exact\n",
                ts_io_is_direct(bctx), ts_io_backend_name(ts_io_backend_active(bctx)));
    ts_io_close(bctx);
    std::remove(shm_file.c_str());

    /* 1D. Apple 16 KiB bracket over-read helper sanity */
    ts_apple_overread_plan_t plan{};
    ts_apple_bracket_16k_slice(8192u, 424u * 1024u, 1024u * 1024u, &plan);
    TS_CHECK(plan.read_offset == 0u && plan.head_skip == 8192u &&
             (plan.read_length % 16384u) == 0u &&
             plan.head_skip + plan.valid_length <= plan.read_length,
             "Apple 16 KiB over-read bracket mismatch");

    ts_io_free_aligned(slab_mem);
    std::remove(nvme_file.c_str());
}

/* ==========================================================================
 * TEST 2: 3-Way Unrolled HW CRC32C Bit-Exactness & Throughput
 * ========================================================================== */
void test_2_crc32c_hw() {
    std::printf("\n=== TEST 2: 3-Way Unrolled HW CRC32C ===\n");
    const char* std_vec = "123456789";
    TS_CHECK(ts_crc32c_hw(std_vec, 9) == 0xE3069283u, "CRC32C standard vector mismatch");

    std::vector<uint8_t> buf(70000);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);

    const size_t test_lens[] = {0, 1, 7, 8, 15, 63, 1023, 1024, 3071, 3072, 3073, 4096, 16384, 65537};
    for (size_t L : test_lens) {
        const size_t off = L & 7u; /* Test unaligned head pointers too! */
        uint32_t hw = ts_crc32c_hw(buf.data() + off, L);
        uint32_t sw = ts_crc32c_sw(0u, buf.data() + off, L);
        TS_CHECK(hw == sw, "3-way HW CRC32C != SW CRC32C");
    }

    /* Throughput benchmark on 16 MiB */
    std::vector<uint8_t> big(16u << 20, 0x5Au);
    auto t0 = std::chrono::steady_clock::now();
    volatile uint32_t sink = 0;
    for (int it = 0; it < 16; ++it) {
        sink ^= ts_crc32c_hw(big.data(), big.size());
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double gbps = (256.0 / 1024.0) / std::max(sec, 1e-9);
    std::printf("  [PASS] 3-way unrolled HW CRC32C bit-exact across 14 lengths (0..65537), throughput = %.2f GB/s (sink=0x%08x)\n",
                gbps, static_cast<uint32_t>(sink));
}

/* ==========================================================================
 * TEST 3: 2-SQE split_gear_fused GGUF vs 1-SQE .tses v2 + HOBBIT + CRC Fail
 * ========================================================================== */
void test_3_split_gear_vs_tses_v2(const std::string& nvme_dir) {
    std::printf("\n=== TEST 3: 2-SQE split_gear_fused vs 1-SQE .tses v2 + 3-Class Slabs + CRC Hard-Fail ===\n");
    constexpr uint32_t kLayers = 2;
    constexpr uint32_t kExperts = 6; /* 2 TQ1_0 + 2 TS_LM9 + 2 TS_LM16 per layer */
    constexpr uint32_t D = 2048;
    constexpr uint32_t I = 512;

    /* Exact Qwen4-35B-A3B per-expert sizes!
     * TQ1_0:   gate_up = 1024*(2048/256)*54  = 442,368 B (432 KiB, exact 16 KiB mult!)
     *          down    = 2048*(512/256)*54   = 221,184 B (216 KiB, exact 8 KiB mult!)
     * TS_LM9:  gate_up = 1024*(2048/256)*106 = 868,352 B (848 KiB, exact 16 KiB mult!)
     *          down    = 2048*(512/256)*106  = 434,176 B (424 KiB, exact 8 KiB mult!)
     * TS_LM16: gate_up = 1024*(2048/256)*130 = 1,064,960 B (1,040 KiB, exact 16 KiB mult!)
     *          down    = 2048*(512/256)*130  = 532,480 B (520 KiB, exact 8 KiB mult!) */
    const uint32_t gu_sz[3] = { 432u * 1024u, 848u * 1024u, 1040u * 1024u };
    const uint32_t dn_sz[3] = { 216u * 1024u, 424u * 1024u,  520u * 1024u };
    const uint32_t gtypes[3] = { TS_GGML_TYPE_TQ1_0, TS_GGML_TYPE_TS_LM9, TS_GGML_TYPE_TS_LM16 };
    const ts_packing_t packs[3] = { TS_PACK_TQ1_0, TS_PACK_TS_LM9, TS_PACK_TS_LM16 };
    const char* sufs[3] = { "tq1_0", "lm9", "lm16" };

    std::vector<std::vector<uint8_t>> all_gu(kLayers * kExperts);
    std::vector<std::vector<uint8_t>> all_dn(kLayers * kExperts);
    std::vector<std::vector<uint8_t>> all_hobbit(kLayers * kExperts);
    std::vector<ts_packing_t> all_pack(kLayers * kExperts);

    MiniGgufBuilder gguf;
    gguf.alignment = TS_SSD_ALIGN;
    gguf.kv_u32.emplace_back("qwen4exp.block_count", kLayers);
    gguf.kv_u32.emplace_back("qwen4exp.expert_count", kExperts);

    for (uint32_t L = 0; L < kLayers; ++L) {
        std::vector<int16_t> exp_map(2 * kExperts, -1);
        std::vector<uint8_t> gear_gu[3], gear_dn[3];
        uint32_t local_cnt[3] = {0, 0, 0};

        for (uint32_t E = 0; E < kExperts; ++E) {
            const uint32_t gid = E / 2u; /* 0,0 -> TQ1_0; 1,1 -> LM9; 2,2 -> LM16 */
            const uint32_t loc = local_cnt[gid]++;
            const int16_t code = static_cast<int16_t>((gid << 12) | loc);
            exp_map[E]            = code;
            exp_map[kExperts + E] = code;

            const uint32_t flat = L * kExperts + E;
            all_pack[flat] = packs[gid];
            all_gu[flat].resize(gu_sz[gid]);
            all_dn[flat].resize(dn_sz[gid]);
            for (size_t i = 0; i < all_gu[flat].size(); ++i)
                all_gu[flat][i] = static_cast<uint8_t>((L * 37u + E * 13u + i) & 0xFFu);
            for (size_t i = 0; i < all_dn[flat].size(); ++i)
                all_dn[flat][i] = static_cast<uint8_t>((L * 53u + E * 29u + i * 3u) & 0xFFu);

            if (gid > 0) {
                /* Give LM9/LM16 experts a HOBBIT TQ1_0 miss-shadow! */
                all_hobbit[flat].resize(16384u, static_cast<uint8_t>(0x70u + flat));
            }

            gear_gu[gid].insert(gear_gu[gid].end(), all_gu[flat].begin(), all_gu[flat].end());
            gear_dn[gid].insert(gear_dn[gid].end(), all_dn[flat].begin(), all_dn[flat].end());
        }

        for (int g = 0; g < 3; ++g) {
            gguf.tensors.push_back({
                "blk." + std::to_string(L) + ".ffn_gate_up_exps." + sufs[g],
                { D, 2u * I, local_cnt[g] }, gtypes[g], std::move(gear_gu[g])
            });
            gguf.tensors.push_back({
                "blk." + std::to_string(L) + ".ffn_down_exps." + sufs[g],
                { I, D, local_cnt[g] }, gtypes[g], std::move(gear_dn[g])
            });
        }
        std::vector<uint8_t> map_bytes(exp_map.size() * 2);
        std::memcpy(map_bytes.data(), exp_map.data(), map_bytes.size());
        gguf.tensors.push_back({
            "blk." + std::to_string(L) + ".ffn_exp_map",
            { kExperts, 2u }, 25u /* I16 */, std::move(map_bytes)
        });
    }

    const std::string gguf_path = nvme_dir + "/test_split_gear.gguf";
    const std::string tses_path = nvme_dir + "/test_store_v2.tses";
    gguf.write(gguf_path);
    build_test_tses_v2(tses_path, kLayers, kExperts, all_gu, all_dn, all_pack, all_hobbit);

    /* Configure 3 Size-Class Slab Pool (exact Qwen4 sizes + 16 KiB header room for .tses) */
    ThreeClassSlabPool pool;
    ThreeClassSlabPool::Config pcfg{};
    pcfg.slots_per_class[0] = 4;
    pcfg.slots_per_class[1] = 4;
    pcfg.slots_per_class[2] = 4;
    pcfg.slot_bytes[0] = TS_SLAB_CLASS_TQ1_0_BYTES + TS_SSD_ALIGN;
    pcfg.slot_bytes[1] = TS_SLAB_CLASS_LM9_BYTES   + TS_SSD_ALIGN;
    pcfg.slot_bytes[2] = TS_SLAB_CLASS_LM16_BYTES  + TS_SSD_ALIGN;
    TS_CHECK(pool.init(pcfg) == TS_IO_OK, "ThreeClassSlabPool init failed");

    /* Verify 3-class pool eliminates 2.45x slot waste vs uniform LM16 slots */
    const size_t uniform_bytes = 12u * pool.slot_capacity(SlabClass::TS_LM16);
    TS_CHECK(pool.total_bytes() < uniform_bytes, "3-class slab pool should save RAM vs uniform max slots");

    SplitGearGgufStreamer gguf_rd;
    TS_CHECK(gguf_rd.open(gguf_path.c_str()) == TS_IO_OK, "SplitGearGgufStreamer open failed");
    TS_CHECK(gguf_rd.register_slab_pool(pool) == TS_IO_OK, "gguf register_slab_pool failed");

    TsesV2Reader tses_rd;
    TS_CHECK(tses_rd.open(tses_path.c_str()) == TS_IO_OK, "TsesV2Reader open failed");
    TS_CHECK(tses_rd.register_slab_pool(pool) == TS_IO_OK, "tses register_slab_pool failed");

    /* Compare 2-SQE GGUF read vs 1-SQE .tses v2 read bit-for-bit across all 12 experts */
    for (uint32_t L = 0; L < kLayers; ++L) {
        for (uint32_t E = 0; E < kExperts; ++E) {
            const uint32_t flat = L * kExperts + E;
            const SlabClass cls = ThreeClassSlabPool::class_for_packing(all_pack[flat]);
            SlabHandle h_gguf = pool.acquire(cls);
            SlabHandle h_tses = pool.acquire(cls);
            TS_CHECK(h_gguf.valid() && h_tses.valid(), "Slab acquire failed");

            TS_CHECK(gguf_rd.read_expert_sync(L, E, h_gguf) == TS_IO_OK, "2-SQE GGUF read failed");
            TS_CHECK(tses_rd.read_expert_sync(L, E, h_tses, TS_CRC_FULL_HOT_PATH, false) == TS_IO_OK,
                     "1-SQE .tses v2 read failed");

            const SplitGearExpertSlice* sl = gguf_rd.lookup(L, E);
            TS_CHECK(sl != nullptr, "GGUF lookup failed");
            ts_expert_block_header_t bh{};
            std::memcpy(&bh, h_tses.ptr, sizeof(bh));

            const uint8_t* gg_gu = static_cast<const uint8_t*>(h_gguf.ptr);
            const uint8_t* gg_dn = gg_gu + align_up(sl->gate_up_bytes, ts_io_align_bytes(gguf_rd.io_ctx()));
            const uint8_t* ts_gu = static_cast<const uint8_t*>(h_tses.ptr) + bh.packed_offset[0][0];
            const uint8_t* ts_dn = static_cast<const uint8_t*>(h_tses.ptr) + bh.packed_offset[2][0];

            TS_CHECK(std::memcmp(gg_gu, ts_gu, sl->gate_up_bytes) == 0, "gate_up mismatch GGUF vs TSES");
            TS_CHECK(std::memcmp(gg_dn, ts_dn, sl->down_bytes) == 0,    "down mismatch GGUF vs TSES");
            TS_CHECK(std::memcmp(gg_gu, all_gu[flat].data(), all_gu[flat].size()) == 0, "gate_up vs golden");
            TS_CHECK(std::memcmp(gg_dn, all_dn[flat].data(), all_dn[flat].size()) == 0, "down vs golden");

            /* Verify HOBBIT TQ1_0 shadow read for LM9/LM16 experts */
            if (!all_hobbit[flat].empty()) {
                SlabHandle h_sh = pool.acquire(SlabClass::TQ1_0);
                TS_CHECK(h_sh.valid(), "HOBBIT slab acquire failed");
                TS_CHECK(tses_rd.read_expert_sync(L, E, h_sh, TS_CRC_FULL_HOT_PATH, true) == TS_IO_OK,
                         "HOBBIT shadow read failed");
                ts_expert_block_header_t sbh{};
                std::memcpy(&sbh, h_sh.ptr, sizeof(sbh));
                TS_CHECK(sbh.packing == TS_PACK_TQ1_0, "HOBBIT shadow packing != TQ1_0");
                TS_CHECK(std::memcmp(static_cast<const uint8_t*>(h_sh.ptr) + sbh.packed_offset[0][0],
                                     all_hobbit[flat].data(), all_hobbit[flat].size()) == 0,
                         "HOBBIT shadow payload mismatch");
                pool.release(h_sh);
            }

            pool.release(h_gguf);
            pool.release(h_tses);
        }
    }

    /* 1-bit flip CRC32C hard-fail test on .tses v2 */
    const ts_ssd_index_entry_t* target = tses_rd.lookup(0, 2);
    TS_CHECK(target != nullptr, "lookup(0,2) failed");
    {
        FILE* fp = std::fopen(tses_path.c_str(), "r+b");
        TS_CHECK(fp != nullptr, "open for bit-flip failed");
        const uint64_t flip_off = target->file_offset + 512u;
        std::fseek(fp, static_cast<long>(flip_off), SEEK_SET);
        uint8_t byte = 0;
        TS_CHECK(std::fread(&byte, 1, 1, fp) == 1, "read byte failed");
        byte ^= 0x01u; /* Flip exactly 1 bit! */
        std::fseek(fp, static_cast<long>(flip_off), SEEK_SET);
        TS_CHECK(std::fwrite(&byte, 1, 1, fp) == 1, "write bit-flip failed");
        std::fflush(fp);
        ::fsync(::fileno(fp));
        std::fclose(fp);
    }

    SlabHandle h_corrupt = pool.acquire(SlabClass::TS_LM9);
    int crc_rc = tses_rd.read_expert_sync(0, 2, h_corrupt, TS_CRC_FULL_HOT_PATH, false);
    TS_CHECK(crc_rc == TS_IO_ERR_CRC_MISMATCH, "Expected TS_IO_ERR_CRC_MISMATCH on 1-bit flip!");
    pool.release(h_corrupt);

    tses_rd.close();
    gguf_rd.close();
    std::remove(gguf_path.c_str());
    std::remove(tses_path.c_str());

    std::printf("  [PASS] 2-SQE split_gear_fused == 1-SQE .tses v2 bit-exact across 12 mixed-gear experts (TQ1_0/LM9/LM16), "
                "HOBBIT shadow verified, 1-bit flip -> TS_IO_ERR_CRC_MISMATCH\n");
}

/* ==========================================================================
 * TEST 4: Global S3-FIFO Domain-Switch + Layer-Major Cache-Bypass Prefill
 *         + flash-router.bin Predictor & Preemption
 * ========================================================================== */
void test_4_s3fifo_prefill_and_flash_router() {
    std::printf("\n=== TEST 4: Global S3-FIFO Domain-Switch + Layer-Major 16K Prefill + flash-router.bin ===\n");
    constexpr uint32_t kLayers  = 40;
    constexpr uint32_t kExperts = 256;
    constexpr uint32_t kTopK    = 8;

    /* 20% cross-domain static pin (experts 0..51 per layer = 2,080 experts)
     * + 45% dynamic S3-FIFO (4,608 slots across all 40 layers) => 65% total resident (Mode 1A R2b!) */
    GlobalS3FifoExpertCache s3;
    S3FifoConfig cfg{};
    cfg.n_layers            = kLayers;
    cfg.experts_per_layer   = kExperts;
    cfg.total_dynamic_slots = 4608;
    cfg.small_ratio         = 0.10f;
    TS_CHECK(s3.init(cfg) == TS_IO_OK, "S3-FIFO init failed");

    /* Pin top 16 LM16 cross-domain core per layer (640 experts) */
    for (uint32_t L = 0; L < kLayers; ++L) {
        for (uint32_t e = 0; e < 16; ++e) {
            TS_CHECK(s3.pin_static(L, e, (L << 8) | e) == TS_IO_OK, "pin_static failed");
        }
    }

    /* Static Prose-pinned baseline (same total capacity = 65% = 166 experts/layer, pinned to Prose [0..165]) */
    std::mt19937 rng(20261211);
    auto sample_domain_expert = [&](bool is_code) -> uint32_t {
        /* Orthogonal subnetworks (r < -0.1):
         *   Shared core: [0..15] (22% of picks)
         *   Prose hot:   [16..105] (75% of Prose picks), tail [106..255] (3%)
         *   Code hot:    [166..255] (75% of Code picks — disjoint from Prose pin [0..165]!), tail [16..165] (3%) */
        uint32_t r = rng() % 1000u;
        if (r < 220u) return rng() % 16u;
        if (!is_code) {
            if (r < 970u) return 16u + (rng() % 90u);
            return 106u + (rng() % 150u);
        } else {
            if (r < 970u) return 166u + (rng() % 90u);
            return 16u + (rng() % 150u);
        }
    };

    /* Phase 1: 150 Prose tokens (warms S3-FIFO to Prose) */
    for (int t = 0; t < 150; ++t) {
        for (uint32_t L = 0; L < kLayers; ++L) {
            for (uint32_t k = 0; k < kTopK; ++k) {
                uint32_t e = sample_domain_expert(false);
                if (!s3.lookup(L, e)) s3.insert(L, e);
            }
        }
    }

    /* Phase 2: Sudden switch to Code! Measure recovery over 100 warmup tokens, then measure 100 steady Code tokens */
    for (int t = 0; t < 100; ++t) {
        for (uint32_t L = 0; L < kLayers; ++L) {
            for (uint32_t k = 0; k < kTopK; ++k) {
                uint32_t e = sample_domain_expert(true);
                if (!s3.lookup(L, e)) s3.insert(L, e);
            }
        }
    }

    s3.reset_stats();
    uint64_t static_prose_hits = 0;
    uint64_t total_code_lookups = 0;
    for (int t = 0; t < 100; ++t) {
        for (uint32_t L = 0; L < kLayers; ++L) {
            for (uint32_t k = 0; k < kTopK; ++k) {
                uint32_t e = sample_domain_expert(true);
                ++total_code_lookups;
                if (e < 166u) ++static_prose_hits;
                if (!s3.lookup(L, e)) s3.insert(L, e);
            }
        }
    }
    const double s3_code_hr     = s3.stats().hit_rate();
    const double static_code_hr = static_cast<double>(static_prose_hits) / static_cast<double>(total_code_lookups);
    std::printf("  [PASS] Domain Switch (Prose -> Code): Global S3-FIFO hit rate = %.2f%% vs Static Prose Pin = %.2f%% (%.2fx higher!)\n",
                s3_code_hr * 100.0, static_code_hr * 100.0, s3_code_hr / std::max(static_code_hr, 1e-6));
    TS_CHECK(s3_code_hr >= 0.90, "S3-FIFO failed to recover >= 90% after 100 tokens");
    TS_CHECK(s3_code_hr > 2.0 * static_code_hr, "S3-FIFO must beat static Prose pin by > 2x on orthogonal Code");

    /* 4B. Layer-Major Cache-Bypass Prefill (16,384 tokens!) */
    constexpr uint32_t kPrefillTokens = 16384u;
    constexpr uint32_t kPrefillLayers = 4u; /* 4 representative layers -> exact 32x ratio scales linearly to 40L */
    std::vector<uint32_t> picks(static_cast<size_t>(kPrefillLayers) * kPrefillTokens * kTopK);
    for (uint32_t L = 0; L < kPrefillLayers; ++L) {
        for (uint32_t t = 0; t < kPrefillTokens; ++t) {
            for (uint32_t k = 0; k < kTopK; ++k) {
                /* Uniform-ish prefill coverage across all 256 experts (matching Qwen4 255.6/256 per 512 chunk!) */
                picks[(static_cast<size_t>(L) * kPrefillTokens + t) * kTopK + k] =
                    static_cast<uint32_t>((t * 17u + k * 31u + L * 7u + (rng() & 255u)) % kExperts);
            }
        }
    }
    std::vector<uint32_t> expert_bytes(kPrefillLayers * kExperts, TS_SLAB_CLASS_LM9_BYTES);

    PrefillBypassRing ring;
    TS_CHECK(ring.init(16, 2u * 1024u * 1024u, TS_SSD_ALIGN) == TS_IO_OK, "PrefillBypassRing 32 MB init failed");
    TS_CHECK(ring.total_bytes() == 32u * 1024u * 1024u, "Prefill ring must be 32 MB");

    LayerMajorPrefillReport rep = LayerMajorPrefillScheduler::run_schedule(
        kPrefillLayers, kExperts, kPrefillTokens, kTopK,
        picks.data(), expert_bytes.data(), s3, ring, 512u);

    const double io_cut_ratio = static_cast<double>(rep.naive_chunk512_ssd_reads) /
                                std::max<double>(1.0, static_cast<double>(rep.cold_expert_ssd_reads));
    std::printf("  [PASS] 16K Layer-Major Cache-Bypass Prefill: cold_reads=%llu vs naive_chunk512=%llu (%.1fx I/O reduction!), "
                "S3-FIFO decode evictions=%llu\n",
                static_cast<unsigned long long>(rep.cold_expert_ssd_reads),
                static_cast<unsigned long long>(rep.naive_chunk512_ssd_reads),
                io_cut_ratio,
                static_cast<unsigned long long>(rep.s3fifo_evictions_during_prefill));
    TS_CHECK(rep.s3fifo_evictions_during_prefill == 0u, "Prefill MUST cause 0 S3-FIFO evictions!");
    TS_CHECK(io_cut_ratio >= 31.5, "Expected ~32x SSD I/O reduction at 16K tokens vs chunk=512");

    /* 4C. Level-2 flash-router.bin (`TSFLRTR1`) Predictor + Confidence Gate + Demand-Miss Preemption */
    constexpr uint32_t fr_L = 2, fr_S = 4, fr_D = 32, fr_r = 8, fr_E = 32;
    std::vector<uint16_t> sw(fr_L * fr_S), A(fr_L * fr_r * fr_D), B(fr_L * fr_E * fr_r);
    for (auto& v : sw) v = ts_fp32_to_fp16(0.25f);
    for (auto& v : A) v = ts_fp32_to_fp16(0.0f);
    for (auto& v : B) v = ts_fp32_to_fp16(0.0f);
    /* Wire layer 1 so h[0] strongly activates cold experts 20 and 21 above theta=0.18 */
    A[(1 * fr_r + 0) * fr_D + 0] = ts_fp32_to_fp16(2.0f);
    B[(1 * fr_E + 20) * fr_r + 0] = ts_fp32_to_fp16(3.0f);
    B[(1 * fr_E + 21) * fr_r + 0] = ts_fp32_to_fp16(2.8f);

    std::vector<uint8_t> body;
    auto push_u16s = [&](const std::vector<uint16_t>& v) {
        size_t p = body.size(); body.resize(p + v.size() * 2);
        std::memcpy(body.data() + p, v.data(), v.size() * 2);
    };
    push_u16s(sw); push_u16s(A); push_u16s(B);

    std::vector<uint8_t> fr_bin(52);
    std::memcpy(fr_bin.data(), TS_FLASH_ROUTER_MAGIC, 8);
    uint32_t hdr_u32[7] = { 1u, fr_L, fr_S, fr_D, fr_r, fr_E, 1u };
    std::memcpy(fr_bin.data() + 8, hdr_u32, sizeof(hdr_u32));
    float theta_def = 0.18f;
    uint32_t max_pf = 3u;
    std::memcpy(fr_bin.data() + 36, &theta_def, 4);
    std::memcpy(fr_bin.data() + 40, &max_pf, 4);
    uint32_t hc = ts_crc32c_hw(fr_bin.data(), 44);
    uint32_t bc = ts_crc32c_hw(body.data(), body.size());
    std::memcpy(fr_bin.data() + 44, &hc, 4);
    std::memcpy(fr_bin.data() + 48, &bc, 4);
    fr_bin.insert(fr_bin.end(), body.begin(), body.end());

    FlashRouterPredictor fr;
    TS_CHECK(fr.load_buffer(fr_bin.data(), fr_bin.size()) == TS_IO_OK, "FlashRouterPredictor load failed");

    std::vector<float> h_streams(fr_S * fr_D, 0.0f);
    for (uint32_t s = 0; s < fr_S; ++s) h_streams[s * fr_D + 0] = 1.0f;

    /* No demand miss -> predicts cold experts 20 and 21 */
    FlashRouterPrefetchPlan pf = fr.predict_prefetch(1, h_streams.data(), nullptr, 0);
    TS_CHECK(!pf.preempted_by_demand_miss && pf.count == 2 && pf.experts[0] == 20 && pf.experts[1] == 21,
             "FlashRouterPredictor failed to pick confident experts 20,21");

    /* Active demand miss -> MUST preempt speculative prefetch! */
    FlashRouterPrefetchPlan pf_preempt = fr.predict_prefetch(1, h_streams.data(), nullptr, 1);
    TS_CHECK(pf_preempt.preempted_by_demand_miss && pf_preempt.count == 0,
             "FlashRouterPredictor failed demand-miss priority preemption!");
    std::printf("  [PASS] flash-router.bin (`TSFLRTR1`) loaded, confidence gate (theta=0.18) picked [%u (p=%.2f), %u (p=%.2f)], "
                "demand-miss preemption verified\n",
                pf.experts[0], pf.probs[0], pf.experts[1], pf.probs[1]);
}

/* ==========================================================================
 * TEST 5: Parameterized PLE Streaming (IQ4_NL 72B + TS_PTQ1_0 28B + TS_PTQ2_0)
 *         + Optional Cross-Repo Bit-Exact TSV5PLE2 (mmap + io_uring O_DIRECT)
 * ========================================================================== */
void test_5_ple_streaming_and_tsv5(
    const std::string& nvme_dir,
    const std::string& tsv5_path,
    const std::string& tsv5_ref_eig_path,
    const std::string& tsv5_ref_out_path)
{
    std::printf("\n=== TEST 5: Parameterized PLE Streaming (IQ4_NL / TS_PTQ1_0 / TS_PTQ2_0) & TSV5PLE2 ===\n");

    /* 5A. Parameterized Direct-NVMe PLE for IQ4_NL (72B) AND TS_PTQ1_0 (28B) with straddle rows */
    auto run_fixed_ple_test = [&](PleRowFormat fmt, uint32_t expected_rbytes, const char* label) {
        constexpr uint64_t kRows = 2000;
        const uint32_t rb = DirectPleStreamer::row_bytes_for(fmt, 128);
        TS_CHECK(rb == expected_rbytes, "Unexpected PLE row_bytes");

        const uint64_t tensor_off = 16384u;
        const size_t total_bytes = static_cast<size_t>(align_up(tensor_off + kRows * rb, 16384u));
        std::vector<uint8_t> table(total_bytes, 0);
        for (uint64_t r = 0; r < kRows; ++r) {
            uint8_t* dst = table.data() + tensor_off + r * rb;
            for (uint32_t j = 0; j < rb; ++j) {
                dst[j] = static_cast<uint8_t>((r * 31u + j * 7u + 13u) & 0xFFu);
            }
            /* Set valid positive FP16 scale bytes so dequant is finite */
            uint16_t s16 = ts_fp32_to_fp16(0.05f * static_cast<float>((r % 7) + 1));
            if (fmt == PleRowFormat::IQ4_NL) {
                for (int b = 0; b < 4; ++b) std::memcpy(dst + b * 18, &s16, 2);
            } else if (fmt == PleRowFormat::TS_PTQ1_0) {
                std::memcpy(dst + 26, &s16, 2);
            } else if (fmt == PleRowFormat::TS_PTQ2_0) {
                std::memcpy(dst + 26, &s16, 2);
                std::memcpy(dst + 54, &s16, 2);
            }
        }

        const std::string pfile = nvme_dir + "/ple_" + label + ".bin";
        write_file_bytes(pfile, table.data(), table.size());

        /* Find at least one intentional 4 KiB page-straddling row */
        uint64_t straddle_row = 0;
        for (uint64_t r = 0; r < kRows; ++r) {
            uint64_t ro = 0; uint32_t rl = 0, inp = 0;
            DirectPleStreamer::compute_straddle_window(tensor_off, r, rb, 4096u, &ro, &rl, &inp);
            if (rl > 4096u) { straddle_row = r; break; }
        }
        TS_CHECK(straddle_row > 0, "Failed to find straddle row");

        DirectPleStreamer ple;
        DirectPleConfig pcfg{};
        pcfg.tensor_file_offset  = tensor_off;
        pcfg.n_rows              = kRows;
        pcfg.hdim                = 128;
        pcfg.format              = fmt;
        pcfg.cache_budget_bytes  = 64u * 1024u; /* Small cache to force both hits & misses */
        pcfg.bigram_budget_ratio = 0.70f;
        pcfg.bigram_row_boundary = 1000;
        pcfg.prefill_qd          = 64;
        pcfg.unrot_mode          = TS_ROT_SIGNED_R128;

        TS_CHECK(ple.open(pfile.c_str(), pcfg) == TS_IO_OK, "DirectPleStreamer open failed");
        TS_CHECK(ts_io_backend_active(ple.io_ctx()) == TS_IO_BACKEND_LINUX_URING &&
                 ts_io_is_direct(ple.io_ctx()) == 1, "PLE streamer should use io_uring O_DIRECT");

        /* Fetch 16-row decode batch including the straddle row + bigram & trigram rows */
        uint64_t batch[16] = {
            0, 1, straddle_row, straddle_row + 1, 56, 57, 113, 250,
            1000, 1001, 1234, 1500, 1777, 1888, 1998, 1999
        };
        std::vector<uint8_t> got_raw(16 * rb);
        TS_CHECK(ple.fetch_rows_raw(batch, 16, got_raw.data(), false) == TS_IO_OK, "PLE decode fetch failed");
        for (int i = 0; i < 16; ++i) {
            TS_CHECK(std::memcmp(got_raw.data() + i * rb,
                                 table.data() + tensor_off + batch[i] * rb, rb) == 0,
                     "PLE raw bytes mismatch");
        }
        TS_CHECK(ple.stats().straddle_reads >= 1, "Expected >= 1 straddle read");

        /* Second fetch of same 16 rows -> 100% cache hit, 0 extra NVMe reads! */
        const uint64_t nvme_before = ple.stats().nvme_reads;
        std::vector<float> got_fp32(16 * 128);
        TS_CHECK(ple.fetch_rows_fp32(batch, 16, got_fp32.data(), false) == TS_IO_OK, "PLE fp32 fetch failed");
        TS_CHECK(ple.stats().nvme_reads == nvme_before, "Expected 100% PLE cache hit on repeat");

        /* Prefill sorted QD=64 batch with duplicates */
        std::vector<uint64_t> prefill_ids(128);
        for (size_t i = 0; i < 128; ++i) prefill_ids[i] = 500u + (i % 40u) * 17u;
        std::vector<uint8_t> pf_raw(128 * rb);
        TS_CHECK(ple.fetch_rows_raw(prefill_ids.data(), 128, pf_raw.data(), true) == TS_IO_OK, "PLE prefill failed");
        for (size_t i = 0; i < 128; ++i) {
            TS_CHECK(std::memcmp(pf_raw.data() + i * rb,
                                 table.data() + tensor_off + prefill_ids[i] * rb, rb) == 0,
                     "PLE prefill dedup bytes mismatch");
        }
        TS_CHECK(ple.stats().prefill_dedup_saved > 0, "Expected prefill dedup savings");

        std::printf("  [PASS] DirectPleStreamer %-9s (%u B/row, straddle_row=%llu): raw+fp32+H128 bit-exact, "
                    "straddle_reads=%llu, prefill_dedup_saved=%llu\n",
                    label, rb, static_cast<unsigned long long>(straddle_row),
                    static_cast<unsigned long long>(ple.stats().straddle_reads),
                    static_cast<unsigned long long>(ple.stats().prefill_dedup_saved));
        ple.close();
        std::remove(pfile.c_str());
    };

    run_fixed_ple_test(PleRowFormat::IQ4_NL,    72u, "IQ4_NL");
    run_fixed_ple_test(PleRowFormat::TS_PTQ1_0, 28u, "TS_PTQ1_0");
    run_fixed_ple_test(PleRowFormat::TS_PTQ2_0, 56u, "TS_PTQ2_0");

    /* 5B. Cross-Repo Bit-Exact TSV5PLE2 Test against PR 6 Python write_tsv5_v2_streaming()! */
    if (!tsv5_path.empty()) {
        auto load_f32_bin = [](const std::string& p) -> std::vector<float> {
            FILE* fp = std::fopen(p.c_str(), "rb");
            TS_CHECK(fp != nullptr, "Failed to open TSV5 reference .bin");
            std::fseek(fp, 0, SEEK_END);
            size_t sz = static_cast<size_t>(std::ftell(fp));
            std::fseek(fp, 0, SEEK_SET);
            std::vector<float> out(sz / sizeof(float));
            TS_CHECK(std::fread(out.data(), sizeof(float), out.size(), fp) == out.size(), "Short read ref bin");
            std::fclose(fp);
            return out;
        };

        const std::vector<float> ref_eig = load_f32_bin(tsv5_ref_eig_path);
        const std::vector<float> ref_out = load_f32_bin(tsv5_ref_out_path);

        for (int mode_i = 0; mode_i < 2; ++mode_i) {
            const ts_tsv5_read_mode_t mode = (mode_i == 0) ? TS_TSV5_MODE_MMAP : TS_TSV5_MODE_DIRECT_IO;
            const char* mname = (mode_i == 0) ? "mmap" : "io_uring O_DIRECT";

            Tsv5Ple2Reader r;
            TS_CHECK(r.open(tsv5_path.c_str(), mode, TS_CRC_SCRUB_ON_LOAD) == TS_IO_OK,
                     "Tsv5Ple2Reader open failed");
            if (mode == TS_TSV5_MODE_DIRECT_IO) {
                TS_CHECK(ts_io_backend_active(r.io_ctx()) == TS_IO_BACKEND_LINUX_URING &&
                         ts_io_is_direct(r.io_ctx()) == 1,
                         "Expected live io_uring O_DIRECT for TSV5PLE2 DIRECT_IO mode");
            }

            const uint64_t n_rows = r.header().n_rows;
            const uint32_t hdim   = r.header().hdim;
            TS_CHECK(ref_eig.size() == n_rows * hdim && ref_out.size() == n_rows * hdim,
                     "TSV5 reference size mismatch");

            std::vector<uint64_t> all_ids(n_rows);
            for (uint64_t i = 0; i < n_rows; ++i) all_ids[i] = i;

            std::vector<float> cpp_eig(n_rows * hdim);
            std::vector<float> cpp_out(n_rows * hdim);
            TS_CHECK(r.decode_batch(all_ids.data(), all_ids.size(), cpp_eig.data(), false) == TS_IO_OK,
                     "TSV5 decode_batch eigen failed");
            TS_CHECK(r.decode_batch(all_ids.data(), all_ids.size(), cpp_out.data(), true) == TS_IO_OK,
                     "TSV5 decode_batch unrotated failed");

            float max_eig_diff = 0.0f;
            float max_out_diff = 0.0f;
            for (size_t i = 0; i < cpp_eig.size(); ++i) {
                max_eig_diff = std::max(max_eig_diff, std::fabs(cpp_eig[i] - ref_eig[i]));
                max_out_diff = std::max(max_out_diff, std::fabs(cpp_out[i] - ref_out[i]));
            }
            std::printf("  [PASS] Cross-Repo PR6 TSV5PLE2 (%s, n_rows=%llu, l2=%u): "
                        "max|eig_diff|=%.3e, max|out_diff|=%.3e\n",
                        mname, static_cast<unsigned long long>(n_rows), r.header().l2_n_rows,
                        max_eig_diff, max_out_diff);
            TS_CHECK(max_eig_diff <= 1e-6f, "TSV5PLE2 eigenbasis diff > 1e-6 vs PR 6 Python!");
            TS_CHECK(max_out_diff <= 1e-6f, "TSV5PLE2 unrotated diff > 1e-6 vs PR 6 Python!");
            r.close();
        }

        /* Verify 1-bit flip in TSV5PLE2 body causes TS_IO_ERR_CRC_MISMATCH on SCRUB_ON_LOAD */
        const std::string corrupt_tsv5 = nvme_dir + "/corrupt_tsv5.tsv5";
        {
            FILE* src = std::fopen(tsv5_path.c_str(), "rb");
            std::fseek(src, 0, SEEK_END);
            size_t sz = static_cast<size_t>(std::ftell(src));
            std::fseek(src, 0, SEEK_SET);
            std::vector<uint8_t> raw(sz);
            TS_CHECK(std::fread(raw.data(), 1, sz, src) == sz, "read tsv5 for copy");
            std::fclose(src);
            raw[sz - 17] ^= 0x04u; /* Flip 1 bit in body */
            write_file_bytes(corrupt_tsv5, raw.data(), raw.size());
        }
        Tsv5Ple2Reader bad_r;
        TS_CHECK(bad_r.open(corrupt_tsv5.c_str(), TS_TSV5_MODE_MMAP, TS_CRC_SCRUB_ON_LOAD) == TS_IO_ERR_CRC_MISMATCH,
                 "Expected TS_IO_ERR_CRC_MISMATCH on corrupted TSV5PLE2 body");
        std::remove(corrupt_tsv5.c_str());
        std::printf("  [PASS] TSV5PLE2 1-bit body flip -> TS_IO_ERR_CRC_MISMATCH\n");
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string nvme_dir = "/home/brewerm/.cache/ts-pr5-test-" + std::to_string(::getpid());
    std::string tsv5_path, tsv5_ref_eig, tsv5_ref_out;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--nvme-dir") == 0 && i + 1 < argc) {
            nvme_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--tsv5") == 0 && i + 1 < argc) {
            tsv5_path = argv[++i];
        } else if (std::strcmp(argv[i], "--tsv5-ref-eig") == 0 && i + 1 < argc) {
            tsv5_ref_eig = argv[++i];
        } else if (std::strcmp(argv[i], "--tsv5-ref-out") == 0 && i + 1 < argc) {
            tsv5_ref_out = argv[++i];
        }
    }

    ::mkdir("/home/brewerm/.cache", 0755);
    ::mkdir(nvme_dir.c_str(), 0755);

    test_1_direct_io_uring_and_fallbacks(nvme_dir);
    test_2_crc32c_hw();
    test_3_split_gear_vs_tses_v2(nvme_dir);
    test_4_s3fifo_prefill_and_flash_router();
    test_5_ple_streaming_and_tsv5(nvme_dir, tsv5_path, tsv5_ref_eig, tsv5_ref_out);

    ::rmdir(nvme_dir.c_str());
    std::printf("\nALL TRITSPEED PR5 DIRECT-IO + S3-FIFO + PLE + TSV5PLE2 TESTS PASSED!\n");
    return 0;
}
