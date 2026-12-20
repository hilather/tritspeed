#include "tritspeed_direct_io.h"
#include "tritspeed_usage_profile.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#define TS_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

std::string bytes_to_hex(const uint8_t* p, size_t n) {
    static const char* kHex = "0123456789abcdef";
    std::string out(n * 2u, '0');
    for (size_t i = 0; i < n; ++i) {
        out[i * 2u + 0u] = kHex[(p[i] >> 4) & 0xFu];
        out[i * 2u + 1u] = kHex[p[i] & 0xFu];
    }
    return out;
}

void test_crc32c_parity() {
    const char* vec = "123456789";
    const uint32_t crc_hw = ts_crc32c_bytes(vec, 9);
    const uint32_t crc_sw = ts_crc32c_sw(0u, vec, 9);
    TS_CHECK(crc_hw == 0xE3069283u);
    TS_CHECK(crc_sw == 0xE3069283u);
    TS_CHECK(ts_crc32c_bytes("", 0) == 0u);

    std::vector<uint8_t> buf(131072 + 16);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < buf.size(); ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        buf[i] = static_cast<uint8_t>(rng >> 56);
    }

    const size_t lens[] = {
        0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 64, 511, 1023, 1024, 1025,
        3071, 3072, 3073, 6144, 6145, 16384, 65537, 131072
    };
    const size_t offsets[] = { 0, 1, 2, 3, 5, 7 };
    for (size_t off : offsets) {
        for (size_t len : lens) {
            const uint32_t h = ts_crc32c_bytes(buf.data() + off, len);
            const uint32_t s = ts_crc32c_sw(0u, buf.data() + off, len);
            TS_CHECK(h == s);
        }
    }

    /* Streaming update parity */
    uint32_t stream_crc = 0u;
    size_t pos = 0;
    const size_t steps[] = { 1, 7, 1024, 3072, 5000, 10000 };
    for (size_t st : steps) {
        stream_crc = ts_crc32c_hw_update(stream_crc, buf.data() + pos, st);
        pos += st;
    }
    TS_CHECK(stream_crc == ts_crc32c_sw(0u, buf.data(), pos));
    std::printf("[PASS] test_crc32c_parity (HW == SW across all lengths & alignments)\n");
}

void test_sha256_vectors() {
    uint8_t d[32]{};

    ts_sha256_bytes("", 0, d);
    TS_CHECK(bytes_to_hex(d, 32) ==
             "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    ts_sha256_bytes("abc", 3, d);
    TS_CHECK(bytes_to_hex(d, 32) ==
             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const char* v2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    ts_sha256_bytes(v2, std::strlen(v2), d);
    TS_CHECK(bytes_to_hex(d, 32) ==
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    /* Streaming update matches single-shot across block boundaries */
    std::vector<uint8_t> big(4099);
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    uint8_t d_single[32]{};
    ts_sha256_bytes(big.data(), big.size(), d_single);

    ts_sha256_ctx_t ctx{};
    ts_sha256_init(&ctx);
    size_t p = 0;
    size_t chunk = 1;
    while (p < big.size()) {
        size_t take = std::min(chunk, big.size() - p);
        ts_sha256_update(&ctx, big.data() + p, take);
        p += take;
        chunk = (chunk * 7u) % 131u + 1u;
    }
    uint8_t d_stream[32]{};
    ts_sha256_final(&ctx, d_stream);
    TS_CHECK(std::memcmp(d_single, d_stream, 32) == 0);
    std::printf("[PASS] test_sha256_vectors (FIPS 180-4 empty, abc, 448-bit, streaming)\n");
}

void test_usage_profile_roundtrip_and_corruption() {
    static_assert(sizeof(ts_usage_header_t) == 64, "header must be 64 B");

    const std::string path = "tmp_test_usage_profile.tsu";
    std::remove(path.c_str());

    ts_usage_profile prof{};
    prof.n_layers  = 4;
    prof.n_experts = 16;
    prof.n_tokens  = 123456ULL;
    ts_sha256_bytes("router-weights-v1", 17, prof.model_digest);
    prof.block_indices = { 3u, 4u, 5u, 45u };
    const size_t total = static_cast<size_t>(prof.n_layers) * prof.n_experts;
    prof.counts_gen.resize(total);
    prof.counts_prompt.resize(total);
    prof.crc_gu.resize(total);
    prof.crc_dn.resize(total);
    prof.has_prompt_counts = true;
    prof.has_expert_crc    = true;
    for (size_t i = 0; i < total; ++i) {
        prof.counts_gen[i]    = 1000ULL + i * 17ULL;
        prof.counts_prompt[i] = 5000ULL + i * 3ULL;
        prof.crc_gu[i]        = 0xA0000000u + static_cast<uint32_t>(i);
        prof.crc_dn[i]        = 0xB0000000u + static_cast<uint32_t>(i * 13u);
    }

    std::string err;
    TS_CHECK(ts_usage_profile_save(path.c_str(), prof, &err));

    /* Verify exact on-disk size: 64 + 4*4 + 64*8 + 64*8 + 64*8 + 4 = 1620 B */
    {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        TS_CHECK(ifs.good());
        const size_t expected_sz = 64u + 4u * 4u + total * 8u + total * 8u + total * 8u + 4u;
        TS_CHECK(static_cast<size_t>(ifs.tellg()) == expected_sz);
    }

    ts_usage_profile loaded{};
    TS_CHECK(ts_usage_profile_load(path.c_str(), loaded, &err));
    TS_CHECK(loaded.n_layers == prof.n_layers);
    TS_CHECK(loaded.n_experts == prof.n_experts);
    TS_CHECK(loaded.n_tokens == prof.n_tokens);
    TS_CHECK(loaded.has_prompt_counts == true);
    TS_CHECK(loaded.has_expert_crc == true);
    TS_CHECK(std::memcmp(loaded.model_digest, prof.model_digest, 32) == 0);
    TS_CHECK(loaded.block_indices == prof.block_indices);
    TS_CHECK(loaded.counts_gen == prof.counts_gen);
    TS_CHECK(loaded.counts_prompt == prof.counts_prompt);
    TS_CHECK(loaded.crc_gu == prof.crc_gu);
    TS_CHECK(loaded.crc_dn == prof.crc_dn);

    /* Corrupt 1 bit in body and verify footer CRC32C rejection */
    {
        std::fstream fs(path, std::ios::binary | std::ios::in | std::ios::out);
        TS_CHECK(fs.good());
        fs.seekg(100);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x01;
        fs.seekp(100);
        fs.write(&c, 1);
        fs.close();

        ts_usage_profile bad{};
        err.clear();
        TS_CHECK(!ts_usage_profile_load(path.c_str(), bad, &err));
        TS_CHECK(!err.empty());
    }

    /* Atomic overwrite with minimal profile (no prompt counts, no crc) */
    prof.has_prompt_counts = false;
    prof.has_expert_crc    = false;
    prof.counts_prompt.clear();
    prof.crc_gu.clear();
    prof.crc_dn.clear();
    TS_CHECK(ts_usage_profile_save(path.c_str(), prof, &err));

    ts_usage_profile loaded_min{};
    TS_CHECK(ts_usage_profile_load(path.c_str(), loaded_min, &err));
    TS_CHECK(!loaded_min.has_prompt_counts);
    TS_CHECK(!loaded_min.has_expert_crc);
    TS_CHECK(loaded_min.counts_gen == prof.counts_gen);

    /* Corrupt footer CRC directly -> must reject */
    {
        std::fstream fs(path, std::ios::binary | std::ios::in | std::ios::out | std::ios::ate);
        const std::streamoff sz = fs.tellg();
        fs.seekg(sz - 1);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x80;
        fs.seekp(sz - 1);
        fs.write(&c, 1);
        fs.close();

        ts_usage_profile bad{};
        TS_CHECK(!ts_usage_profile_load(path.c_str(), bad, &err));
    }

    std::remove(path.c_str());
    std::printf("[PASS] test_usage_profile_roundtrip_and_corruption (TSUSAGE1)\n");
}

void test_hits_per_byte_selector() {
    /* 1. Equal picks: smaller gear (5 MB) strictly beats larger gear (12 MB) */
    std::vector<ts_expert_candidate> cands = {
        /* idx 0 */ { 0, 0, 1000, 12000000, 2, 2 }, /* LM16: 1000 / 12M */
        /* idx 1 */ { 0, 1, 1000,  5000000, 0, 0 }, /* TQ1_0: 1000 / 5M -> highest */
        /* idx 2 */ { 0, 2, 1000, 10000000, 1, 1 }, /* LM9: 1000 / 10M */
        /* idx 3 */ { 1, 0, 2000, 10000000, 1, 1 }, /* LM9: 2000 / 10M -> tied with idx 1 (2e-4) */
        /* idx 4 */ { 0, 3,  100,  5000000, 0, 0 }, /* cold */
    };

    std::vector<uint8_t> tiers;
    /* pin budget = 15 MB: should pick idx 1 (0,1, 5M, score 2e-4) first by tie-break (0,1) < (1,0),
     * then idx 3 (1,0, 10M, score 2e-4) -> total 15M exact!
     * warm budget = 10 MB: should pick idx 2 (0,2, 10M, score 1e-4)!
     * rest (idx 0, idx 4) -> tier 0 (cold). */
    ts_select_experts_by_hits_per_byte(cands, 15000000ULL, 10000000ULL, tiers);
    TS_CHECK(tiers.size() == cands.size());
    TS_CHECK(tiers[1] == 2u);
    TS_CHECK(tiers[3] == 2u);
    TS_CHECK(tiers[2] == 1u);
    TS_CHECK(tiers[0] == 0u);
    TS_CHECK(tiers[4] == 0u);

    /* 2. Order invariance: reversed input yields exact same (layer, expert) -> tier mapping */
    std::vector<ts_expert_candidate> rev(cands.rbegin(), cands.rend());
    std::vector<uint8_t> tiers_rev;
    ts_select_experts_by_hits_per_byte(rev, 15000000ULL, 10000000ULL, tiers_rev);
    for (size_t i = 0; i < cands.size(); ++i) {
        TS_CHECK(tiers[i] == tiers_rev[cands.size() - 1u - i]);
    }

    /* 3. Tight budget where only smaller gear fits */
    ts_select_experts_by_hits_per_byte(cands, 6000000ULL, 0ULL, tiers);
    TS_CHECK(tiers[1] == 2u); /* 5M fits */
    TS_CHECK(tiers[3] == 0u); /* 10M does not fit */
    TS_CHECK(tiers[0] == 0u);
    std::printf("[PASS] test_hits_per_byte_selector (deterministic & smaller-gear preference)\n");
}

void test_s3fifo_hardening_and_external_slab() {
    using namespace tritspeed;

    S3FifoConfig cfg{};
    cfg.n_layers            = 4;
    cfg.experts_per_layer   = 64;
    cfg.total_dynamic_slots = 10; /* small_cap = 1, main_cap = 9 */
    cfg.small_ratio         = 0.10f;
    cfg.max_freq            = 3;

    GlobalS3FifoExpertCache cache;
    TS_CHECK(cache.init(cfg) == TS_IO_OK);

    /* Warm insert 6 entries directly into Main queue M with init_freq = 3 */
    for (uint32_t e = 0; e < 6; ++e) {
        TS_CHECK(cache.warm_insert_main(0, e, /*gear=*/1, /*slot_id=*/100u + e, /*init_freq=*/3));
    }
    TS_CHECK(cache.main_count() == 6);
    TS_CHECK(cache.small_count() == 0);
    uint64_t tag = 0;
    TS_CHECK(cache.lookup(0, 2, &tag));
    TS_CHECK(((tag >> 32) & 0xFFu) == 1u);
    TS_CHECK((tag & 0xFFFFFFFFULL) == 102u);

    /* Insert 4 more entries into Small queue to fill all 10 dynamic slots */
    for (uint32_t e = 6; e < 10; ++e) {
        auto res = cache.insert(0, e, 200u + e);
        TS_CHECK(res.inserted && !res.evicted);
    }
    TS_CHECK(cache.dynamic_resident_count() == 10);

    /* Lock slots (0,0), (0,1) in M and (0,6) in S; mark (0,2) and (0,7) as io_inflight */
    TS_CHECK(cache.lock_slot(0, 0));
    TS_CHECK(cache.lock_slot(0, 0)); /* nested lock refcount = 2 */
    TS_CHECK(cache.lock_slot(0, 1));
    TS_CHECK(cache.lock_slot(0, 6));
    TS_CHECK(cache.locked_count() == 3);
    TS_CHECK(cache.unlock_slot(0, 0)); /* refcount 2 -> 1, still locked */
    TS_CHECK(cache.locked_count() == 3);

    TS_CHECK(cache.set_inflight(0, 2, true));
    TS_CHECK(cache.set_inflight(0, 7, true));
    TS_CHECK(cache.is_inflight(0, 2));
    TS_CHECK(cache.is_inflight(0, 7));
    TS_CHECK(!cache.is_inflight(0, 3));

    /* Heavy churn: insert 100 new experts across layers 1..3 */
    for (uint32_t l = 1; l < 4; ++l) {
        for (uint32_t e = 0; e < 32; ++e) {
            auto res = cache.insert(l, e, 1000u + l * 64u + e);
            TS_CHECK(res.inserted);
            TS_CHECK(res.evicted);
            /* NONE of the locked or io_inflight slots may EVER be evicted! */
            TS_CHECK(!(res.evicted_layer == 0 && (res.evicted_expert == 0 ||
                                                  res.evicted_expert == 1 ||
                                                  res.evicted_expert == 2 ||
                                                  res.evicted_expert == 6 ||
                                                  res.evicted_expert == 7)));
        }
    }
    TS_CHECK(cache.contains(0, 0));
    TS_CHECK(cache.contains(0, 1));
    TS_CHECK(cache.contains(0, 2));
    TS_CHECK(cache.contains(0, 6));
    TS_CHECK(cache.contains(0, 7));

    /* Test all-locked / all-inflight saturation: lock EVERY resident dynamic slot */
    std::vector<std::pair<uint32_t, uint32_t>> extra_locked;
    for (uint32_t l = 0; l < 4; ++l) {
        for (uint32_t e = 0; e < 64; ++e) {
            if (cache.contains(l, e) && !cache.is_inflight(l, e)) {
                if (!(l == 0 && (e == 0 || e == 1 || e == 6))) {
                    TS_CHECK(cache.lock_slot(l, e));
                    extra_locked.push_back({l, e});
                }
            }
        }
    }
    /* Now ALL 10 slots are either locked or io_inflight -> insert MUST return false without hanging! */
    auto blocked = cache.insert(0, 63, 9999u);
    TS_CHECK(!blocked.evicted);
    TS_CHECK(!blocked.inserted);
    TS_CHECK(!cache.contains(0, 63));

    /* Release inflight on (0, 7): now exactly 1 slot is evictable -> insert MUST evict (0, 7)! */
    TS_CHECK(cache.set_inflight(0, 7, false));
    TS_CHECK(!cache.is_inflight(0, 7));
    auto unblocked = cache.insert(0, 63, 9999u);
    TS_CHECK(unblocked.inserted);
    TS_CHECK(unblocked.evicted);
    TS_CHECK(unblocked.evicted_layer == 0 && unblocked.evicted_expert == 7);
    TS_CHECK(cache.contains(0, 63));

    /* Clean up locks & test decay_frequencies() */
    TS_CHECK(cache.unlock_slot(0, 0));
    TS_CHECK(!cache.unlock_slot(0, 0)); /* already unlocked -> returns false without underflow */
    TS_CHECK(cache.unlock_slot(0, 1));
    TS_CHECK(cache.unlock_slot(0, 6));
    TS_CHECK(cache.set_inflight(0, 2, false));
    for (const auto& kv : extra_locked) {
        TS_CHECK(cache.unlock_slot(kv.first, kv.second));
    }
    TS_CHECK(cache.locked_count() == 0);

    /* Decay frequencies twice (3 -> 1 -> 0) and confirm entries remain valid & evictable */
    cache.decay_frequencies();
    cache.decay_frequencies();
    auto after_decay = cache.insert(0, 62, 8888u);
    TS_CHECK(after_decay.inserted && after_decay.evicted);

    /* Test ThreeClassSlabPool::init_external (non-owning external slabs) */
    void* ext0 = ts_io_alloc_aligned(64 * 1024, 16384);
    void* ext1 = ts_io_alloc_aligned(128 * 1024, 16384);
    TS_CHECK(ext0 != nullptr && ext1 != nullptr);
    {
        ThreeClassSlabPool pool;
        ThreeClassSlabPool::Config pcfg{};
        pcfg.slots_per_class[0] = 2;
        pcfg.slots_per_class[1] = 2;
        pcfg.slots_per_class[2] = 0;
        pcfg.slot_bytes[0]      = 32 * 1024;
        pcfg.slot_bytes[1]      = 64 * 1024;
        pcfg.align_bytes        = 16384;
        void* bases[3] = { ext0, ext1, nullptr };
        TS_CHECK(pool.init_external(bases, pcfg) == TS_IO_OK);
        SlabHandle h0 = pool.acquire(SlabClass::TQ1_0);
        SlabHandle h1 = pool.acquire(SlabClass::TS_LM9);
        TS_CHECK(h0.valid() && h1.valid());
        TS_CHECK(h0.ptr == ext0 || h0.ptr == static_cast<uint8_t*>(ext0) + 32 * 1024);
        pool.release(h0);
        pool.release(h1);
        /* pool destructor must NOT free ext0/ext1 */
    }
    /* Touching ext0/ext1 after pool destruction must still be completely valid */
    std::memset(ext0, 0x5A, 64 * 1024);
    std::memset(ext1, 0xA5, 128 * 1024);
    ts_io_free_aligned(ext0);
    ts_io_free_aligned(ext1);

    std::printf("[PASS] test_s3fifo_hardening_and_external_slab (lock/inflight/all-locked/warm/decay)\n");
}

void run_live_io_checks(const char* path, const std::vector<uint8_t>& ref_data, bool force_preadv2) {
    ts_io_open_opts_t opts{};
    opts.flags       = TS_IO_OPEN_DIRECT | (force_preadv2 ? TS_IO_OPEN_FORCE_PREADV2 : 0u);
    opts.queue_depth = 16; /* Intentionally small QD to stress sliding window! */
    opts.num_threads = 4;
    opts.align_bytes = 4096;

    ts_io_ctx_t* ctx = ts_io_open(path, &opts);
    TS_CHECK(ctx != nullptr);
    TS_CHECK(ts_io_file_size(ctx) == ref_data.size());
    TS_CHECK(ts_io_queue_depth(ctx) == 16u);
    if (!force_preadv2) {
        std::printf("  [INFO] Linux active backend=%s, is_direct=%d, qd=%u\n",
                    ts_io_backend_name(ts_io_backend_active(ctx)),
                    ts_io_is_direct(ctx),
                    ts_io_queue_depth(ctx));
    }

    /* Register an 8 MiB aligned slab */
    const size_t slab_bytes = 8u * 1024u * 1024u;
    void* slab = ts_io_alloc_aligned(slab_bytes, 16384);
    TS_CHECK(slab != nullptr);
    ts_io_slab_t sdesc{ slab, slab_bytes };
    TS_CHECK(ts_io_register_slabs(ctx, &sdesc, 1) == TS_IO_OK);

    /* 1. ts_io_submit_chunked_async: 4 MiB split into 1 MiB chunks = 4 SQEs (auto READ_FIXED!) */
    std::memset(slab, 0, slab_bytes);
    size_t submitted = 0;
    TS_CHECK(ts_io_submit_chunked_async(ctx, 0, slab, 4u * 1024u * 1024u, 1u * 1024u * 1024u, 1000u, &submitted) == TS_IO_OK);
    TS_CHECK(submitted == 4u);
    ts_io_cqe_t cqes[8]{};
    size_t got = 0;
    TS_CHECK(ts_io_wait_all(ctx, cqes, 8, &got) == TS_IO_OK);
    TS_CHECK(got == 4u);
    TS_CHECK(ts_io_inflight_count(ctx) == 0u);
    TS_CHECK(std::memcmp(slab, ref_data.data(), 4u * 1024u * 1024u) == 0);

    /* 2. ts_io_read_batch_blocking: 64 requests × 128 KiB split into 64 KiB chunks = 128 SQEs
     *    across a QD=16 ring (8x ring depth!), ZERO TS_IO_ERR_QUEUE_FULL! */
    std::memset(slab, 0, slab_bytes);
    std::vector<ts_io_req_t> batch(64);
    for (size_t i = 0; i < batch.size(); ++i) {
        const size_t off = i * (128u * 1024u);
        batch[i].file_offset = off;
        batch[i].dst         = static_cast<uint8_t*>(slab) + off;
        batch[i].length      = 128u * 1024u;
        batch[i].slab_index  = 0;
        batch[i].user_data   = 5000u + i;
    }
    ts_io_cqe_t err_cqe{};
    TS_CHECK(ts_io_read_batch_blocking(ctx, batch.data(), batch.size(), 64u * 1024u, &err_cqe) == TS_IO_OK);
    TS_CHECK(ts_io_inflight_count(ctx) == 0u);
    TS_CHECK(std::memcmp(slab, ref_data.data(), slab_bytes) == 0);

    /* 3. Unregistered buffer fallback (IORING_OP_READ) */
    void* unreg = ts_io_alloc_aligned(256u * 1024u, 16384);
    TS_CHECK(unreg != nullptr);
    ts_io_req_t ureq{ 1024u * 1024u, unreg, 256u * 1024u, -1, 777u };
    TS_CHECK(ts_io_read_batch_blocking(ctx, &ureq, 1, 64u * 1024u, &err_cqe) == TS_IO_OK);
    TS_CHECK(std::memcmp(unreg, ref_data.data() + 1024u * 1024u, 256u * 1024u) == 0);
    ts_io_free_aligned(unreg);

    /* 4. Deterministic jitter hook timing check (§9 Test 3) */
    ts_io_set_jitter_ms(5, 8, 0xCAFEBABEULL);
    auto t0 = std::chrono::steady_clock::now();
    TS_CHECK(ts_io_read_batch_blocking(ctx, batch.data(), 4, 64u * 1024u, &err_cqe) == TS_IO_OK); /* 8 chunks >= 40 ms */
    auto t1 = std::chrono::steady_clock::now();
    ts_io_set_jitter_ms(0, 0, 0);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    TS_CHECK(elapsed_ms >= 35); /* 8 * 5ms = 40ms nominal, allow tiny timer slack */

    /* 5. Fault-injection hook check (§9 Test 6 loud-abort trigger) */
    ts_io_set_fault_inject(3, TS_IO_ERR_IO);
    err_cqe = {};
    int frc = ts_io_read_batch_blocking(ctx, batch.data(), 10, 128u * 1024u, &err_cqe);
    TS_CHECK(frc == TS_IO_ERR_IO);
    TS_CHECK(err_cqe.status == TS_IO_ERR_IO);
    TS_CHECK(ts_io_inflight_count(ctx) == 0u);
    /* Disable fault injection -> subsequent read succeeds cleanly */
    ts_io_set_fault_inject(-1, 0);
    TS_CHECK(ts_io_read_batch_blocking(ctx, batch.data(), 4, 128u * 1024u, &err_cqe) == TS_IO_OK);

    /* 6. Cross-thread submit safety (open on main thread with SINGLE_ISSUER|DEFER_TASKRUN, submit on worker thread) */
    if (!force_preadv2) {
        int thread_rc = TS_IO_ERR_IO;
        std::memset(slab, 0, 256u * 1024u);
        std::thread worker([&]() {
            ts_io_req_t treq{ 0, slab, 256u * 1024u, 0, 9001u };
            thread_rc = ts_io_read_batch_blocking(ctx, &treq, 1, 128u * 1024u, nullptr);
        });
        worker.join();
        TS_CHECK(thread_rc == TS_IO_OK);
        TS_CHECK(std::memcmp(slab, ref_data.data(), 256u * 1024u) == 0);
    }

    ts_io_close(ctx);
    ts_io_free_aligned(slab);
    std::printf("[PASS] run_live_io_checks (force_preadv2=%d, jitter=%lld ms)\n",
                force_preadv2 ? 1 : 0, static_cast<long long>(elapsed_ms));
}

void test_live_direct_io() {
    const std::string path = "tmp_test_direct_io_8m.bin";
    const size_t fsize = 8u * 1024u * 1024u;
    std::vector<uint8_t> ref(fsize);
    uint64_t s = 0xDEADBEEFCAFE1234ULL;
    for (size_t i = 0; i < fsize; i += 8) {
        s = s * 6364136223846793005ULL + 1ULL;
        std::memcpy(ref.data() + i, &s, 8);
    }

    {
        FILE* fp = std::fopen(path.c_str(), "wb");
        TS_CHECK(fp != nullptr);
        TS_CHECK(std::fwrite(ref.data(), 1, ref.size(), fp) == ref.size());
        TS_CHECK(std::fflush(fp) == 0);
#if !defined(_WIN32)
        (void)::fsync(::fileno(fp));
#endif
        std::fclose(fp);
    }

    run_live_io_checks(path.c_str(), ref, /*force_preadv2=*/false);
    run_live_io_checks(path.c_str(), ref, /*force_preadv2=*/true);

    std::remove(path.c_str());
}

} // namespace

int main() {
    test_crc32c_parity();
    test_sha256_vectors();
    test_usage_profile_roundtrip_and_corruption();
    test_hits_per_byte_selector();
    test_s3fifo_hardening_and_external_slab();
    test_live_direct_io();
    std::printf("\nALL PR-A TESTS PASSED!\n");
    return 0;
}
