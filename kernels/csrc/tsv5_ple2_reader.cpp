#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "tritspeed_tsv5_ple2.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

constexpr uint16_t kPow3[5]       = { 1u, 3u, 9u, 27u, 81u };
constexpr uint32_t kMaxTsv5Hdim   = 1024u;
constexpr uint32_t kMaxTsv5Groups = 64u;

inline uint64_t align_up_u64(uint64_t n, uint64_t a) noexcept {
    return (n + a - 1u) & ~(a - 1u);
}

/* P0-5: 64-bit portable file seek/tell (Windows LLP64 & POSIX 64-bit safe!) */
inline int ts_fseek64(FILE* fp, int64_t offset, int whence) noexcept {
#if defined(_WIN32)
    return ::_fseeki64(fp, static_cast<__int64>(offset), whence);
#else
    return ::fseeko(fp, static_cast<off_t>(offset), whence);
#endif
}

inline int64_t ts_ftell64(FILE* fp) noexcept {
#if defined(_WIN32)
    return static_cast<int64_t>(::_ftelli64(fp));
#else
    return static_cast<int64_t>(::ftello(fp));
#endif
}

inline bool range_within_u64(uint64_t off, uint64_t len, uint64_t limit) noexcept {
    return off <= limit && len <= (limit - off);
}

/* ==========================================================================
 * Minimal Zero-Dependency JSON Parser for TSV5PLE2 Rate Plan
 * ========================================================================== */
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type{J_NULL};
    double num{0.0};
    bool bval{false};
    std::string str;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal* get(const char* key) const noexcept {
        if (type != J_OBJ) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

struct JsonParser {
    const char* s{nullptr};
    size_t pos{0};
    size_t len{0};

    void skip_ws() noexcept {
        while (pos < len && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < len) {
                char esc = s[pos++];
                switch (esc) {
                    case '"': case '\\': case '/': out.push_back(esc); break;
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case 'r': out.push_back('\r'); break;
                    default:  out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JsonVal& out, int depth = 0) {
        if (depth > 32) return false;
        skip_ws();
        if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') {
            out.type = JsonVal::J_STR;
            return parse_str(out.str);
        }
        if (c == '{') {
            out.type = JsonVal::J_OBJ;
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (pos >= len || s[pos] != ':') return false;
                ++pos;
                JsonVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.obj.emplace_back(std::move(k), std::move(v));
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonVal::J_ARR;
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JsonVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (len - pos >= 4 && std::strncmp(s + pos, "null", 4) == 0) {
            out.type = JsonVal::J_NULL;
            pos += 4;
            return true;
        }
        if (len - pos >= 4 && std::strncmp(s + pos, "true", 4) == 0) {
            out.type = JsonVal::J_BOOL;
            out.bval = true;
            pos += 4;
            return true;
        }
        if (len - pos >= 5 && std::strncmp(s + pos, "false", 5) == 0) {
            out.type = JsonVal::J_BOOL;
            out.bval = false;
            pos += 5;
            return true;
        }
        char* endp = nullptr;
        out.num = std::strtod(s + pos, &endp);
        if (endp == s + pos || !std::isfinite(out.num)) return false;
        out.type = JsonVal::J_NUM;
        pos = static_cast<size_t>(endp - s);
        return true;
    }
};

} // namespace

namespace tritspeed {

Tsv5Ple2Reader::~Tsv5Ple2Reader() {
    close();
}

uint32_t Tsv5Ple2Reader::packed_plane_bytes(uint32_t width) noexcept {
    if (width % 128u == 0u) {
        return (width / 128u) * 26u;
    }
    return (width + 4u) / 5u;
}

void Tsv5Ple2Reader::unpack_trit_plane_reciprocal(
    const uint8_t* raw,
    uint32_t width,
    int8_t* out_trits) noexcept
{
    if (width % 128u == 0u) {
        const uint32_t nb = width / 128u;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = raw + b * 26u;
            int8_t* dst = out_trits + b * 128u;
            for (int n = 0; n < 5; ++n) {
                for (int j = 0; j < 16; ++j) {
                    dst[n * 16 + j] = static_cast<int8_t>(
                        ((((static_cast<uint16_t>(blk[j]) * kPow3[n]) & 0xFFu) * 3u) >> 8) - 1);
                }
                for (int j = 0; j < 8; ++j) {
                    dst[80 + n * 8 + j] = static_cast<int8_t>(
                        ((((static_cast<uint16_t>(blk[16 + j]) * kPow3[n]) & 0xFFu) * 3u) >> 8) - 1);
                }
                if (n < 4) {
                    for (int j = 0; j < 2; ++j) {
                        dst[120 + n * 2 + j] = static_cast<int8_t>(
                            ((((static_cast<uint16_t>(blk[24 + j]) * kPow3[n]) & 0xFFu) * 3u) >> 8) - 1);
                    }
                }
            }
        }
        return;
    }

    const uint32_t n_full = width / 5u;
    const uint32_t rem    = width % 5u;
    for (uint32_t i = 0; i < n_full; ++i) {
        const uint16_t q = raw[i];
        for (int n = 0; n < 5; ++n) {
            out_trits[i * 5u + n] = static_cast<int8_t>(((((q * kPow3[n]) & 0xFFu) * 3u) >> 8) - 1);
        }
    }
    if (rem > 0u) {
        const uint16_t qr = raw[n_full];
        for (uint32_t n = 0; n < rem; ++n) {
            out_trits[n_full * 5u + n] = static_cast<int8_t>(((((qr * kPow3[n]) & 0xFFu) * 3u) >> 8) - 1);
        }
    }
}

int Tsv5Ple2Reader::parse_plan_json(const std::string& json_str) {
    JsonParser p{json_str.c_str(), 0, json_str.size()};
    JsonVal root;
    if (!p.parse_val(root) || root.type != JsonVal::J_OBJ) {
        return TS_IO_ERR_BAD_FORMAT;
    }

    if (const auto* cbo = root.get("checkpoint_base_offset")) {
        if (cbo->type != JsonVal::J_NUM || cbo->num < 0.0) return TS_IO_ERR_BAD_FORMAT;
        checkpoint_base_offset_ = static_cast<uint64_t>(cbo->num);
    } else {
        checkpoint_base_offset_ = 0;
    }

    const auto* jb = root.get("bands");
    if (!jb || jb->type != JsonVal::J_ARR || jb->arr.size() != header_.n_bands) {
        return TS_IO_ERR_BAD_FORMAT;
    }
    bands_.clear();
    bands_.reserve(jb->arr.size());
    for (const auto& b : jb->arr) {
        if (b.type != JsonVal::J_ARR || b.arr.size() != 3) return TS_IO_ERR_BAD_FORMAT;
        if (b.arr[0].num < 0.0 || b.arr[1].num < 0.0 || b.arr[2].num <= 0.0) return TS_IO_ERR_BAD_FORMAT;
        Tsv5BandDef bd{};
        bd.lo = static_cast<uint32_t>(b.arr[0].num);
        bd.hi = static_cast<uint32_t>(b.arr[1].num);
        bd.gs = static_cast<uint32_t>(b.arr[2].num);
        if (bd.hi <= bd.lo || bd.hi > header_.hdim || bd.gs == 0 ||
            ((bd.hi - bd.lo) % bd.gs) != 0 || ((bd.hi - bd.lo) / bd.gs) > kMaxTsv5Groups) {
            return TS_IO_ERR_BAD_FORMAT;
        }
        bands_.push_back(bd);
    }

    const auto* jtiers = root.get("tiers");
    if (!jtiers || jtiers->type != JsonVal::J_OBJ) return TS_IO_ERR_BAD_FORMAT;
    tiers_.clear();
    tiers_.resize(header_.n_tiers);
    tier_row_bytes_.assign(header_.n_tiers, 0u);

    for (uint32_t t = 0; t < header_.n_tiers; ++t) {
        const std::string tkey = std::to_string(t);
        const auto* jt = jtiers->get(tkey.c_str());
        if (!jt || jt->type != JsonVal::J_OBJ) return TS_IO_ERR_BAD_FORMAT;

        Tsv5TierMeta tm{};
        const auto* jrb = jt->get("row_bytes");
        const auto* jtb = jt->get("bands");
        const auto* jlu = jt->get("scale_lut");
        if (!jrb || !jtb || !jlu || jrb->num < 0.0 ||
            jtb->type != JsonVal::J_ARR || jlu->type != JsonVal::J_ARR ||
            jtb->arr.size() != header_.n_bands || jlu->arr.empty()) {
            return TS_IO_ERR_BAD_FORMAT;
        }
        tm.row_bytes = static_cast<uint32_t>(jrb->num);
        tier_row_bytes_[t] = tm.row_bytes;

        uint32_t computed_rb = 0;
        tm.bands.reserve(jtb->arr.size());
        for (size_t bi = 0; bi < jtb->arr.size(); ++bi) {
            const auto& bm = jtb->arr[bi];
            Tsv5TierBandMeta tbm{};
            const auto* jp = bm.get("planes");
            const auto* jg = bm.get("gs");
            const auto* jy = bm.get("bytes");
            if (!jp || !jg || !jy || jp->num < 0.0 || jg->num < 0.0 || jy->num < 0.0) {
                return TS_IO_ERR_BAD_FORMAT;
            }
            tbm.planes = static_cast<uint32_t>(jp->num);
            tbm.gs     = static_cast<uint32_t>(jg->num);
            tbm.bytes  = static_cast<uint32_t>(jy->num);
            if (tbm.planes > 10u) return TS_IO_ERR_BAD_FORMAT;
            if (tbm.planes > 0u) {
                const uint32_t w   = bands_[bi].width();
                const uint32_t n_g = w / bands_[bi].gs;
                const uint32_t exp_b = n_g + tbm.planes * packed_plane_bytes(w);
                if (tbm.bytes != exp_b) return TS_IO_ERR_BAD_FORMAT;
                computed_rb += exp_b;
            }
            tm.bands.push_back(tbm);
        }
        if (computed_rb != tm.row_bytes) return TS_IO_ERR_BAD_FORMAT;

        tm.scale_lut.resize(jlu->arr.size());
        for (size_t i = 0; i < jlu->arr.size(); ++i) {
            tm.scale_lut[i] = static_cast<float>(jlu->arr[i].num);
        }
        tiers_[t] = std::move(tm);
    }

    l2_row_bytes_ = 0;
    l2_bands_.clear();
    const auto* jl2 = root.get("l2");
    if (jl2 && jl2->type == JsonVal::J_OBJ) {
        const auto* jrb = jl2->get("row_bytes");
        const auto* jlb = jl2->get("bands");
        if (!jrb || !jlb || jrb->num < 0.0 || jlb->type != JsonVal::J_ARR) return TS_IO_ERR_BAD_FORMAT;
        l2_row_bytes_ = static_cast<uint32_t>(jrb->num);
        uint32_t computed_l2_rb = 0;
        for (const auto& bm : jlb->arr) {
            Tsv5L2BandMeta lb{};
            const auto* jlo = bm.get("lo");
            const auto* jhi = bm.get("hi");
            const auto* jw  = bm.get("width");
            const auto* jg  = bm.get("gs");
            const auto* jp  = bm.get("planes");
            const auto* jy  = bm.get("bytes");
            if (!jlo || !jhi || !jw || !jg || !jp || !jy ||
                jlo->num < 0.0 || jhi->num <= 0.0 || jw->num <= 0.0 ||
                jg->num <= 0.0 || jp->num < 0.0 || jy->num < 0.0) {
                return TS_IO_ERR_BAD_FORMAT;
            }
            lb.lo     = static_cast<uint32_t>(jlo->num);
            lb.hi     = static_cast<uint32_t>(jhi->num);
            lb.width  = static_cast<uint32_t>(jw->num);
            lb.gs     = static_cast<uint32_t>(jg->num);
            lb.planes = static_cast<uint32_t>(jp->num);
            lb.bytes  = static_cast<uint32_t>(jy->num);
            /* P0-6: Strict L2 band bounds validation (prevents div-by-0, stack/OOB writes!) */
            if (lb.gs == 0 || lb.width == 0 || lb.hi <= lb.lo ||
                (lb.hi - lb.lo) != lb.width || lb.lo + lb.width > header_.hdim ||
                (lb.width % lb.gs) != 0 || (lb.width / lb.gs) > kMaxTsv5Groups ||
                lb.planes > 10u) {
                return TS_IO_ERR_BAD_FORMAT;
            }
            const uint32_t n_g = lb.width / lb.gs;
            const uint32_t exp_b = 2u * n_g + lb.planes * packed_plane_bytes(lb.width);
            if (lb.bytes != exp_b) return TS_IO_ERR_BAD_FORMAT;
            computed_l2_rb += exp_b;
            l2_bands_.push_back(lb);
        }
        if (computed_l2_rb != l2_row_bytes_) return TS_IO_ERR_BAD_FORMAT;
    }
    /* P0-6: If sparse L2 rows exist, L2 metadata MUST be present and non-zero */
    if (header_.l2_n_rows > 0 && l2_row_bytes_ == 0) {
        return TS_IO_ERR_BAD_FORMAT;
    }
    return TS_IO_OK;
}

int Tsv5Ple2Reader::open(
    const char* path,
    ts_tsv5_read_mode_t mode,
    ts_crc_mode_t crc_mode,
    const ts_io_open_opts_t* io_opts)
{
    close();
    if (!path || path[0] == '\0') return TS_IO_ERR_INVALID_ARG;

    FILE* fp = std::fopen(path, "rb");
    if (!fp) return TS_IO_ERR_IO;

    /* P0-5: 64-bit file size check */
    if (ts_fseek64(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return TS_IO_ERR_IO;
    }
    const int64_t fsz = ts_ftell64(fp);
    if (fsz < static_cast<int64_t>(TSV5_HEADER_BYTES)) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }
    file_size_ = static_cast<uint64_t>(fsz);
    if (ts_fseek64(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return TS_IO_ERR_IO;
    }

    if (std::fread(&header_, 1, sizeof(header_), fp) != sizeof(header_)) {
        std::fclose(fp);
        return TS_IO_ERR_IO;
    }

    /* P0-6: Strict header dimension & count validation (hdim <= 1024, n_tiers <= 16) */
    if (std::memcmp(header_.magic, TSV5_PLE2_MAGIC, 8) != 0 ||
        header_.version != TSV5_PLE2_VERSION ||
        (header_.flags & TSV5_PLE2_FLAG_RECIPROCAL_TRITS) == 0u ||
        header_.hdim == 0 || header_.hdim > kMaxTsv5Hdim ||
        header_.n_tiers == 0 || header_.n_tiers > 16u ||
        header_.n_bands == 0 || header_.n_bands > 64u ||
        header_.checkpoint_stride == 0) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }

    /* Always verify 128-byte header CRC32C */
    const uint32_t hdr_crc = ts_crc32c_hw(&header_, offsetof(ts_tsv5_ple2_header_t, header_crc32c));
    if (hdr_crc != header_.header_crc32c) {
        std::fclose(fp);
        return TS_IO_ERR_CRC_MISMATCH;
    }

    /* Optional full-body CRC32C scrub on load */
    if (crc_mode == TS_CRC_SCRUB_ON_LOAD || crc_mode == TS_CRC_FULL_HOT_PATH) {
        std::vector<uint8_t> chunk(1u << 20);
        uint32_t bcrc = 0;
        uint64_t rem = file_size_ - TSV5_HEADER_BYTES;
        while (rem > 0) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
            if (std::fread(chunk.data(), 1, want, fp) != want) {
                std::fclose(fp);
                return TS_IO_ERR_IO;
            }
            bcrc = ts_crc32c_hw_update(bcrc, chunk.data(), want);
            rem -= want;
        }
        if (bcrc != header_.body_crc32c) {
            std::fclose(fp);
            return TS_IO_ERR_CRC_MISMATCH;
        }
    }

    auto read_section = [&](uint64_t off, void* dst, uint64_t nbytes) -> bool {
        if (!range_within_u64(off, nbytes, file_size_)) return false;
        if (nbytes == 0) return true;
        if (off > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        return ts_fseek64(fp, static_cast<int64_t>(off), SEEK_SET) == 0 &&
               std::fread(dst, 1, static_cast<size_t>(nbytes), fp) == static_cast<size_t>(nbytes);
    };

    /* 1. JSON rate plan */
    if (header_.len_plan == 0 || header_.len_plan > (16u << 20) ||
        !range_within_u64(header_.off_plan, header_.len_plan, file_size_)) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }
    std::string plan_json(header_.len_plan, '\0');
    if (!read_section(header_.off_plan, &plan_json[0], header_.len_plan)) {
        std::fclose(fp);
        return TS_IO_ERR_BAD_FORMAT;
    }
    int prc = parse_plan_json(plan_json);
    if (prc != TS_IO_OK) {
        std::fclose(fp);
        return prc;
    }

    /* 2. Optional 128x128 FP32 eigenbasis Q_ple */
    if ((header_.flags & TSV5_PLE2_FLAG_HAS_EIGEN128) != 0u && header_.off_q > 0) {
        const size_t q_elems = static_cast<size_t>(header_.hdim) * header_.hdim;
        q_ple_.resize(q_elems);
        if (!read_section(header_.off_q, q_ple_.data(), static_cast<uint64_t>(q_elems) * sizeof(float))) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
    }

    /* 3. 4-bit packed tier_map + P0-6 validate EVERY tier_of(r) < header_.n_tiers! */
    const uint64_t tm_bytes = (header_.n_rows + 1u) / 2u;
    if (!range_within_u64(header_.off_tm, tm_bytes, file_size_)) {
        std::fclose(fp);
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }
    tier_map_.resize(static_cast<size_t>(tm_bytes));
    if (!read_section(header_.off_tm, tier_map_.data(), tm_bytes)) {
        std::fclose(fp);
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }
    for (uint64_t r = 0; r < header_.n_rows; ++r) {
        if (tier_of(r) >= header_.n_tiers) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
    }

    /* 4. uint64_t 64-row checkpoint table + P0-6 validate monotonicity & bounds! */
    const uint64_t n_ckpt_blocks = (header_.n_rows + header_.checkpoint_stride - 1u) / header_.checkpoint_stride;
    const uint64_t n_ckpt = n_ckpt_blocks + 1u;
    const uint64_t ckpt_bytes = n_ckpt * sizeof(uint64_t);
    if (!range_within_u64(header_.off_ckpt, ckpt_bytes, file_size_)) {
        std::fclose(fp);
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }
    checkpoints_.resize(static_cast<size_t>(n_ckpt));
    if (!read_section(header_.off_ckpt, checkpoints_.data(), ckpt_bytes)) {
        std::fclose(fp);
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }
    for (size_t i = 0; i < checkpoints_.size(); ++i) {
        if (checkpoints_[i] < checkpoint_base_offset_ ||
            (checkpoints_[i] - checkpoint_base_offset_) > header_.len_pay) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
        if (i > 0 && checkpoints_[i] < checkpoints_[i - 1]) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
    }

    /* 5. Sorted uint32_t sparse L2 row IDs + P0-6 validate strictly sorted & < n_rows! */
    if (header_.l2_n_rows > 0) {
        const uint64_t l2_ids_bytes = static_cast<uint64_t>(header_.l2_n_rows) * sizeof(uint32_t);
        if (!range_within_u64(header_.off_l2_ids, l2_ids_bytes, file_size_)) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
        l2_row_ids_.resize(header_.l2_n_rows);
        if (!read_section(header_.off_l2_ids, l2_row_ids_.data(), l2_ids_bytes)) {
            std::fclose(fp);
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
        for (size_t i = 0; i < l2_row_ids_.size(); ++i) {
            if (static_cast<uint64_t>(l2_row_ids_[i]) >= header_.n_rows) {
                std::fclose(fp);
                close();
                return TS_IO_ERR_BAD_FORMAT;
            }
            if (i > 0 && l2_row_ids_[i] <= l2_row_ids_[i - 1]) {
                std::fclose(fp);
                close();
                return TS_IO_ERR_BAD_FORMAT;
            }
        }
    }

    std::fclose(fp);

    /* Validate Layer-1 & Layer-2 payload bounds */
    if (!range_within_u64(header_.off_pay, header_.len_pay, file_size_)) {
        close();
        return TS_IO_ERR_BAD_FORMAT;
    }
    if (header_.l2_n_rows > 0) {
        const uint64_t l2_pay_bytes = static_cast<uint64_t>(header_.l2_n_rows) * l2_row_bytes_;
        if (!range_within_u64(header_.off_l2_pay, l2_pay_bytes, file_size_)) {
            close();
            return TS_IO_ERR_BAD_FORMAT;
        }
    }

    mode_ = mode;
    if (mode_ == TS_TSV5_MODE_MMAP) {
#if !defined(_WIN32)
        mmap_fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        if (mmap_fd_ < 0) {
            close();
            return TS_IO_ERR_IO;
        }
        void* m = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, mmap_fd_, 0);
        if (m == MAP_FAILED) {
            close();
            return TS_IO_ERR_IO;
        }
        mmap_base_ = static_cast<uint8_t*>(m);
        mmap_len_  = static_cast<size_t>(file_size_);
#else
        mode_ = TS_TSV5_MODE_DIRECT_IO;
#endif
    }

    if (mode_ == TS_TSV5_MODE_DIRECT_IO) {
        io_ = ts_io_open(path, io_opts);
        if (!io_) {
            close();
            return TS_IO_ERR_IO;
        }
        io_align_ = ts_io_align_bytes(io_);
        uint32_t max_rb = l2_row_bytes_;
        for (uint32_t rb : tier_row_bytes_) {
            if (rb > max_rb) max_rb = rb;
        }
        stage_slots_ = 64u;
        stage_slot_bytes_ = static_cast<size_t>(align_up_u64(static_cast<uint64_t>(io_align_) + max_rb, io_align_));
        stage_buf_ = ts_io_alloc_aligned(stage_slots_ * stage_slot_bytes_, std::max<size_t>(io_align_, TS_SSD_ALIGN));
        if (!stage_buf_) {
            close();
            return TS_IO_ERR_OOM;
        }
        ts_io_slab_t slab{stage_buf_, stage_slots_ * stage_slot_bytes_};
        (void)ts_io_register_slabs(io_, &slab, 1);
    }

    is_open_ = true;
    return TS_IO_OK;
}

void Tsv5Ple2Reader::close() {
    if (io_) {
        ts_io_close(io_);
        io_ = nullptr;
    }
    if (stage_buf_) {
        ts_io_free_aligned(stage_buf_);
        stage_buf_ = nullptr;
    }
#if !defined(_WIN32)
    if (mmap_base_) {
        ::munmap(mmap_base_, mmap_len_);
        mmap_base_ = nullptr;
        mmap_len_  = 0;
    }
    if (mmap_fd_ >= 0) {
        ::close(mmap_fd_);
        mmap_fd_ = -1;
    }
#endif
    bands_.clear();
    tiers_.clear();
    tier_row_bytes_.clear();
    l2_bands_.clear();
    q_ple_.clear();
    tier_map_.clear();
    checkpoints_.clear();
    l2_row_ids_.clear();
    is_open_ = false;
}

void Tsv5Ple2Reader::locate_row_l1(
    uint64_t row_id,
    uint64_t* out_file_off,
    uint32_t* out_row_bytes,
    uint8_t* out_tier) const noexcept
{
    const uint64_t blk = row_id / header_.checkpoint_stride;
    const uint64_t r0  = blk * header_.checkpoint_stride;
    uint64_t rel_off   = checkpoints_[static_cast<size_t>(blk)] - checkpoint_base_offset_;
    for (uint64_t r = r0; r < row_id; ++r) {
        rel_off += tier_row_bytes_[tier_of(r)];
    }
    const uint8_t t = tier_of(row_id);
    if (out_file_off)  *out_file_off  = header_.off_pay + rel_off;
    if (out_row_bytes) *out_row_bytes = tier_row_bytes_[t];
    if (out_tier)      *out_tier      = t;
}

int64_t Tsv5Ple2Reader::find_l2_index(uint64_t row_id) const noexcept {
    if (l2_row_ids_.empty() || row_id > UINT32_MAX) return -1;
    const uint32_t key = static_cast<uint32_t>(row_id);
    auto it = std::lower_bound(l2_row_ids_.begin(), l2_row_ids_.end(), key);
    if (it != l2_row_ids_.end() && *it == key) {
        return static_cast<int64_t>(it - l2_row_ids_.begin());
    }
    return -1;
}

void Tsv5Ple2Reader::decode_l1_from_bytes(uint8_t tier, const uint8_t* row_bytes, float* out_eig) const noexcept {
    std::memset(out_eig, 0, static_cast<size_t>(header_.hdim) * sizeof(float));
    const Tsv5TierMeta& tm = tiers_[tier];
    const uint8_t* cur = row_bytes;

    int8_t  trits_buf[kMaxTsv5Hdim];
    int32_t acc_buf[kMaxTsv5Hdim];

    for (uint32_t bi = 0; bi < header_.n_bands; ++bi) {
        const Tsv5TierBandMeta& bm = tm.bands[bi];
        if (bm.planes == 0) continue;
        const Tsv5BandDef& bd = bands_[bi];
        const uint32_t w   = bd.width();
        const uint32_t n_g = w / bd.gs;
        const uint32_t pb  = packed_plane_bytes(w);

        const uint8_t* s_idx = cur;
        cur += n_g;

        std::memset(acc_buf, 0, static_cast<size_t>(w) * sizeof(int32_t));
        int32_t mul = 1;
        for (uint32_t kp = 0; kp < bm.planes; ++kp) {
            unpack_trit_plane_reciprocal(cur, w, trits_buf);
            cur += pb;
            for (uint32_t i = 0; i < w; ++i) {
                acc_buf[i] += static_cast<int32_t>(trits_buf[i]) * mul;
            }
            mul *= 3;
        }

        for (uint32_t g = 0; g < n_g; ++g) {
            /* P0-6: Bounds-checked scale_lut lookup */
            const uint8_t si = s_idx[g];
            const float sc = (si < tm.scale_lut.size()) ? tm.scale_lut[si] : 0.0f;
            const uint32_t base = g * bd.gs;
            for (uint32_t i = 0; i < bd.gs; ++i) {
                out_eig[bd.lo + base + i] = static_cast<float>(acc_buf[base + i]) * sc;
            }
        }
    }
}

void Tsv5Ple2Reader::add_l2_from_bytes(const uint8_t* l2_bytes, float* inout_eig) const noexcept {
    const uint8_t* cur = l2_bytes;
    int8_t  trits_buf[kMaxTsv5Hdim];
    int32_t acc_buf[kMaxTsv5Hdim];

    for (const auto& bm : l2_bands_) {
        const uint32_t w   = bm.width;
        const uint32_t n_g = w / bm.gs;
        const uint32_t pb  = packed_plane_bytes(w);

        float scales[kMaxTsv5Groups];
        for (uint32_t g = 0; g < n_g; ++g) {
            uint16_t h = 0;
            std::memcpy(&h, cur, 2);
            cur += 2;
            scales[g] = ts_fp16_to_fp32(h);
        }

        std::memset(acc_buf, 0, static_cast<size_t>(w) * sizeof(int32_t));
        int32_t mul = 1;
        for (uint32_t kp = 0; kp < bm.planes; ++kp) {
            unpack_trit_plane_reciprocal(cur, w, trits_buf);
            cur += pb;
            for (uint32_t i = 0; i < w; ++i) {
                acc_buf[i] += static_cast<int32_t>(trits_buf[i]) * mul;
            }
            mul *= 3;
        }

        for (uint32_t g = 0; g < n_g; ++g) {
            const float sc = scales[g];
            const uint32_t base = g * bm.gs;
            for (uint32_t i = 0; i < bm.gs; ++i) {
                inout_eig[bm.lo + base + i] += static_cast<float>(acc_buf[base + i]) * sc;
            }
        }
    }
}

int Tsv5Ple2Reader::decode_batch(const uint64_t* row_ids, size_t count, float* out_fp32, bool unrotate) {
    if (!is_open_ || (!row_ids && count > 0) || (!out_fp32 && count > 0)) {
        return TS_IO_ERR_INVALID_ARG;
    }
    if (count == 0) return TS_IO_OK;

    const bool do_unrot = unrotate && !q_ple_.empty();
    std::vector<float> eig_tmp(do_unrot ? header_.hdim : 0u);

    if (mode_ == TS_TSV5_MODE_MMAP) {
        for (size_t i = 0; i < count; ++i) {
            const uint64_t rid = row_ids[i];
            if (rid >= header_.n_rows) return TS_IO_ERR_INVALID_ARG;
            uint64_t foff = 0;
            uint32_t rbytes = 0;
            uint8_t  tier = 0;
            locate_row_l1(rid, &foff, &rbytes, &tier);
            if (!range_within_u64(foff, rbytes, header_.off_pay + header_.len_pay)) {
                return TS_IO_ERR_BAD_FORMAT;
            }

            float* eig_dst = do_unrot ? eig_tmp.data() : (out_fp32 + i * header_.hdim);
            decode_l1_from_bytes(tier, mmap_base_ + foff, eig_dst);

            const int64_t l2_idx = find_l2_index(rid);
            if (l2_idx >= 0) {
                const uint64_t l2_off = header_.off_l2_pay + static_cast<uint64_t>(l2_idx) * l2_row_bytes_;
                add_l2_from_bytes(mmap_base_ + l2_off, eig_dst);
            }
            if (do_unrot) {
                DirectPleStreamer::unrotate_eigen(eig_dst, q_ple_.data(), header_.hdim, out_fp32 + i * header_.hdim);
            }
        }
        return TS_IO_OK;
    }

    struct DirectJob {
        size_t   out_idx;
        uint8_t  tier;
        uint32_t l1_in_page;
        uint32_t l1_row_bytes;
        int64_t  l2_slot;
        uint32_t l2_in_page;
    };

    std::vector<ts_io_req_t> reqs;
    std::vector<ts_io_cqe_t> cqes(stage_slots_);
    std::vector<DirectJob> jobs;
    std::vector<uint32_t> min_bytes_req;
    reqs.reserve(stage_slots_);
    jobs.reserve(stage_slots_);
    min_bytes_req.reserve(stage_slots_);

    size_t idx = 0;
    while (idx < count) {
        reqs.clear();
        jobs.clear();
        min_bytes_req.clear();

        while (idx < count) {
            const uint64_t rid = row_ids[idx];
            if (rid >= header_.n_rows) return TS_IO_ERR_INVALID_ARG;

            const int64_t l2_pos = find_l2_index(rid);
            const size_t slots_needed = (l2_pos >= 0) ? 2u : 1u;
            if (reqs.size() + slots_needed > stage_slots_) {
                break;
            }

            uint64_t foff = 0;
            uint32_t rbytes = 0;
            uint8_t  tier = 0;
            locate_row_l1(rid, &foff, &rbytes, &tier);
            if (!range_within_u64(foff, rbytes, header_.off_pay + header_.len_pay)) {
                return TS_IO_ERR_BAD_FORMAT;
            }

            const uint64_t a = static_cast<uint64_t>(io_align_);
            const uint64_t r1_off = foff & ~(a - 1u);
            const uint32_t r1_inp = static_cast<uint32_t>(foff - r1_off);
            const uint32_t r1_len = static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(r1_inp) + rbytes, a));

            const size_t l1_slot = reqs.size();
            reqs.push_back(ts_io_req_t{
                r1_off,
                static_cast<uint8_t*>(stage_buf_) + l1_slot * stage_slot_bytes_,
                r1_len,
                0,
                static_cast<uint64_t>(l1_slot)
            });
            min_bytes_req.push_back(r1_inp + rbytes);

            DirectJob dj{};
            dj.out_idx      = idx;
            dj.tier         = tier;
            dj.l1_in_page   = r1_inp;
            dj.l1_row_bytes = rbytes;
            dj.l2_slot      = -1;
            dj.l2_in_page   = 0;

            if (l2_pos >= 0) {
                const uint64_t l2_foff = header_.off_l2_pay + static_cast<uint64_t>(l2_pos) * l2_row_bytes_;
                const uint64_t r2_off  = l2_foff & ~(a - 1u);
                const uint32_t r2_inp  = static_cast<uint32_t>(l2_foff - r2_off);
                const uint32_t r2_len  = static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(r2_inp) + l2_row_bytes_, a));
                const size_t   l2_slot = reqs.size();
                reqs.push_back(ts_io_req_t{
                    r2_off,
                    static_cast<uint8_t*>(stage_buf_) + l2_slot * stage_slot_bytes_,
                    r2_len,
                    0,
                    static_cast<uint64_t>(l2_slot)
                });
                min_bytes_req.push_back(r2_inp + l2_row_bytes_);
                dj.l2_slot    = static_cast<int64_t>(l2_slot);
                dj.l2_in_page = r2_inp;
            }

            jobs.push_back(dj);
            ++idx;
        }

        int rc = ts_io_submit_async(io_, reqs.data(), reqs.size());
        if (rc != TS_IO_OK) return rc;
        size_t got = 0;
        rc = ts_io_wait_all(io_, cqes.data(), reqs.size(), &got);
        if (rc != TS_IO_OK) return rc;
        if (got != reqs.size()) return TS_IO_ERR_IO;

        /* P0-2: Verify every CQE returned at least the required payload bytes */
        for (size_t c = 0; c < got; ++c) {
            const size_t s = static_cast<size_t>(cqes[c].user_data);
            if (s >= min_bytes_req.size() || cqes[c].bytes_read < min_bytes_req[s]) {
                return TS_IO_ERR_SHORT_READ;
            }
        }

        size_t l1_cursor = 0;
        for (const auto& dj : jobs) {
            const uint8_t* l1_ptr =
                static_cast<const uint8_t*>(stage_buf_) + l1_cursor * stage_slot_bytes_ + dj.l1_in_page;
            ++l1_cursor;

            float* eig_dst = do_unrot ? eig_tmp.data() : (out_fp32 + dj.out_idx * header_.hdim);
            decode_l1_from_bytes(dj.tier, l1_ptr, eig_dst);

            if (dj.l2_slot >= 0) {
                const uint8_t* l2_ptr =
                    static_cast<const uint8_t*>(stage_buf_) + static_cast<size_t>(dj.l2_slot) * stage_slot_bytes_ + dj.l2_in_page;
                add_l2_from_bytes(l2_ptr, eig_dst);
                ++l1_cursor;
            }
            if (do_unrot) {
                DirectPleStreamer::unrotate_eigen(
                    eig_dst, q_ple_.data(), header_.hdim, out_fp32 + dj.out_idx * header_.hdim);
            }
        }
    }
    return TS_IO_OK;
}

int Tsv5Ple2Reader::decode_row_eigen(uint64_t row_id, float* out_fp32) {
    return decode_batch(&row_id, 1, out_fp32, false);
}

int Tsv5Ple2Reader::decode_row(uint64_t row_id, float* out_fp32) {
    return decode_batch(&row_id, 1, out_fp32, true);
}

} // namespace tritspeed

/* ==========================================================================
 * C API Wrappers
 * ========================================================================== */
struct ts_tsv5_ple2_reader {
    tritspeed::Tsv5Ple2Reader impl;
};

extern "C" {

ts_tsv5_ple2_reader_t* ts_tsv5_ple2_open(
    const char*         path,
    ts_tsv5_read_mode_t mode,
    ts_crc_mode_t       crc_mode,
    const ts_io_open_opts_t* io_opts)
{
    auto* r = new (std::nothrow) ts_tsv5_ple2_reader_t();
    if (!r) return nullptr;
    if (r->impl.open(path, mode, crc_mode, io_opts) != TS_IO_OK) {
        delete r;
        return nullptr;
    }
    return r;
}

void ts_tsv5_ple2_close(ts_tsv5_ple2_reader_t* r) {
    delete r;
}

int ts_tsv5_ple2_get_header(const ts_tsv5_ple2_reader_t* r, ts_tsv5_ple2_header_t* out) {
    if (!r || !out) return TS_IO_ERR_INVALID_ARG;
    *out = r->impl.header();
    return TS_IO_OK;
}

int ts_tsv5_ple2_decode_row_eigen(ts_tsv5_ple2_reader_t* r, uint64_t row_id, float* out_fp32) {
    return r ? r->impl.decode_row_eigen(row_id, out_fp32) : TS_IO_ERR_INVALID_ARG;
}

int ts_tsv5_ple2_decode_row(ts_tsv5_ple2_reader_t* r, uint64_t row_id, float* out_fp32) {
    return r ? r->impl.decode_row(row_id, out_fp32) : TS_IO_ERR_INVALID_ARG;
}

int ts_tsv5_ple2_decode_batch(
    ts_tsv5_ple2_reader_t* r,
    const uint64_t*        row_ids,
    size_t                 count,
    float*                 out_fp32,
    int                    unrotate)
{
    return r ? r->impl.decode_batch(row_ids, count, out_fp32, unrotate != 0) : TS_IO_ERR_INVALID_ARG;
}

} // extern "C"
