// llama-ts-capture: capture per-layer MoE gate/up inputs (X bf16), top-k expert ids (I32),
// and final routing weights (F32) via llama.cpp's public cb_eval callback (spec §4.2).
// MIT, tritspeed. Modelled on llama.cpp's tools/imatrix callback; uses zero private headers.
//
// Usage:
//   llama-ts-capture -m MODEL.gguf (-f CAL.txt | --tokens-file TOKENS.i32) -o OUT_DIR
//                    [--weights-node ffn_moe_weights_norm]
//                    [--gate-tensor ffn_gate_up_exps.weight,ffn_gate_exps.weight]
//                    [--n-tokens 32768] [--seq-len 1024] [--n-batch 512]
//                    [-ngl 999] [-t 4] [--layers 0-39]

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void die(const std::string & msg) {
    std::fprintf(stderr, "llama-ts-capture: error: %s\n", msg.c_str());
    std::exit(1);
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t) ((u + rounding_bias) >> 16);
}

static std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        if (comma == std::string::npos) comma = s.size();
        std::string tok = s.substr(start, comma - start);
        if (!tok.empty()) out.push_back(tok);
        if (comma == s.size()) break;
        start = comma + 1;
    }
    return out;
}

static std::set<int> parse_layer_spec(const std::string & spec) {
    std::set<int> out;
    for (const auto & item : split_csv(spec)) {
        size_t dash = item.find('-');
        if (dash == std::string::npos) {
            out.insert(std::stoi(item));
        } else {
            int a = std::stoi(item.substr(0, dash));
            int b = std::stoi(item.substr(dash + 1));
            if (b < a) die("invalid --layers range: " + item);
            for (int i = a; i <= b; ++i) out.insert(i);
        }
    }
    return out;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    return out;
}

// Parse "<base>-<il>" (llama_context::graph_get_cb tensor naming).
static bool parse_node_name_layer(const char * name, std::string & base, int & il) {
    if (!name || !name[0]) return false;
    const char * dash = std::strrchr(name, '-');
    if (!dash || dash == name || dash[1] == '\0') return false;
    char * end = nullptr;
    long v = std::strtol(dash + 1, &end, 10);
    if (!end || *end != '\0' || v < 0 || v > 100000) return false;
    base.assign(name, (size_t) (dash - name));
    il = (int) v;
    return true;
}

// Parse "blk.<il>.<suffix>" (GGUF expert weight tensor name).
static bool parse_blk_weight(const char * name, int & il, std::string & suffix) {
    if (!name || std::strncmp(name, "blk.", 4) != 0) return false;
    const char * p = name + 4;
    const char * dot = std::strchr(p, '.');
    if (!dot || dot == p || dot[1] == '\0') return false;
    char * end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (!end || end != dot || v < 0 || v > 100000) return false;
    il = (int) v;
    suffix.assign(dot + 1);
    return true;
}

struct PendingBatch {
    bool has_x = false;
    bool has_w = false;
    int  w_prio = 1000000;
    std::string w_node_name;

    int64_t n_tok_x = 0;
    int64_t d_in = 0;
    int64_t k_ids = 0;
    std::vector<uint16_t> x_bf16;
    std::vector<int32_t>  ids;

    int64_t n_tok_w = 0;
    int64_t k_w = 0;
    std::vector<float> weights;

    void clear() {
        has_x = false;
        has_w = false;
        w_prio = 1000000;
        w_node_name.clear();
        n_tok_x = d_in = k_ids = 0;
        n_tok_w = k_w = 0;
        x_bf16.clear();
        ids.clear();
        weights.clear();
    }
};

struct LayerWriter {
    int il = -1;
    int64_t d_in = 0;
    int64_t k = 0;
    int64_t n_tokens = 0;
    std::string weights_node_used;
    fs::path x_path;
    fs::path idx_path;
    fs::path w_path;
    std::FILE * fx = nullptr;
    std::FILE * fidx = nullptr;
    std::FILE * fw = nullptr;

    void open(const fs::path & out_dir, int layer_idx, int64_t d_in_, int64_t k_) {
        il = layer_idx;
        d_in = d_in_;
        k = k_;
        char prefix[32];
        std::snprintf(prefix, sizeof(prefix), "L%02d", il);
        x_path   = out_dir / (std::string(prefix) + ".x.tmp");
        idx_path = out_dir / (std::string(prefix) + ".idx.tmp");
        w_path   = out_dir / (std::string(prefix) + ".w.tmp");
        fx   = std::fopen(x_path.string().c_str(), "wb");
        fidx = std::fopen(idx_path.string().c_str(), "wb");
        fw   = std::fopen(w_path.string().c_str(), "wb");
        if (!fx || !fidx || !fw) {
            die("failed to open temp capture files for layer " + std::to_string(il));
        }
    }

    void append(const PendingBatch & p) {
        if (p.n_tok_x != p.n_tok_w) {
            die("layer " + std::to_string(il) + " token count mismatch: X/ids=" +
                std::to_string(p.n_tok_x) + " weights=" + std::to_string(p.n_tok_w));
        }
        if (p.k_ids != p.k_w) {
            die("layer " + std::to_string(il) + " top-k mismatch: ids=" +
                std::to_string(p.k_ids) + " weights=" + std::to_string(p.k_w));
        }
        if (p.d_in != d_in || p.k_ids != k) {
            die("layer " + std::to_string(il) + " shape changed across batches");
        }
        if (weights_node_used.empty()) {
            weights_node_used = p.w_node_name;
        }
        if (std::fwrite(p.x_bf16.data(), sizeof(uint16_t), p.x_bf16.size(), fx) != p.x_bf16.size() ||
            std::fwrite(p.ids.data(), sizeof(int32_t), p.ids.size(), fidx) != p.ids.size() ||
            std::fwrite(p.weights.data(), sizeof(float), p.weights.size(), fw) != p.weights.size()) {
            die("failed writing temp capture data for layer " + std::to_string(il));
        }
        n_tokens += p.n_tok_x;
    }

    void close_tmp() {
        if (fx)   { std::fclose(fx);   fx   = nullptr; }
        if (fidx) { std::fclose(fidx); fidx = nullptr; }
        if (fw)   { std::fclose(fw);   fw   = nullptr; }
    }
};

struct CaptureState {
    fs::path out_dir;
    std::vector<std::string> weights_nodes;
    std::vector<std::string> gate_suffixes;
    std::set<int> layer_filter;
    std::map<int, PendingBatch> pending;
    std::map<int, LayerWriter> writers;
    std::string error_msg;

    bool layer_wanted(int il) const {
        return layer_filter.empty() || layer_filter.count(il) > 0;
    }

    int weights_node_priority(const std::string & base) const {
        for (size_t i = 0; i < weights_nodes.size(); ++i) {
            if (weights_nodes[i] == base) return (int) i;
        }
        return -1;
    }

    bool matches_gate_suffix(const std::string & suffix) const {
        for (const auto & s : gate_suffixes) {
            if (s == suffix) return true;
        }
        return false;
    }

    void flush_layer(int il) {
        auto it = pending.find(il);
        if (it == pending.end()) return;
        PendingBatch & p = it->second;
        if (!p.has_x && !p.has_w) return;
        if (!p.has_x || !p.has_w) {
            error_msg = "layer " + std::to_string(il) + " incomplete ubatch capture (has_x=" +
                        std::to_string((int) p.has_x) + ", has_w=" + std::to_string((int) p.has_w) +
                        "). Check --weights-node and --gate-tensor for this architecture.";
            return;
        }
        auto & w = writers[il];
        if (w.il < 0) {
            w.open(out_dir, il, p.d_in, p.k_ids);
        }
        w.append(p);
        p.clear();
    }

    void flush_all() {
        for (auto & kv : pending) {
            if (!error_msg.empty()) return;
            flush_layer(kv.first);
        }
    }
};

static bool read_weights_f32(const ggml_tensor * t, std::vector<float> & out, int64_t & k_out, int64_t & n_tok_out) {
    if (t->type != GGML_TYPE_F32) return false;
    int64_t k = 0;
    int64_t n_tok = 0;
    bool is_3d = false;
    if (t->ne[0] == 1 && (t->ne[2] > 1 || t->ne[1] > 1)) {
        // [1, K, n_tokens] (ffn_moe_weights, ffn_moe_weights_softmax, ffn_moe_weights_scaled)
        k = t->ne[1];
        n_tok = t->ne[2];
        is_3d = true;
    } else if (t->ne[2] == 1) {
        // [K, n_tokens] (ffn_moe_weights_norm)
        k = t->ne[0];
        n_tok = t->ne[1];
        is_3d = false;
    } else {
        return false;
    }

    k_out = k;
    n_tok_out = n_tok;
    out.resize((size_t) (n_tok * k));
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
        return true;
    }
    if (!is_3d) {
        const size_t row_bytes = (size_t) k * sizeof(float);
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            ggml_backend_tensor_get(t, out.data() + (size_t) (tok * k), (size_t) tok * t->nb[1], row_bytes);
        }
    } else {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            for (int64_t j = 0; j < k; ++j) {
                const size_t off = (size_t) tok * t->nb[2] + (size_t) j * t->nb[1];
                ggml_backend_tensor_get(t, out.data() + (size_t) (tok * k + j), off, sizeof(float));
            }
        }
    }
    return true;
}

static bool read_ids_i32(const ggml_tensor * ids, std::vector<int32_t> & out, int64_t & k_out, int64_t & n_tok_out) {
    if (ids->type != GGML_TYPE_I32) return false;
    const int64_t k = ids->ne[0];
    const int64_t n_tok = ids->ne[1];
    k_out = k;
    n_tok_out = n_tok;
    out.resize((size_t) (n_tok * k));
    if (ggml_is_contiguous(ids)) {
        ggml_backend_tensor_get(ids, out.data(), 0, out.size() * sizeof(int32_t));
        return true;
    }
    if (ids->nb[0] == sizeof(int32_t)) {
        const size_t row_bytes = (size_t) k * sizeof(int32_t);
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            ggml_backend_tensor_get(ids, out.data() + (size_t) (tok * k), (size_t) tok * ids->nb[1], row_bytes);
        }
        return true;
    }
    for (int64_t tok = 0; tok < n_tok; ++tok) {
        for (int64_t j = 0; j < k; ++j) {
            const size_t off = (size_t) tok * ids->nb[1] + (size_t) j * ids->nb[0];
            ggml_backend_tensor_get(ids, out.data() + (size_t) (tok * k + j), off, sizeof(int32_t));
        }
    }
    return true;
}

static bool read_x_to_bf16(const ggml_tensor * src1, std::vector<uint16_t> & out, int64_t & d_in_out, int64_t & n_tok_out) {
    // MUL_MAT_ID src1 is [d_in, 1, n_tokens] (or [d_in, n_tokens] in 2D)
    const int64_t d_in = src1->ne[0];
    int64_t n_tok = 0;
    size_t tok_stride = 0;
    if (src1->ne[1] == 1 && src1->ne[2] >= 1) {
        n_tok = src1->ne[2];
        tok_stride = src1->nb[2];
    } else if (src1->ne[2] == 1 && src1->ne[1] >= 1) {
        n_tok = src1->ne[1];
        tok_stride = src1->nb[1];
    } else {
        return false;
    }
    d_in_out = d_in;
    n_tok_out = n_tok;
    const size_t total = (size_t) (n_tok * d_in);
    out.resize(total);

    if (src1->type == GGML_TYPE_F32) {
        std::vector<float> tmp(total);
        if (ggml_is_contiguous(src1)) {
            ggml_backend_tensor_get(src1, tmp.data(), 0, total * sizeof(float));
        } else {
            const size_t row_bytes = (size_t) d_in * sizeof(float);
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                ggml_backend_tensor_get(src1, tmp.data() + (size_t) (tok * d_in), (size_t) tok * tok_stride, row_bytes);
            }
        }
        for (size_t i = 0; i < total; ++i) {
            out[i] = f32_to_bf16_rne(tmp[i]);
        }
        return true;
    }
    if (src1->type == GGML_TYPE_BF16) {
        if (ggml_is_contiguous(src1)) {
            ggml_backend_tensor_get(src1, out.data(), 0, total * sizeof(uint16_t));
        } else {
            const size_t row_bytes = (size_t) d_in * sizeof(uint16_t);
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                ggml_backend_tensor_get(src1, out.data() + (size_t) (tok * d_in), (size_t) tok * tok_stride, row_bytes);
            }
        }
        return true;
    }
    if (src1->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(total);
        if (ggml_is_contiguous(src1)) {
            ggml_backend_tensor_get(src1, tmp.data(), 0, total * sizeof(ggml_fp16_t));
        } else {
            const size_t row_bytes = (size_t) d_in * sizeof(ggml_fp16_t);
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                ggml_backend_tensor_get(src1, tmp.data() + (size_t) (tok * d_in), (size_t) tok * tok_stride, row_bytes);
            }
        }
        for (size_t i = 0; i < total; ++i) {
            out[i] = f32_to_bf16_rne(ggml_fp16_to_fp32(tmp[i]));
        }
        return true;
    }
    return false;
}

static bool capture_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<CaptureState *>(user_data);
    if (!st || !st->error_msg.empty()) {
        return false;
    }

    // 1. Check routing weights node: "<base>-<il>"
    std::string base;
    int il = -1;
    if (parse_node_name_layer(t->name, base, il) && st->layer_wanted(il)) {
        int prio = st->weights_node_priority(base);
        if (prio >= 0) {
            if (ask) return true;
            auto & p = st->pending[il];
            // If previous ubatch already completed both X and W on this layer, flush before starting new ubatch.
            if (p.has_x && p.has_w) {
                st->flush_layer(il);
                if (!st->error_msg.empty()) return false;
            }
            if (!p.has_w || prio <= p.w_prio) {
                if (!read_weights_f32(t, p.weights, p.k_w, p.n_tok_w)) {
                    st->error_msg = std::string("failed reading weights tensor ") + t->name;
                    return false;
                }
                p.has_w = true;
                p.w_prio = prio;
                p.w_node_name = base;
            }
            return true;
        }
    }

    // 2. Check routed-expert MUL_MAT_ID node (gate_up or gate projection)
    if (t->op == GGML_OP_MUL_MAT_ID && t->src[0] && t->src[1] && t->src[2]) {
        std::string suffix;
        int blk_il = -1;
        if (parse_blk_weight(t->src[0]->name, blk_il, suffix) &&
            st->layer_wanted(blk_il) &&
            st->matches_gate_suffix(suffix)) {
            if (ask) return true;
            auto & p = st->pending[blk_il];
            if (p.has_x && p.has_w) {
                st->flush_layer(blk_il);
                if (!st->error_msg.empty()) return false;
            }
            if (!p.has_x) {
                if (!read_x_to_bf16(t->src[1], p.x_bf16, p.d_in, p.n_tok_x)) {
                    st->error_msg = std::string("failed reading MUL_MAT_ID src1 for ") + t->src[0]->name;
                    return false;
                }
                int64_t n_tok_ids = 0;
                if (!read_ids_i32(t->src[2], p.ids, p.k_ids, n_tok_ids)) {
                    st->error_msg = std::string("failed reading MUL_MAT_ID src2 (ids) for ") + t->src[0]->name;
                    return false;
                }
                if (n_tok_ids != p.n_tok_x) {
                    st->error_msg = "MUL_MAT_ID token count mismatch between src1 and src2 at layer " +
                                    std::to_string(blk_il);
                    return false;
                }
                p.has_x = true;
            }
            return true;
        }
    }

    return false;
}

static void copy_file_to(std::FILE * dst, const fs::path & src_path, uint64_t expected_bytes) {
    std::FILE * src = std::fopen(src_path.string().c_str(), "rb");
    if (!src) die("failed to reopen temp file: " + src_path.string());
    std::vector<char> buf(1 << 22);
    uint64_t copied = 0;
    while (true) {
        size_t n = std::fread(buf.data(), 1, buf.size(), src);
        if (n > 0) {
            if (std::fwrite(buf.data(), 1, n, dst) != n) {
                std::fclose(src);
                die("failed writing safetensors payload");
            }
            copied += n;
        }
        if (n < buf.size()) {
            if (std::ferror(src)) {
                std::fclose(src);
                die("read error on temp file: " + src_path.string());
            }
            break;
        }
    }
    std::fclose(src);
    if (copied != expected_bytes) {
        die("size mismatch finalizing " + src_path.string() + ": got " +
            std::to_string(copied) + ", expected " + std::to_string(expected_bytes));
    }
}

static void finalize_layer_safetensors(const fs::path & out_dir, LayerWriter & lw, const std::string & arch) {
    lw.close_tmp();
    const uint64_t x_bytes   = (uint64_t) lw.n_tokens * (uint64_t) lw.d_in * sizeof(uint16_t);
    const uint64_t idx_bytes = (uint64_t) lw.n_tokens * (uint64_t) lw.k * sizeof(int32_t);
    const uint64_t w_bytes   = (uint64_t) lw.n_tokens * (uint64_t) lw.k * sizeof(float);

    const uint64_t off_x0   = 0;
    const uint64_t off_x1   = off_x0 + x_bytes;
    const uint64_t off_idx0 = off_x1;
    const uint64_t off_idx1 = off_idx0 + idx_bytes;
    const uint64_t off_w0   = off_idx1;
    const uint64_t off_w1   = off_w0 + w_bytes;

    std::ostringstream hdr;
    hdr << "{"
        << "\"__metadata__\":{"
        << "\"format\":\"tritspeed-capture-v1\","
        << "\"arch\":\"" << json_escape(arch) << "\","
        << "\"layer\":\"" << lw.il << "\","
        << "\"n_tokens\":\"" << lw.n_tokens << "\","
        << "\"d_in\":\"" << lw.d_in << "\","
        << "\"k\":\"" << lw.k << "\","
        << "\"weights_node\":\"" << json_escape(lw.weights_node_used) << "\""
        << "},"
        << "\"X\":{\"dtype\":\"BF16\",\"shape\":[" << lw.n_tokens << "," << lw.d_in
        << "],\"data_offsets\":[" << off_x0 << "," << off_x1 << "]},"
        << "\"topk_idx\":{\"dtype\":\"I32\",\"shape\":[" << lw.n_tokens << "," << lw.k
        << "],\"data_offsets\":[" << off_idx0 << "," << off_idx1 << "]},"
        << "\"topk_weights\":{\"dtype\":\"F32\",\"shape\":[" << lw.n_tokens << "," << lw.k
        << "],\"data_offsets\":[" << off_w0 << "," << off_w1 << "]}"
        << "}";
    std::string hdr_str = hdr.str();
    while (hdr_str.size() % 8 != 0) hdr_str.push_back(' ');

    char fname[64];
    std::snprintf(fname, sizeof(fname), "L%02d.safetensors", lw.il);
    fs::path final_path = out_dir / fname;
    fs::path tmp_path   = out_dir / (std::string(fname) + ".tmp");

    std::FILE * out = std::fopen(tmp_path.string().c_str(), "wb");
    if (!out) die("failed creating " + tmp_path.string());
    const uint64_t hdr_len = (uint64_t) hdr_str.size();
    if (std::fwrite(&hdr_len, sizeof(hdr_len), 1, out) != 1 ||
        std::fwrite(hdr_str.data(), 1, hdr_str.size(), out) != hdr_str.size()) {
        std::fclose(out);
        die("failed writing safetensors header for " + final_path.string());
    }
    copy_file_to(out, lw.x_path, x_bytes);
    copy_file_to(out, lw.idx_path, idx_bytes);
    copy_file_to(out, lw.w_path, w_bytes);
    if (std::fflush(out) != 0) {
        std::fclose(out);
        die("failed flushing " + tmp_path.string());
    }
    std::fclose(out);

    std::error_code ec;
    fs::rename(tmp_path, final_path, ec);
    if (ec) die("failed renaming " + tmp_path.string() + " -> " + final_path.string() + ": " + ec.message());
    fs::remove(lw.x_path, ec);
    fs::remove(lw.idx_path, ec);
    fs::remove(lw.w_path, ec);
}

static std::vector<llama_token> tokenize_corpus(const llama_vocab * vocab, const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) die("cannot open calibration text file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    if (text.empty()) die("calibration text file is empty: " + path);

    const bool add_bos = llama_vocab_get_add_bos(vocab);
    int32_t n = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, add_bos, true);
    if (n <= 0) die("tokenization failed (returned " + std::to_string(n) + ")");
    std::vector<llama_token> toks((size_t) n);
    int32_t got = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n, add_bos, true);
    if (got != n) die("tokenization count mismatch");
    return toks;
}

static std::vector<llama_token> read_tokens_i32(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) die("cannot open tokens file: " + path);
    std::streamsize sz = in.tellg();
    if (sz <= 0 || (sz % (std::streamsize) sizeof(int32_t)) != 0) {
        die("invalid int32 tokens file size: " + path);
    }
    in.seekg(0, std::ios::beg);
    std::vector<int32_t> raw((size_t) (sz / (std::streamsize) sizeof(int32_t)));
    if (!in.read(reinterpret_cast<char *>(raw.data()), sz)) {
        die("failed reading tokens file: " + path);
    }
    std::vector<llama_token> toks(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) toks[i] = (llama_token) raw[i];
    return toks;
}

static void print_usage() {
    std::fprintf(stderr,
        "Usage: llama-ts-capture -m MODEL.gguf (-f CAL.txt | --tokens-file TOK.i32) -o OUT_DIR [options]\n"
        "Options:\n"
        "  --weights-node LIST   Comma-separated priority list of routing weights graph node names\n"
        "                        (default: ffn_moe_weights_scaled,ffn_moe_weights_norm,ffn_moe_weights_softmax,ffn_moe_weights)\n"
        "  --gate-tensor LIST    Comma-separated list of expert gate/gate_up weight suffixes\n"
        "                        (default: ffn_gate_up_exps.weight,ffn_gate_exps.weight)\n"
        "  --n-tokens N          Total tokens to capture (default: 32768)\n"
        "  --seq-len N           Sequence length per independent chunk (default: 1024)\n"
        "  --n-batch N           Batch/ubatch size per llama_decode call (default: 512)\n"
        "  -ngl N                GPU layers to offload (default: 999)\n"
        "  -t N                  CPU threads (default: 4)\n"
        "  --layers SPEC         Optional layer filter, e.g. 0-3,5 (default: all MoE layers)\n"
    );
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string text_path;
    std::string tokens_path;
    std::string out_dir_str;
    std::string weights_node_arg = "ffn_moe_weights_scaled,ffn_moe_weights_norm,ffn_moe_weights_softmax,ffn_moe_weights";
    std::string gate_tensor_arg  = "ffn_gate_up_exps.weight,ffn_gate_exps.weight";
    std::string layers_arg;
    int64_t n_tokens_target = 32768;
    int32_t seq_len = 1024;
    int32_t n_batch = 512;
    int32_t ngl = 999;
    int32_t n_threads = 4;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const std::string & flag) -> std::string {
            if (i + 1 >= argc) die("missing value for " + flag);
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else if (a == "-m" || a == "--model") {
            model_path = need_val(a);
        } else if (a == "-f" || a == "--file") {
            text_path = need_val(a);
        } else if (a == "--tokens-file") {
            tokens_path = need_val(a);
        } else if (a == "-o" || a == "--out-dir") {
            out_dir_str = need_val(a);
        } else if (a == "--weights-node") {
            weights_node_arg = need_val(a);
        } else if (a == "--gate-tensor") {
            gate_tensor_arg = need_val(a);
        } else if (a == "--n-tokens") {
            n_tokens_target = std::stoll(need_val(a));
        } else if (a == "--seq-len") {
            seq_len = std::stoi(need_val(a));
        } else if (a == "--n-batch") {
            n_batch = std::stoi(need_val(a));
        } else if (a == "-ngl" || a == "--n-gpu-layers") {
            ngl = std::stoi(need_val(a));
        } else if (a == "-t" || a == "--threads") {
            n_threads = std::stoi(need_val(a));
        } else if (a == "--layers") {
            layers_arg = need_val(a);
        } else {
            die("unknown option: " + a);
        }
    }

    if (model_path.empty() || out_dir_str.empty()) {
        print_usage();
        die("-m MODEL and -o OUT_DIR are required");
    }
    if (text_path.empty() == tokens_path.empty()) {
        die("specify exactly one of -f CAL.txt or --tokens-file TOK.i32");
    }
    if (n_tokens_target <= 0 || seq_len <= 0 || n_batch <= 0) {
        die("--n-tokens, --seq-len, and --n-batch must be positive");
    }
    if (n_batch > seq_len) n_batch = seq_len;

    fs::path out_dir(out_dir_str);
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    if (ec) die("failed creating output dir " + out_dir_str + ": " + ec.message());

    CaptureState state;
    state.out_dir = out_dir;
    state.weights_nodes = split_csv(weights_node_arg);
    state.gate_suffixes = split_csv(gate_tensor_arg);
    if (state.weights_nodes.empty() || state.gate_suffixes.empty()) {
        die("--weights-node and --gate-tensor must be non-empty");
    }
    if (!layers_arg.empty()) {
        state.layer_filter = parse_layer_spec(layers_arg);
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("failed to load model: " + model_path);

    char arch_buf[128] = {0};
    if (llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf)) < 0) {
        std::snprintf(arch_buf, sizeof(arch_buf), "unknown");
    }
    const std::string arch(arch_buf);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = !tokens_path.empty()
        ? read_tokens_i32(tokens_path)
        : tokenize_corpus(vocab, text_path);

    if ((int64_t) tokens.size() > n_tokens_target) {
        tokens.resize((size_t) n_tokens_target);
    } else if ((int64_t) tokens.size() < n_tokens_target) {
        std::fprintf(stderr, "llama-ts-capture: note: input has %zu tokens (< requested %" PRId64 "); capturing all %zu\n",
                     tokens.size(), n_tokens_target, tokens.size());
    }
    if (tokens.empty()) die("zero tokens available to capture");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::max<int32_t>(seq_len, 64);
    cp.n_batch = (uint32_t) n_batch;
    cp.n_ubatch = (uint32_t) n_batch;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.cb_eval = capture_eval_cb;
    cp.cb_eval_user_data = &state;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("failed to create llama context");

    const int64_t n_total = (int64_t) tokens.size();
    const int64_t n_chunks = (n_total + seq_len - 1) / seq_len;
    std::fprintf(stderr, "llama-ts-capture: arch=%s tokens=%" PRId64 " chunks=%" PRId64 " seq_len=%d n_batch=%d\n",
                 arch.c_str(), n_total, n_chunks, seq_len, n_batch);

    for (int64_t c = 0; c < n_chunks; ++c) {
        const int64_t c0 = c * seq_len;
        const int64_t c1 = std::min<int64_t>(n_total, c0 + seq_len);
        const int32_t clen = (int32_t) (c1 - c0);

        llama_memory_clear(llama_get_memory(ctx), true);

        for (int32_t off = 0; off < clen; off += n_batch) {
            const int32_t nb = std::min<int32_t>(n_batch, clen - off);
            llama_batch b = llama_batch_init(nb, 0, 1);
            for (int32_t i = 0; i < nb; ++i) {
                b.token[i] = tokens[(size_t) (c0 + off + i)];
                b.pos[i] = off + i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = 1; // keep all tokens through the final layer (avoid out_ids pruning)
            }
            b.n_tokens = nb;
            if (llama_decode(ctx, b) != 0) {
                llama_batch_free(b);
                die("llama_decode failed at chunk " + std::to_string(c) + " offset " + std::to_string(off));
            }
            llama_batch_free(b);
            state.flush_all();
            if (!state.error_msg.empty()) die(state.error_msg);
        }

        if ((c + 1) % 4 == 0 || c + 1 == n_chunks) {
            std::fprintf(stderr, "llama-ts-capture: chunk %" PRId64 "/%" PRId64 " (%" PRId64 "/%" PRId64 " tokens, %zu layers)\n",
                         c + 1, n_chunks, c1, n_total, state.writers.size());
        }
    }

    if (state.writers.empty()) {
        die("no MoE layers were captured! Check --gate-tensor and --weights-node for arch=" + arch);
    }

    std::vector<int> captured_layers;
    for (auto & kv : state.writers) {
        if (kv.second.n_tokens != n_total) {
            die("layer " + std::to_string(kv.first) + " captured " + std::to_string(kv.second.n_tokens) +
                " tokens, expected " + std::to_string(n_total));
        }
        finalize_layer_safetensors(out_dir, kv.second, arch);
        captured_layers.push_back(kv.first);
    }

    // Write capture_meta.json
    const auto & first_lw = state.writers.begin()->second;
    std::ostringstream meta;
    meta << "{\n"
         << "  \"format\": \"tritspeed-capture-v1\",\n"
         << "  \"arch\": \"" << json_escape(arch) << "\",\n"
         << "  \"model\": \"" << json_escape(model_path) << "\",\n"
         << "  \"n_tokens\": " << n_total << ",\n"
         << "  \"seq_len\": " << seq_len << ",\n"
         << "  \"n_chunks\": " << n_chunks << ",\n"
         << "  \"d_in\": " << first_lw.d_in << ",\n"
         << "  \"k\": " << first_lw.k << ",\n"
         << "  \"weights_node\": \"" << json_escape(first_lw.weights_node_used) << "\",\n"
         << "  \"layers\": [";
    for (size_t i = 0; i < captured_layers.size(); ++i) {
        if (i) meta << ", ";
        meta << captured_layers[i];
    }
    meta << "]\n}\n";

    std::ofstream mf((out_dir / "capture_meta.json").string());
    if (!mf) die("failed writing capture_meta.json");
    mf << meta.str();
    mf.close();

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    std::printf("{\"arch\":\"%s\",\"n_tokens\":%" PRId64 ",\"n_layers\":%zu,\"d_in\":%" PRId64 ",\"k\":%" PRId64 ",\"weights_node\":\"%s\"}\n",
                json_escape(arch).c_str(), n_total, captured_layers.size(),
                first_lw.d_in, first_lw.k, json_escape(first_lw.weights_node_used).c_str());
    return 0;
}
