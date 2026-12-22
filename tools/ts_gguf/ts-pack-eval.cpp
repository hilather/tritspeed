// ts-pack-eval: Check 3 load-and-run verifier for tritspeed-pack (spec §3.5). MIT, tritspeed.
//
// Usage:
//   ts-pack-eval backends
//       Lists available backend names (always "CPU", plus "CUDA"/"Metal"/"Vulkan" if compiled & present).
//   ts-pack-eval run -m MODEL -f PROMPTS.nul -n 32 [-ngl 0] [-t 4] [-o LOGITS.bin]
//       Loads MODEL, greedy-decodes N tokens on each NUL-separated prompt, writes step-0..N-1 float32
//       logits to LOGITS.bin (if -o is set), verifies zero NaNs/Infs, and prints a JSON summary on stdout.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static void die(const char * msg) {
    fprintf(stderr, "ts-pack-eval: %s\n", msg);
    exit(1);
}

static std::vector<llama_token> tokenize_prompt(const llama_vocab * v, const std::string & s) {
    int n = -llama_tokenize(v, s.c_str(), (int) s.size(), nullptr, 0, true, false);
    if (n <= 0) {
        // Minimal synthetic vocab fallback: BOS or token 1
        llama_token bos = llama_vocab_bos(v);
        return { bos >= 0 ? bos : 1 };
    }
    std::vector<llama_token> t((size_t) n);
    if (llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), n, true, false) != n) {
        die("tokenize failed");
    }
    return t;
}

static void decode_tokens(llama_context * ctx, const std::vector<llama_token> & toks, int p0) {
    const int nb = (int) llama_n_batch(ctx);
    for (int s = 0; s < (int) toks.size(); s += nb) {
        int n = std::min(nb, (int) toks.size() - s);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = toks[s + i];
            b.pos[i] = p0 + s + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (s + i == (int) toks.size() - 1);
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) {
            llama_batch_free(b);
            die("llama_decode failed");
        }
        llama_batch_free(b);
    }
}

static int cmd_backends() {
    ggml_backend_load_all();
    printf("CPU\n");
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        enum ggml_backend_dev_type dt = ggml_backend_dev_type(dev);
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            const char * name = ggml_backend_dev_name(dev);
            if (name && name[0]) printf("%s\n", name);
        }
    }
    return 0;
}

struct moe_probe_layer {
    int d_in = 0;
    int n_exp = 0;
    int k_used = 0;
    int n_tok = 0;
    std::vector<float>   cur;
    std::vector<float>   logits;
    std::vector<int32_t> topk;
    std::vector<float>   weights;
    std::vector<float>   moe_out;
    int w_prio = 0; // 1=weights, 2=weights_norm, 3=weights_scaled
};

struct moe_probe_state {
    std::map<int, moe_probe_layer> layers;
};

static bool parse_node_layer(const char * name, const char * prefix, int & out_il) {
    const size_t plen = strlen(prefix);
    if (strncmp(name, prefix, plen) != 0 || name[plen] != '-') return false;
    const char * p = name + plen + 1;
    if (*p < '0' || *p > '9') return false;
    int v = 0;
    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
    if (*p != '\0') return false;
    out_il = v;
    return true;
}

static bool moe_probe_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!t || !t->name[0]) return false;
    auto * st = static_cast<moe_probe_state *>(user_data);
    int il = -1;
    enum { KIND_NONE, KIND_LOGITS, KIND_TOPK, KIND_W, KIND_OUT } kind = KIND_NONE;
    int w_prio = 0;
    if (parse_node_layer(t->name, "ffn_moe_logits", il)) {
        kind = KIND_LOGITS;
    } else if (parse_node_layer(t->name, "ffn_moe_topk", il)) {
        kind = KIND_TOPK;
    } else if (parse_node_layer(t->name, "ffn_moe_weights_scaled", il)) {
        kind = KIND_W; w_prio = 3;
    } else if (parse_node_layer(t->name, "ffn_moe_weights_norm", il)) {
        kind = KIND_W; w_prio = 2;
    } else if (parse_node_layer(t->name, "ffn_moe_weights", il)) {
        kind = KIND_W; w_prio = 1;
    } else if (parse_node_layer(t->name, "ffn_moe_out", il)) {
        kind = KIND_OUT;
    }
    if (kind == KIND_NONE) return false;
    if (ask) return true;

    auto & L = st->layers[il];
    auto read_2d_f32 = [](ggml_tensor * src, std::vector<float> & dst) {
        const int64_t ne0 = src->ne[0];
        const int64_t ne1 = src->ne[1];
        const int64_t ne2 = src->ne[2];
        dst.resize((size_t)(ne0 * ne1 * ne2));
        if (ggml_is_contiguous(src)) {
            ggml_backend_tensor_get(src, dst.data(), 0, dst.size() * sizeof(float));
            return;
        }
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const size_t off = (size_t) i2 * src->nb[2] + (size_t) i1 * src->nb[1];
                ggml_backend_tensor_get(src, dst.data() + ((i2 * ne1 + i1) * ne0), off, (size_t) ne0 * sizeof(float));
            }
        }
    };
    if (kind == KIND_LOGITS) {
        if (t->type == GGML_TYPE_F32) {
            L.n_exp = (int) t->ne[0];
            read_2d_f32(t, L.logits);
        }
        if (t->src[1] != nullptr && t->src[1]->type == GGML_TYPE_F32) {
            ggml_tensor * x = t->src[1];
            L.d_in  = (int) x->ne[0];
            L.n_tok = (int) x->ne[1];
            read_2d_f32(x, L.cur);
        }
    } else if (kind == KIND_TOPK && t->type == GGML_TYPE_I32) {
        const int64_t ne0 = t->ne[0];
        const int64_t ne1 = t->ne[1];
        L.k_used = (int) ne0;
        L.topk.resize((size_t)(ne0 * ne1));
        if (ggml_is_contiguous(t)) {
            ggml_backend_tensor_get(t, L.topk.data(), 0, L.topk.size() * sizeof(int32_t));
        } else {
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const size_t off = (size_t) i1 * t->nb[1];
                ggml_backend_tensor_get(t, L.topk.data() + i1 * ne0, off, (size_t) ne0 * sizeof(int32_t));
            }
        }
    } else if (kind == KIND_W && t->type == GGML_TYPE_F32 && w_prio >= L.w_prio) {
        L.w_prio = w_prio;
        read_2d_f32(t, L.weights);
    } else if (kind == KIND_OUT && t->type == GGML_TYPE_F32) {
        read_2d_f32(t, L.moe_out);
    }
    return true;
}

static int cmd_probe_moe(int argc, char ** argv) {
    std::string model_path, out_dir, tokens_csv;
    int ngl = 0, n_threads = 4;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "-m") model_path = argv[i + 1];
        else if (k == "-o") out_dir = argv[i + 1];
        else if (k == "--tokens") tokens_csv = argv[i + 1];
        else if (k == "-ngl") ngl = atoi(argv[i + 1]);
        else if (k == "-t") n_threads = atoi(argv[i + 1]);
        else die("unknown probe-moe option");
    }
    if (model_path.empty() || out_dir.empty() || tokens_csv.empty()) {
        die("probe-moe requires -m MODEL -o OUT_DIR --tokens t0,t1,...");
    }
    std::vector<llama_token> toks;
    {
        std::stringstream ss(tokens_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) toks.push_back((llama_token) atoi(item.c_str()));
        }
    }
    if (toks.empty()) die("probe-moe: empty token list");

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("probe-moe: failed to load model");

    moe_probe_state st;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = std::max<uint32_t>(512, (uint32_t) toks.size() + 16);
    cp.n_batch = (uint32_t) toks.size();
    cp.n_ubatch = (uint32_t) toks.size();
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.no_perf = true;
    cp.cb_eval = moe_probe_cb;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        die("probe-moe: failed to create context");
    }

    llama_batch b = llama_batch_init((int) toks.size(), 0, 1);
    for (int i = 0; i < (int) toks.size(); ++i) {
        b.token[i] = toks[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = (int) toks.size();
    if (llama_decode(ctx, b) != 0) {
        llama_batch_free(b);
        llama_free(ctx);
        llama_model_free(model);
        die("probe-moe: llama_decode failed");
    }
    llama_batch_free(b);

    auto write_bin = [&](const std::string & path, const void * ptr, size_t nbytes) {
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) die(("cannot write " + path).c_str());
        if (nbytes > 0 && fwrite(ptr, 1, nbytes, f) != nbytes) die(("short write " + path).c_str());
        fclose(f);
    };

    printf("{\"n_tokens\":%zu,\"layers\":{", toks.size());
    bool first = true;
    for (const auto & [il, L] : st.layers) {
        write_bin(out_dir + "/L" + std::to_string(il) + "_cur.f32", L.cur.data(), L.cur.size() * sizeof(float));
        write_bin(out_dir + "/L" + std::to_string(il) + "_logits.f32", L.logits.data(), L.logits.size() * sizeof(float));
        write_bin(out_dir + "/L" + std::to_string(il) + "_topk.i32", L.topk.data(), L.topk.size() * sizeof(int32_t));
        write_bin(out_dir + "/L" + std::to_string(il) + "_weights.f32", L.weights.data(), L.weights.size() * sizeof(float));
        write_bin(out_dir + "/L" + std::to_string(il) + "_moe_out.f32", L.moe_out.data(), L.moe_out.size() * sizeof(float));
        if (!first) printf(",");
        first = false;
        printf("\"%d\":{\"d_in\":%d,\"n_exp\":%d,\"k_used\":%d,\"n_tok\":%d}", il, L.d_in, L.n_exp, L.k_used, L.n_tok);
    }
    printf("}}\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) die("usage: ts-pack-eval backends | probe-moe ... | run -m MODEL -f PROMPTS.nul [-n 32] [-ngl 0] [-t 4] [-o LOGITS.bin] [--lora ADAPTER.gguf] [--lora-scale 1.0]");
    std::string cmd = argv[1];
    if (cmd == "backends") return cmd_backends();
    if (cmd == "probe-moe") return cmd_probe_moe(argc, argv);
    if (cmd != "run") die("unknown command");

    std::string model_path, prompt_file, logits_out;
    std::vector<std::string> lora_paths;
    float lora_scale = 1.0f;
    int n_gen = 32, ngl = 0, n_threads = 4;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "-m") model_path = argv[i + 1];
        else if (k == "-f") prompt_file = argv[i + 1];
        else if (k == "-n") n_gen = atoi(argv[i + 1]);
        else if (k == "-ngl") ngl = atoi(argv[i + 1]);
        else if (k == "-t") n_threads = atoi(argv[i + 1]);
        else if (k == "-o") logits_out = argv[i + 1];
        else if (k == "--lora") lora_paths.push_back(argv[i + 1]);
        else if (k == "--lora-scale") lora_scale = strtof(argv[i + 1], nullptr);
        else die("unknown option");
    }
    if (model_path.empty() || prompt_file.empty()) die("-m and -f are required");

    std::ifstream in(prompt_file, std::ios::binary);
    if (!in) die("cannot open prompt file");
    std::stringstream ss;
    ss << in.rdbuf();
    std::string raw = ss.str();
    std::vector<std::string> prompts;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t end = raw.find('\0', pos);
        if (end == std::string::npos) end = raw.size();
        if (end > pos) prompts.push_back(raw.substr(pos, end - pos));
        pos = end + 1;
    }
    if (prompts.empty()) die("no prompts in prompt file");

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("failed to load model");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        die("failed to create llama_context");
    }

    std::vector<llama_adapter_lora *> loras;
    std::vector<float> lora_scales;
    for (const auto & lp : lora_paths) {
        llama_adapter_lora * a = llama_adapter_lora_init(model, lp.c_str());
        if (!a) {
            llama_free(ctx);
            llama_model_free(model);
            die(("failed to load LoRA adapter: " + lp).c_str());
        }
        loras.push_back(a);
        lora_scales.push_back(lora_scale);
    }
    if (!loras.empty()) {
        if (llama_set_adapters_lora(ctx, loras.data(), loras.size(), lora_scales.data()) != 0) {
            llama_free(ctx);
            llama_model_free(model);
            die("llama_set_adapters_lora failed");
        }
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    FILE * fout = nullptr;
    if (!logits_out.empty()) {
        fout = fopen(logits_out.c_str(), "wb");
        if (!fout) die("cannot open logits output file");
    }

    bool has_nan = false;
    printf("{\"n_vocab\":%d,\"n_prompts\":%zu,\"n_gen\":%d,\"prompts\":[", n_vocab, prompts.size(), n_gen);
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> pt = tokenize_prompt(vocab, prompts[pi]);
        decode_tokens(ctx, pt, 0);
        int cur_pos = (int) pt.size();

        if (pi > 0) printf(",");
        printf("{\"i\":%zu,\"n_prompt\":%zu,\"tokens\":[", pi, pt.size());
        for (int step = 0; step < n_gen; ++step) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (!logits) die("null logits");
            int best = 0;
            float best_v = -INFINITY;
            for (int v = 0; v < n_vocab; ++v) {
                float val = logits[v];
                if (!std::isfinite(val)) {
                    has_nan = true;
                }
                if (val > best_v) {
                    best_v = val;
                    best = v;
                }
            }
            if (fout) {
                fwrite(logits, sizeof(float), (size_t) n_vocab, fout);
            }
            if (step > 0) printf(",");
            printf("%d", best);
            if (step + 1 < n_gen) {
                decode_tokens(ctx, { best }, cur_pos++);
            }
        }
        printf("]}");
    }
    printf("],\"has_nan\":%s}\n", has_nan ? "true" : "false");

    if (fout) fclose(fout);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return has_nan ? 2 : 0;
}
