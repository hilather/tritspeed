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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

int main(int argc, char ** argv) {
    if (argc < 2) die("usage: ts-pack-eval backends | run -m MODEL -f PROMPTS.nul [-n 32] [-ngl 0] [-t 4] [-o LOGITS.bin] [--lora ADAPTER.gguf] [--lora-scale 1.0]");
    std::string cmd = argv[1];
    if (cmd == "backends") return cmd_backends();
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
