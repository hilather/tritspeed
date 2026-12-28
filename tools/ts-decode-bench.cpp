// ts-decode-bench: lockstep greedy decode of N parallel sequences, as llama-server batches busy slots. MIT, tritspeed.
// Prints step time and a hash of every logit bit, so two builds can be compared for speed and exactness at once.
//   ts-decode-bench -m MODEL -f TEXT -np 9 -p 512 -n 128 -c 28672 -o OUT.txt
// TEXT is cut into N different prompts of P tokens. OUT gets one line per step: tokens, then the logits hash per sequence.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void die(const char * m) { fprintf(stderr, "ts-decode-bench: %s\n", m); exit(1); }

static uint64_t hash_logits(const float * l, int n, uint64_t h) {
    for (int i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, l + i, 4);
        h = (h ^ u) * 0x100000001b3ull;
    }
    return h;
}

int main(int argc, char ** argv) {
    std::string model, file, out;
    std::vector<int> nps = {9};
    int P = 512, N = 128, C = 28672, W = 16;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const char * v = argv[i + 1];
        if (k == "-m") model = v; else if (k == "-f") file = v; else if (k == "-o") out = v;
        else if (k == "-p") P = atoi(v); else if (k == "-n") N = atoi(v); else if (k == "-c") C = atoi(v); else if (k == "-w") W = atoi(v);
        else if (k == "-np") { nps.clear(); std::stringstream ss(v); std::string s; while (std::getline(ss, s, ',')) nps.push_back(atoi(s.c_str())); }
        else die("bad argument");
    }
    const int np_max = *std::max_element(nps.begin(), nps.end());
    std::ifstream in(file, std::ios::binary);
    if (!in) die("open text file");
    std::stringstream ss; ss << in.rdbuf();
    const std::string text = ss.str();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) die("load model");
    const llama_vocab * v = llama_model_get_vocab(m);
    const int nv = llama_vocab_n_tokens(v);
    std::vector<llama_token> t(text.size() + 16);
    const int nt = llama_tokenize(v, text.c_str(), (int) text.size(), t.data(), (int) t.size(), false, false);
    if (nt < P * np_max) die("text too short for the prompts");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) C * np_max; cp.n_batch = 2048; cp.n_ubatch = 512; cp.n_seq_max = np_max; cp.kv_unified = true;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) die("context");
    FILE * f = out.empty() ? nullptr : fopen(out.c_str(), "w");
    llama_batch b = llama_batch_init(2048, 0, 1);
    using clk = std::chrono::steady_clock;

    for (int np : nps) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> cur(np);
        auto argmax = [&](const float * l) { return (llama_token) (std::max_element(l, l + nv) - l); };
        const auto p0 = clk::now();
        for (int s = 0; s < np; s++) {
            for (int o = 0; o < P; o += 512) {
                b.n_tokens = std::min(512, P - o);
                for (int i = 0; i < b.n_tokens; i++) {
                    b.token[i] = t[s * P + o + i]; b.pos[i] = o + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = s; b.logits[i] = o + i == P - 1;
                }
                if (llama_decode(ctx, b)) die("prompt decode");
            }
            cur[s] = argmax(llama_get_logits_ith(ctx, -1));
        }
        llama_synchronize(ctx);
        const double p_ms = std::chrono::duration<double, std::milli>(clk::now() - p0).count();
        std::vector<double> ms;
        uint64_t all = 0xcbf29ce484222325ull;
        for (int step = 0; step < N; step++) {
            b.n_tokens = np;
            for (int s = 0; s < np; s++) {
                b.token[s] = cur[s]; b.pos[s] = P + step; b.n_seq_id[s] = 1; b.seq_id[s][0] = s; b.logits[s] = 1;
            }
            const auto t0 = clk::now();
            if (llama_decode(ctx, b)) die("decode");
            llama_synchronize(ctx);
            const double d = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (step >= W) ms.push_back(d);
            if (f) fprintf(f, "np%d step%d", np, step);
            for (int s = 0; s < np; s++) {
                const float * l = llama_get_logits_ith(ctx, s);
                const uint64_t h = hash_logits(l, nv, 0xcbf29ce484222325ull);
                all = (all ^ h) * 0x100000001b3ull;
                if (f) fprintf(f, " %d:%016llx", cur[s], (unsigned long long) h);
                cur[s] = argmax(l);
            }
            if (f) fprintf(f, "\n");
        }
        double sum = 0; for (double d : ms) sum += d;
        std::sort(ms.begin(), ms.end());
        printf("np %2d  prompt %6.0f ms  step median %7.3f ms  mean %7.3f  p10 %7.3f  tok/s/seq %6.2f  total %7.1f  logits %016llx\n", np, p_ms,
               ms[ms.size() / 2], sum / ms.size(), ms[ms.size() / 10], 1000.0 / ms[ms.size() / 2], np * 1000.0 / ms[ms.size() / 2], (unsigned long long) all);
        fflush(stdout);
    }
    if (f) fclose(f);
    llama_batch_free(b); llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}
