// ts-logits: logits/greedy dumper for the spec §5 checks. MIT, tritspeed.
//   ts-logits inv -m MODEL -t T -f PROMPT.txt -o OUT.bin      first 64 positions' f32 logits -> OUT.bin,
//                                                             then 64 greedy tokens -> stdout (one line)
//   ts-logits gen -m MODEL -t T -f PROMPTS.nul -n 256 -o OUT.jsonl   NUL-separated prompts; per prompt a JSON line
//                                                             with greedy tokens and the top1-top2 logit gap per step
// Greedy = argmax, ties to the lowest id. CPU only (n_gpu_layers = 0). Same n_batch/n_ubatch everywhere (512).
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

static void die(const char * m) { fprintf(stderr, "ts-logits: %s\n", m); exit(1); }

static std::vector<llama_token> tok(const llama_vocab * v, const std::string & s) {
    int n = -llama_tokenize(v, s.c_str(), (int) s.size(), nullptr, 0, true, false);
    std::vector<llama_token> t(n);
    if (llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), n, true, false) != n) die("tokenize");
    return t;
}

static void top2(const float * l, int nv, int & a, float & ga) {
    int i1 = 0; float v1 = l[0], v2 = -INFINITY;
    for (int i = 1; i < nv; i++) {
        if (l[i] > v1) { v2 = v1; v1 = l[i]; i1 = i; } else if (l[i] > v2) { v2 = l[i]; }
    }
    a = i1; ga = v1 - v2;
}

// decode tokens [0, n) at positions p0.., logits for all (all=true) or last only
static void run(llama_context * ctx, const std::vector<llama_token> & t, int p0, bool all) {
    const int nb = (int) llama_n_batch(ctx);
    for (int s = 0; s < (int) t.size(); s += nb) {
        int n = std::min(nb, (int) t.size() - s);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; i++) {
            b.token[i] = t[s + i]; b.pos[i] = p0 + s + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0;
            b.logits[i] = all || (s + i == (int) t.size() - 1);
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) die("decode");
        llama_batch_free(b);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) die("usage: ts-logits inv|gen -m MODEL -t T -f FILE [-n N] -o OUT");
    std::string mode = argv[1], model, file, out; int T = 1, N = 256;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "-m") model = argv[i + 1]; else if (k == "-t") T = atoi(argv[i + 1]);
        else if (k == "-f") file = argv[i + 1]; else if (k == "-n") N = atoi(argv[i + 1]);
        else if (k == "-o") out = argv[i + 1]; else die("bad arg");
    }
    std::ifstream in(file, std::ios::binary); if (!in) die("open prompt file");
    std::stringstream ss; ss << in.rdbuf(); std::string text = ss.str();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(model.c_str(), mp); if (!m) die("load model");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1; cp.n_threads = T; cp.n_threads_batch = T;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(m, cp); if (!ctx) die("context");
    const llama_vocab * v = llama_model_get_vocab(m); const int nv = llama_vocab_n_tokens(v);

    if (mode == "inv") {
        std::vector<llama_token> t = tok(v, text);
        if (t.size() < 64) die("invariance prompt must tokenize to >= 64 tokens");
        t.resize(64);
        run(ctx, t, 0, true);
        FILE * f = fopen(out.c_str(), "wb"); if (!f) die("open out");
        for (int i = 0; i < 64; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), nv, f);
        fclose(f);
        int a; float g; top2(llama_get_logits_ith(ctx, 63), nv, a, g);
        printf("tokens");
        for (int s = 0; s < 64; s++) {
            printf(" %d", a);
            run(ctx, {a}, 64 + s, false);
            top2(llama_get_logits_ith(ctx, -1), nv, a, g);
        }
        printf("\n");
    } else if (mode == "gen") {
        FILE * f = fopen(out.c_str(), "w"); if (!f) die("open out");
        size_t p = 0; int idx = 0;
        while (p < text.size()) {
            size_t e = text.find('\0', p); if (e == std::string::npos) e = text.size();
            std::string pr = text.substr(p, e - p); p = e + 1;
            if (pr.empty()) continue;
            llama_memory_clear(llama_get_memory(ctx), true);
            std::vector<llama_token> t = tok(v, pr);
            run(ctx, t, 0, false);
            std::string toks, gaps; int a; float g; int pos = (int) t.size();
            for (int s = 0; s < N; s++) {
                top2(llama_get_logits_ith(ctx, -1), nv, a, g);
                char buf[64];
                snprintf(buf, sizeof buf, "%s%d", s ? "," : "", a); toks += buf;
                snprintf(buf, sizeof buf, "%s%.9g", s ? "," : "", g); gaps += buf;
                if (s + 1 < N) run(ctx, {a}, pos++, false);
            }
            fprintf(f, "{\"i\":%d,\"n_prompt\":%zu,\"tokens\":[%s],\"gap\":[%s]}\n", idx++, t.size(), toks.c_str(), gaps.c_str());
            fflush(f);
        }
        fclose(f);
    } else die("mode must be inv or gen");
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}
