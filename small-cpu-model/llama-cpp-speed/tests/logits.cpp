// logits MODEL TEXT DEPTH N STATE_IN|- STATE_OUT|- OUT [norepack]
// Reads DEPTH tokens (or loads the state), then N tokens one by one, and writes the logits of each. Then `kl A B` compares two files.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    if (std::string(argv[1]) == "kl") {
        FILE * a = fopen(argv[2], "rb"), * b = fopen(argv[3], "rb"); int32_t v, w; if (!a || !b || fread(&v, 4, 1, a) != 1 || fread(&w, 4, 1, b) != 1 || v != w) return 1;
        std::vector<float> x(v), y(v); std::vector<double> kls; int same = 0; double nx = 0, ny = 0;
        while (fread(x.data(), 4, v, a) == (size_t) v && fread(y.data(), 4, v, b) == (size_t) v) {
            auto logsum = [](const std::vector<float> & z) { double m = *std::max_element(z.begin(), z.end()), s = 0; for (float f : z) s += exp(f - m); return m + log(s); };
            const double lx = logsum(x), ly = logsum(y); double kl = 0;
            for (int i = 0; i < v; i++) { const double p = x[i] - lx, q = y[i] - ly; kl += exp(p) * (p - q); }
            kls.push_back(kl); same += std::max_element(x.begin(), x.end()) - x.begin() == std::max_element(y.begin(), y.end()) - y.begin();
        }
        double sum = 0; for (double k : kls) sum += k; const size_t n = kls.size(); std::sort(kls.begin(), kls.end());
        printf("%zu tokens: mean KL %.5f, median %.5f, largest %.4f, same top token %.1f%%\n", n, sum / n, kls[n / 2], kls[n - 1], 100. * same / n);
        return 0;
    }
    const int depth = atoi(argv[3]), n = atoi(argv[4]); const std::string in = argv[5], keep = argv[6];
    std::ifstream f(argv[2]); std::string text((std::istreambuf_iterator<char>(f)), {});
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params(); mp.use_extra_bufts = !(argc > 8 && !strcmp(argv[8], "norepack"));
    llama_model * model = llama_model_load_from_file(argv[1], mp); const llama_vocab * vocab = llama_model_get_vocab(model); const int32_t v = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tok(text.size()); tok.resize(llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), true, true));
    auto cp = llama_context_default_params(); cp.n_ctx = depth + n + 64; cp.n_batch = 2048; cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    auto step = [&](int from, int count) { llama_batch b = llama_batch_get_one(tok.data() + from, count); if (llama_decode(ctx, b)) exit(2); llama_synchronize(ctx); };
    double t = now(); std::vector<llama_token> dummy(1); size_t got = 0;
    if (in != "-") { if (!llama_state_seq_load_file(ctx, in.c_str(), 0, dummy.data(), 1, &got)) return 3; }
    else for (int i = 0; i < depth; i += 512) step(i, std::min(512, depth - i));
    const double read = now() - t;
    if (keep != "-") llama_state_seq_save_file(ctx, keep.c_str(), 0, dummy.data(), 1);
    FILE * out = fopen(argv[7], "wb"); fwrite(&v, 4, 1, out); t = now();
    for (int i = 0; i < n; i++) { step(depth + i, 1); fwrite(llama_get_logits_ith(ctx, -1), 4, v, out); }
    printf("reading %.1f tokens/s, answering %.1f tokens/s\n", in == "-" ? depth / read : 0, n / (now() - t)); fclose(out);
}
