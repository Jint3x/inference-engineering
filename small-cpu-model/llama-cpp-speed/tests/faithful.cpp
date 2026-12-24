// Would this build have written the same text? faithful MODEL TEXT FIRST OUT: reads TEXT and writes for every token from number FIRST on:
// its id, its log probability, the entropy, its rank, and the probability of all words that are more likely than it (temperature 1)
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>
int main(int argc, char ** argv) {
    std::ifstream f(argv[2]); std::string text((std::istreambuf_iterator<char>(f)), {}); const int first = atoi(argv[3]);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params()); const llama_vocab * vocab = llama_model_get_vocab(model); const int v = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tok(text.size() + 8); tok.resize(llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), true, true)); const int n = tok.size();
    auto cp = llama_context_default_params(); cp.n_ctx = n + 64; cp.n_batch = cp.n_ubatch = 256; cp.n_threads = cp.n_threads_batch = 4; llama_context * ctx = llama_init_from_model(model, cp);
    FILE * out = fopen(argv[4], "w"); double sum = 0, entropies = 0; int count = 0;
    for (int at = 0; at < n; at += 256) {
        const int m = std::min(256, n - at); llama_batch b = llama_batch_init(m, 0, 1); b.n_tokens = m;
        for (int i = 0; i < m; i++) { b.token[i] = tok[at + i]; b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = at + i + 1 >= first; }
        if (llama_decode(ctx, b)) return 2;
        struct row { double p = 0, h = 0, above = 0; int rank = 0; }; std::vector<row> rows(m); std::vector<std::thread> pool; const float * all = nullptr; llama_synchronize(ctx);
        std::vector<const float *> s(m); for (int i = 0; i < m; i++) s[i] = b.logits[i] && at + i + 1 < n ? llama_get_logits_ith(ctx, i) : nullptr; (void) all;
        for (int k = 0; k < 4; k++) pool.emplace_back([&, k] { for (int i = k; i < m; i += 4) if (s[i]) {
            const float top = *std::max_element(s[i], s[i] + v); const int next = tok[at + i + 1]; double z = 0, e = 0, above = 0; int rank = 0;
            for (int j = 0; j < v; j++) { const double d = s[i][j] - top, p = std::exp(d); z += p; e += p * d; if (s[i][j] > s[i][next]) { above += p; rank++; } }
            rows[i] = { s[i][next] - top - std::log(z), std::log(z) - e / z, above / z, rank }; } });
        for (auto & t : pool) t.join();
        for (int i = 0; i < m; i++) if (s[i]) { fprintf(out, "%d %d %.4f %.4f %d %.4f\n", at + i + 1, tok[at + i + 1], rows[i].p, rows[i].h, rows[i].rank, rows[i].above); sum += rows[i].p; entropies += rows[i].h; count++; }
        llama_batch_free(b);
    }
    printf("%d tokens, mean log probability %.4f, mean entropy %.4f\n", count, sum / count, entropies / count); fclose(out);
}
