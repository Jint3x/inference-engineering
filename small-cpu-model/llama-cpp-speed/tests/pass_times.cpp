// Median time to compute 1, 2, 3, ... tokens together, in turns. Every pass computes tokens of real text, and the positions move on.
// SWITCH=NAME sets the environment variable NAME to 0 and 1 in turns, for code that reads it at every pass, and reports both.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>
int main(int argc, char ** argv) {      // MODEL TEXT DEPTH ROUNDS SIZES...
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params()); const llama_vocab * vocab = llama_model_get_vocab(model);
    std::stringstream ss; ss << std::ifstream(argv[2]).rdbuf(); std::string text = ss.str();
    std::vector<llama_token> tok(text.size()); tok.resize(llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), true, false));
    const int depth = atoi(argv[3]), rounds = atoi(argv[4]);
    auto cp = llama_context_default_params(); cp.n_ctx = depth + 1024; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4; llama_context * ctx = llama_init_from_model(model, cp);
    auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    int at = 0; auto pass = [&](int n, bool logits) { llama_batch b = llama_batch_init(n, 0, 1);
        for (int k = 0; k < n; k++) { b.token[k] = tok[(at + k) % tok.size()]; b.pos[k] = at + k; b.n_seq_id[k] = 1; b.seq_id[k][0] = 0; b.logits[k] = logits; } b.n_tokens = n;
        double t = now(); if (llama_decode(ctx, b)) { puts("decode failed"); exit(1); } llama_synchronize(ctx); t = now() - t; llama_batch_free(b); at += n; return t; };
    const std::string saved = std::string("/tmp/pass-state-") + argv[3]; std::vector<llama_token> dummy(1); size_t nd = 0;
    if (depth) { if (!llama_state_load_file(ctx, saved.c_str(), dummy.data(), 1, &nd)) { while (at < depth) pass(std::min(512, depth - at), false); llama_state_save_file(ctx, saved.c_str(), dummy.data(), 1); } at = depth; }
    const char * name = getenv("SWITCH"); std::map<int, std::vector<double>> times[2]; pass(1, true);
    for (int r = 0; r < rounds * (name ? 2 : 1); r++) { const int on = name ? r % 2 : 0; if (name) setenv(name, on ? "1" : "0", 1); if (at > depth + 900) { llama_memory_seq_rm(llama_get_memory(ctx), 0, depth, -1); at = depth; } for (int i = 5; i < argc; i++) times[on][atoi(argv[i])].push_back(pass(atoi(argv[i]), true)); }
    for (int on = 0; on < (name ? 2 : 1); on++) { if (name) printf("%s=%d  ", name, on); for (auto & [n, v] : times[on]) { std::sort(v.begin(), v.end()); printf("%d: %.1f  ", n, v[v.size() / 2]); } puts("ms"); }
}
