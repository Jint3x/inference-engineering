// Are the scores of a token the same, to the last bit, however many tokens are computed together?
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params(); llama_model * model = llama_model_load_from_file(argv[1], mp); const llama_vocab * vocab = llama_model_get_vocab(model); const int nv = llama_vocab_n_tokens(vocab);
    std::stringstream ss; ss << std::ifstream(argv[2]).rdbuf(); std::string text = ss.str();
    std::vector<llama_token> tok(text.size()); tok.resize(llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), true, false));
    const int depth0 = atoi(argv[3]);
    auto cp = llama_context_default_params(); cp.n_ctx = depth0 + 1024; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4; llama_context * ctx = llama_init_from_model(model, cp);
    const int depth = atoi(argv[3]), n = 24;
    auto run = [&](int from, int to, int at_once, std::vector<float> * out) {
        for (int i = from; i < to; i += at_once) { llama_batch b = llama_batch_init(at_once, 0, 1);
            for (int k = i; k < std::min(i + at_once, to); k++) { b.token[b.n_tokens] = tok[k]; b.pos[b.n_tokens] = k; b.n_seq_id[b.n_tokens] = 1; b.seq_id[b.n_tokens][0] = 0; b.logits[b.n_tokens++] = out != nullptr; }
            if (llama_decode(ctx, b)) { puts("decode failed"); exit(1); }
            if (out) for (int k = 0; k < b.n_tokens; k++) { const float * l = llama_get_logits_ith(ctx, k); out->insert(out->end(), l, l + nv); }
            llama_batch_free(b); }
    };
    run(0, depth, 512, nullptr); std::vector<float> one; run(depth, depth + n, 1, &one);
    for (int k : {2, 3, 5, 8, 11, -4, -8}) { llama_memory_seq_rm(llama_get_memory(ctx), 0, depth, -1); std::vector<float> many;
        if (k > 0) { run(depth, depth + n, k, &many); }
        else {      // like drafting: one right token and some wrong ones, which are removed again
            for (int i = depth; i < depth + n; i++) { const int extra = (i * 7) % -k; llama_batch b = llama_batch_init(1 + extra, 0, 1);
                for (int j = 0; j <= extra; j++) { b.token[j] = j ? tok[(i * 31 + j * 17) % depth] : tok[i]; b.pos[j] = i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1; } b.n_tokens = 1 + extra;
                if (llama_decode(ctx, b)) { puts("decode failed"); exit(1); } const float * l = llama_get_logits_ith(ctx, 0); many.insert(many.end(), l, l + nv); llama_batch_free(b); llama_memory_seq_rm(llama_get_memory(ctx), 0, i + 1, -1); }
        }
        int rows = 0; double worst = 0; for (int r = 0; r < n; r++) { rows += !memcmp(&one[(size_t) r * nv], &many[(size_t) r * nv], 4 * nv); for (int i = 0; i < nv; i++) worst = std::max(worst, (double) std::fabs(one[(size_t) r * nv + i] - many[(size_t) r * nv + i])); }
        printf("%2d at once: %d of %d tokens have the same bits, largest difference of a score %.3g\n", k, rows, n, worst); }
    // The same tokens once more after others were written there: 30 tokens at once give slightly different keys and values than one at a time
    const int far = 200, back = 30; std::vector<float> first, again;
    auto from_back = [&](int at_once, std::vector<float> * out) { llama_memory_seq_rm(llama_get_memory(ctx), 0, depth - back, -1); run(depth - back, depth, at_once, nullptr); run(depth, depth + far, 1, out); };
    from_back(1, &first); from_back(back, nullptr); from_back(1, &again);
    int rows = 0; double worst = 0; for (int r = 0; r < far; r++) { rows += !memcmp(&first[(size_t) r * nv], &again[(size_t) r * nv], 4 * nv); for (int i = 0; i < nv; i++) worst = std::max(worst, (double) std::fabs(first[(size_t) r * nv + i] - again[(size_t) r * nv + i])); }
    printf("once more: %d of %d tokens have the same bits, largest difference of a score %.3g\n", rows, far, worst);
}
