// hidden MODEL TEXT N OUT: the vectors that go into the output layer, for the first N tokens of the text, in pieces of 512
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
int main(int, char ** argv) {
    std::ifstream f(argv[2]); std::string text((std::istreambuf_iterator<char>(f)), {}); const int n = atoi(argv[3]);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params(); llama_model * model = llama_model_load_from_file(argv[1], mp); const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tok(text.size()); tok.resize(llama_tokenize(vocab, text.data(), text.size(), tok.data(), tok.size(), true, true));
    auto cp = llama_context_default_params(); cp.n_ctx = 512; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4; cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_context * ctx = llama_init_from_model(model, cp); const int width = llama_model_n_embd(model);
    FILE * out = fopen(argv[4], "wb"); llama_batch b = llama_batch_init(512, 0, 1);
    for (int at = 0; at + 512 <= n && at + 512 <= (int) tok.size(); at += 512) {
        llama_memory_clear(llama_get_memory(ctx), true); b.n_tokens = 512;
        for (int i = 0; i < 512; i++) { b.token[i] = tok[at + i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        if (llama_decode(ctx, b)) return 2;
        for (int i = 0; i < 512; i++) fwrite(llama_get_embeddings_ith(ctx, i), 4, width, out);
    }
    printf("%zu tokens in the text\n", tok.size()); fclose(out);
}
