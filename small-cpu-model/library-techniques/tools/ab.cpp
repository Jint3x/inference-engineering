// ab MODEL WEIGHTS_DIR FILE PROMPT CONTEXT TOKENS ROUNDS "name:key=v,key=v" "name:..."
// Answers one token at a time (the file's own tokens) after CONTEXT tokens. The variants take turns, one round each, in changing order,
// so all see the same moments. Keys that a variant does not name have their defaults. Prints the median and the best tenth per variant, the paired gain against the first, and whether the final states are the same.
#include "engine.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
static double med(std::vector<double> x, double q = .5) { std::sort(x.begin(), x.end()); return x[(size_t) ((x.size() - 1) * q)]; }
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 8192); e.margin = getenv("MARGIN") ? atof(getenv("MARGIN")) : 14; printf("%.4f GB read per token\n", e.bytes_per_token / 1e9);
    auto file = read_tokens(v[3]); const int32_t * p = file.data() + 1; for (int q = atoi(v[4]); q > 0; q--) p += *p + 1; const int np = *p++, ctx = atoi(v[5]), nt0 = atoi(v[6]), M = getenv("PASS") ? atoi(getenv("PASS")) : 1, nt = nt0 * M, R = atoi(v[7]); if (np < ctx + nt) { printf("prompt has %d tokens\n", np); return 1; }
    auto set = [&](const std::string & s) { for (size_t i = s.find(':'); i != std::string::npos && i + 1 < s.size(); i = s.find(',', i + 1)) { const size_t q = s.find('=', i); const std::string k = s.substr(i + 1, q - i - 1); const float x = atof(s.c_str() + q + 1);
        #define K(name) else if (k == #name) name = x;
        if (k == "help") e.help = x; K(PF_ROWS) K(PF_COLS) K(WAYS_ROWS) K(WAYS_COLS)
        #include "ab_keys.h"
        else { printf("no key %s\n", k.c_str()); exit(1); } } };
    {   // the same context for all, read once and kept in a file (KV=file)
        const size_t bl = e.max_ctx / 16, L = LAYERS * KVH; struct Part { void * p; size_t n; } parts[4] = {{e.keys, L * bl * 2048}, {e.key_scale, L * bl * 256}, {e.vals, L * e.max_ctx * HD}, {e.val_scale, L * e.max_ctx * 16}}; const char * kv = getenv("KV"); FILE * f = kv ? fopen(kv, "rb") : nullptr;
        if (f) { for (auto & x : parts) if (fread(x.p, 1, x.n, f) != x.n) return 1; fclose(f); }
        else { const int upto = kv ? np : ctx; for (int i = 0; i < upto; i += MAX_BATCH) e.forward(p + i, std::min(MAX_BATCH, upto - i), i); if (kv) { f = fopen(kv, "wb"); for (auto & x : parts) fwrite(x.p, 1, x.n, f); fclose(f); } } }
    const int V = c - 8; std::vector<std::vector<double>> ms(V), ot(V), ph(V, std::vector<double>(64)); std::vector<double> far(V); std::vector<int> other(V); std::vector<float> ref((size_t) nt * D); std::vector<int> word(nt); std::vector<std::vector<double>> per(V); float * lg = (float *) big_alloc((size_t) VOCAB * 4 * M);
    for (int r = 0; r < R; r++) for (int j = 0; j < V; j++) {
        const int i = r % 2 ? V - 1 - j : j; DET = ROPE_KEEP = FAST_EXP = SPLIT_ALL = ROUTER_MULTI = PREDICT = FIXED = NICE = REPEAT = 0; EARLY_LINES = 32; WAYS_ROWS = WAYS_COLS = 4;  PF_ROWS = PF_COLS = 2048; e.margin = 10; e.help = true; MANY_FROM = 9; e.exact_words = 4096; set(v[8 + i]); double a = 0, b = 0;
        
        for (int f = -1; f < nt0; f++) { const int q = std::max(f, 0) * M; const double t0 = now(); e.forward(p + ctx + q, M, ctx + q); const double t1 = now(); if (M <= 24) e.logits(e.hidden, M, lg); else { memset(lg, 0, (size_t) VOCAB * 4 * M); e.logits(e.hidden + (size_t) (M - 1) * D, 1, lg + (size_t) (M - 1) * VOCAB); } const double t2 = now(); if (f < 0) continue; a += t1 - t0; b += t2 - t1; for (int m = 0; m < M; m++) { const int k = q + m; const float * z = lg + (size_t) m * VOCAB, * hid = e.hidden + (size_t) m * D; const int w = std::max_element(z, z + VOCAB) - z; if (r + j == 0) { memcpy(&ref[(size_t) k * D], hid, D * 4); word[k] = w; } double x = 0, y = 0; for (int d = 0; d < D; d++) { const double f = ref[(size_t) k * D + d], g = hid[d] - f; x += g * g; y += f * f; } far[i] = std::max(far[i], std::sqrt(x / y)); other[i] += w != word[k]; } }
        ms[i].push_back(1e3 * (a + b) / nt0); ot[i].push_back(1e3 * b / nt0); 
        
    }
    for (int i = 0; i < V; i++) { std::vector<double> g; for (int r = 0; r < R; r++) g.push_back(ms[0][r] / ms[i][r]); printf("%-44s %6.2f ms per pass (best tenth %6.2f) = %5.1f tokens/s, output layer %.2f; against the first: %+.1f%% (quarters %+.1f to %+.1f)  largest difference of a state %.1e, other words %d\n", v[8 + i], med(ms[i]), med(ms[i], .1), 1e3 * M / med(ms[i]), med(ot[i]), 100 * (med(g) - 1), 100 * (med(g, .25) - 1), 100 * (med(g, .75) - 1), far[i], other[i]); }
    
    if (rep_all) printf("experts also used by the word before: %.3f, by one of the 8 before: %.3f\n", (double) rep_same / rep_all, (double) rep_same8 / rep_all);
    if (early_all) printf("experts guessed right before the attention: %.3f\n", (double) early_right / early_all);
}
