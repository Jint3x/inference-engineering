// trace MODEL SMALL TOKENS.bin FROM N OUT: chosen experts, [word][layer 1..27][16], and with OUT "-" checksums of the scores
#include "engine_t.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static uint64_t sum(const float * p, size_t n) { uint64_t h = 0; for (size_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, p + i, 4); h = (h ^ u) * 1099511628211ull; } return h; }
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 8192); e.help = false; auto t = read_tokens(v[3]); const int from = atoi(v[4]), n = atoi(v[5]);
    if (!strcmp(v[6], "-")) { float * lg = (float *) big_alloc((size_t) 8 * VOCAB * 4); for (int i = 0; i < n; i += 8) { e.forward(&t[from + i], 8, i); e.logits(e.hidden, 8, lg); printf("%d %016lx %016lx\n", i, sum(e.hidden, 8 * D), sum(lg, (size_t) 8 * VOCAB)); } return 0; }
    std::vector<uint8_t> tr, out((size_t) n * 27 * 16); const int M = 64; for (int i = 0; i + M <= n; i += M) { tr.clear(); e.trace = &tr; e.forward(&t[from + i], M, i); if (tr.size() != (size_t) M * 27 * 16) { fprintf(stderr, "%zu\n", tr.size()); return 1; } for (int l = 0; l < 27; l++) for (int m = 0; m < M; m++) memcpy(&out[((size_t) (i + m) * 27 + l) * 16], &tr[((size_t) l * M + m) * 16], 16); }
    FILE * f = fopen(v[6], "wb"); fwrite(out.data(), 1, out.size(), f); fclose(f);
}
