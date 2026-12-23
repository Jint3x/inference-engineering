// mix MODEL DIR FILE KVFILE CONTEXT ROUNDS: time of an answer pass (1 or 4 words), of a prompt piece of another conversation, and of both in one pass
#include "engine.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 8192); auto file = read_tokens(v[3]); const int32_t * q = file.data() + 1; std::vector<const int32_t *> p; for (int i = 0; i < file[0]; i++) { p.push_back(q + 1); q += *q + 1; } const int ctx = atoi(v[4]), R = atoi(v[5]);
    for (int i = 0; i < ctx; i += MAX_BATCH) { const int m = std::min(MAX_BATCH, ctx - i); e.forward(p[0] + i, m, i, 0); e.forward(p[1] + i, m, i, 4096); }
    struct Way { int a, b; }; const std::vector<Way> ways = {{1, 0}, {2, 0}, {4, 0}, {8, 0}, {1, 1}, {2, 2}, {4, 4}, {0, 16}, {0, 32}, {0, 64}, {0, 128}, {1, 16}, {4, 16}, {4, 32}, {4, 64}, {4, 124}}; std::vector<std::vector<double>> t(ways.size());
    for (int r = -1; r < R; r++) for (size_t w = 0; w < ways.size(); w++) { int32_t tok[128]; int m = 0; const int off = (r + 1) * 8 % 64; for (int i = 0; i < ways[w].a; i++, m++) tok[m] = p[0][ctx + off + i], e.spot[m] = {ctx + off + i, 0}; for (int i = 0; i < ways[w].b; i++, m++) tok[m] = p[1][ctx + off + i], e.spot[m] = {ctx + off + i, 4096}; const double a = now(); e.run_pass(tok, m); if (r >= 0) t[w].push_back(1e3 * (now() - a)); }
    for (size_t w = 0; w < ways.size(); w++) { std::sort(t[w].begin(), t[w].end()); printf("%3d words of A, %3d of B: %.1f ms\n", ways[w].a, ways[w].b, t[w][t[w].size() / 2]); }
}
