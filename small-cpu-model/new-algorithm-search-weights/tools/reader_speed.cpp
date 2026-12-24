// reader_speed MODEL WEIGHTS TOKENS ROUNDS: words per second of the prompt reader for pieces of different sizes, behind 1,000 words
#include "reader.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 4096); auto tok = read_tokens(v[3]); Reader r(e); r.forward(tok.data(), 1000, 0); std::vector<double> ms[5]; const int sizes[] = {20, 50, 110, 340, 1024}; for (int q = 0; q < atoi(v[4]); q++) for (int i = 0; i < 5; i++) { const int n = sizes[i]; const double a = now(); r.forward(&tok[1000 + 100 * (q % 8)], n, 1000, nullptr, true); ms[i].push_back(1e3 * (now() - a)); }
    for (int i = 0; i < 5; i++) { std::sort(ms[i].begin(), ms[i].end()); const double m = ms[i][ms[i].size() / 2]; printf("%d: %.0f ms (best %.0f), %.0f words/s | ", sizes[i], m, ms[i][0], sizes[i] / m * 1e3); } puts("");
}
