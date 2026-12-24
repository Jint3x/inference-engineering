// knob MODEL WEIGHTS: passes of 1, 2, 4 and 8 words under different settings of the fetch list, in turns
#include "generate.h"
#include <random>
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 4096); Reader r(e); auto text = read_tokens("../mt/c1.tok"); r.forward(text.data(), 1024, 0); std::vector<float> z((size_t) 16 * VOCAB); auto now = [] { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; };
    struct S { int most, near, idle; } s[] = {{256, 2048, 2048}, {128, 2048, 2048}, {512, 2048, 2048}, {1024, 2048, 2048}, {4096, 2048, 4096}, {12288, 2048, 12288}, {1024, 1024, 8192}, {256, 2048, 8192}}; constexpr int K = sizeof s / sizeof *s; const int W[] = {1, 2, 4, 8}; std::vector<double> t[K][4];
    const double end = now() + atof(v[3]); for (int q = 0; now() < end; q++) for (int w = 0; w < 4; w++) for (int j = 0; j < K; j++) { const int k = (j + q) % K; TAPE_MOST = s[k].most; TAPE_NEAR = s[k].near; TAPE_IDLE = s[k].idle; const double a = now(); e.forward(&text[1024 + (q % 200) * 40 + 8 * w], W[w], 1024); e.logits(e.hidden, W[w], z.data()); t[k][w].push_back(now() - a); }
    for (int k = 0; k < K; k++) { printf("most %5d near %4d idle %5d:", s[k].most, s[k].near, s[k].idle); for (int w = 0; w < 4; w++) { std::vector<double> q; for (size_t i = 0; i < t[k][w].size(); i++) q.push_back(t[k][w][i] / t[0][w][i]); std::sort(q.begin(), q.end()); std::vector<double> x = t[k][w]; std::sort(x.begin(), x.end()); printf("  %d words %6.2f ms (%.3f)", W[w], 1e3 * x[x.size() / 2], q[q.size() / 2]); } printf("  %zu rounds\n", t[k][0].size()); }
}
