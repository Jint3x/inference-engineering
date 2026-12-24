// look MODEL WEIGHTS DRAFT DRAFT_ORIGINAL REQUESTS ROUNDS NEW_WORDS SHORTEST: every answer with a drafter that looks at everything and one that looks at the newest 6,144 words, in turns, in one program
#include "../src/generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 16384); auto r = read_tokens(v[5]); const int rounds = atoi(v[6]), nn = atoi(v[7]), least = atoi(v[8]); Draft d(e, v[3], v[4]); Generator g(e, &d); const int S = 2; const int window[S] = {1 << 20, 6144};
    std::vector<double> all[S]; double sum[S] = {}, words[S] = {}; size_t at = 1; for (int q = 0; q < r[0]; q++) { const int n = r[at++]; std::vector<int32_t> p(r.begin() + at, r.begin() + at + n); at += n; if (n < least || n + nn + 16 > e.max_ctx) continue;
        g.have.clear(); g.read(p); std::vector<double> x[S]; double w[S] = {}, passes[S] = {};
        for (int k = 0; k < rounds; k++) for (int i = 0; i < S; i++) { const int s = (i + k + q) % S; d.window = window[s]; g.have = p; g.read(p); Sampler pick; g.write(nn, pick, [&](int32_t) { return true; }); const auto & t = g.stats; x[s].push_back(t.answer / t.answer_s); sum[s] += t.answer_s; words[s] += t.answer; w[s] += t.answer; passes[s] += t.passes; }
        printf("%d (%d words):", q, n); double m[S]; for (int s = 0; s < S; s++) { std::sort(x[s].begin(), x[s].end()); m[s] = x[s][rounds / 2]; all[s].push_back(m[s] / m[0]); printf("  %.1f tokens/s, %.2f per pass (%.3f)", m[s], w[s] / passes[s], m[s] / m[0]); } puts(""); fflush(stdout); }
    printf("all:"); for (int s = 0; s < S; s++) { double mean = 0; for (double a : all[s]) mean += a / all[s].size(); printf("  %.1f tokens/s, mean ratio %.3f", words[s] / sum[s], mean); } puts("");
}
