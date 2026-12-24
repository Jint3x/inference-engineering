// pair MODEL WEIGHTS DRAFT_ORIGINAL REQUESTS ROUNDS NEW_WORDS SKIP DRAFT_A DRAFT_B [CONTEXT]: writes every answer with both drafters, in turns, in one program
#include "../src/generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, c > 10 ? atoi(v[10]) : 8192); auto r = read_tokens(v[4]); const int rounds = atoi(v[5]), nn = atoi(v[6]), skip = atoi(v[7]); Draft a(e, v[8], v[3]), b(e, v[9], v[3]); Generator A(e, &a), B(e, &b); Generator * g[2] = {&A, &B};
    std::vector<double> all; double sum[2] = {}, words[2] = {}; size_t at = 1; for (int q = 0; q < r[0]; q++) { const int n = r[at++]; std::vector<int32_t> p(r.begin() + at, r.begin() + at + n); at += n; if (q < skip || n + nn + 16 > e.max_ctx) continue;
        std::vector<double> x[2]; double guesses[2] = {}, passes[2] = {}; for (int k = 0; k < rounds; k++) for (int i = 0; i < 2; i++) { const int w = (i + k + q) % 2; A.have.clear(); B.have.clear(); g[w]->read(p); Sampler s; g[w]->write(nn, s, [&](int32_t t) { return t != 1 && t != 130073; }); const auto & t = g[w]->stats; x[w].push_back(t.answer / t.answer_s); sum[w] += t.answer_s; words[w] += t.answer; guesses[w] += t.answer; passes[w] += t.passes; }
        double m[2]; for (int w = 0; w < 2; w++) { std::sort(x[w].begin(), x[w].end()); m[w] = x[w][rounds / 2]; } all.push_back(m[1] / m[0]); printf("%d (%d words): %.1f and %.1f tokens/s, %.2f and %.2f words per pass, ratio %.3f\n", q, n, m[0], m[1], guesses[0] / passes[0], guesses[1] / passes[1], m[1] / m[0]); fflush(stdout); }
    std::sort(all.begin(), all.end()); printf("all: %.1f and %.1f tokens/s, median ratio %.3f\n", words[0] / sum[0], words[1] / sum[1], all[all.size() / 2]);
}
