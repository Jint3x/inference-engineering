// pacetest MODEL WEIGHTS PROMPTS N_NEW DRAFT.mcq DRAFT.safetensors ROUNDS QUESTION ...: the same answers with the built-in and with the measured table of pass times (PACE=file), in turns.
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Draft d(e, v[5], v[6]); Generator g(e, &d); auto file = read_tokens(v[3]); const int nn = atoi(v[4]), R = atoi(v[7]); if (!Pace::table().known) { fprintf(stderr, "PACE is missing\n"); return 1; }
    for (int k = 8; k < c; k++) { const int32_t * q = file.data() + 1; for (int i = atoi(v[k]); i > 0; i--) q += *q + 1; const std::vector<int32_t> p(q + 1, q + 1 + *q); std::vector<int32_t> first; std::vector<double> t[2], ratio; int passes[2] = {}, guesses[2] = {}, words = 0; bool same = true;
        for (int r = -1; r < R; r++) { double now_[2]; for (int j = 0; j < 2; j++) { const int w = (r & 1) ? 1 - j : j; Pace::table().known = w; g.pace = Pace(); if (!g.read(p)) return 1; std::vector<int32_t> a; Sampler s; g.write(nn, s, [&](int32_t x) { a.push_back(x); return x != 1 && x != 130073; }); if (first.empty()) first = a; same &= a == first; words = a.size(); now_[w] = g.stats.answer_s; passes[w] = g.stats.passes; guesses[w] = g.stats.guesses; } if (r >= 0) { t[0].push_back(now_[0]); t[1].push_back(now_[1]); ratio.push_back(now_[0] / now_[1]); } }
        std::vector<double> x = ratio; for (auto * y : {&t[0], &t[1], &x}) std::sort(y->begin(), y->end());
        printf("request %s, %zu words of prompt, %d written: built-in %.1f tokens/s (%d passes, %d guesses), measured table %.1f (%d, %d), gain %.3fx (quarters %.3f to %.3f), %s\n", v[k], p.size(), words, words / t[0][R / 2], passes[0], guesses[0], words / t[1][R / 2], passes[1], guesses[1], x[R / 2], x[R / 4], x[3 * R / 4], same ? "same words" : "OTHER WORDS"); fflush(stdout); }
}
