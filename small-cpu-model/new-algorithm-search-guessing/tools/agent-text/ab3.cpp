// ab2 MODEL WEIGHTS PROMPTS N_NEW DRAFT DRAFT.safetensors ROUNDS ONLY... : the same answers with the drafter looking back over everything or the newest 6,144 words, in turns
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 16384); Draft d(e, v[5], v[6]); Generator g(e, &d); auto file = read_tokens(v[3]); const int nn = atoi(v[4]), rounds = atoi(v[7]);
    const struct { const char * name; int window, old; } way[] = {{"everything", 1 << 30, 1}, {"6144", 6144, 1}, {"6144, new sureness", 6144, 0}}; constexpr int K = 3; double S[K] = {}; long N[K] = {}, Q[K] = {};
    const int32_t * p = file.data() + 1; for (int q = 0; q < file[0]; q++) { const int n = *p++; std::vector<int32_t> t(p, p + n); p += n; bool on = c <= 8; for (int i = 8; i < c; i++) on |= atoi(v[i]) == q; if (!on) continue; g.have.clear();
        for (int r = 0; r < rounds; r++) for (int j = 0; j < K; j++) { const int k = (j + r) % K; d.window = way[k].window; OLD_SURE = way[k].old; if (!g.read(t)) return 1; Sampler s; s.temperature = 0.9f; s.top_p = 0.95f; s.seed = 1000 + 77 * r + q; int w = 0; g.write(nn, s, [&](int32_t x) { w++; return x != 1 && x != 130073; });
            S[k] += g.stats.answer_s; N[k] += g.stats.answer; Q[k] += g.stats.passes; printf("prompt %d (%d words) %-20s %d new, %.1f/s, %.2f per pass\n", q, n, way[k].name, (int) g.stats.answer, g.stats.answer / g.stats.answer_s, (double) g.stats.answer / g.stats.passes); fflush(stdout); } }
    for (int k = 0; k < K; k++) printf("all %-20s %.2f/s, %.3f per pass\n", way[k].name, N[k] / S[k], (double) N[k] / Q[k]);
}
