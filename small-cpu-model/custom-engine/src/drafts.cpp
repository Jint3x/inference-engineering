// drafts MODEL WEIGHTS PROMPTS REQUEST N_NEW DRAFT.mcq DRAFT.safetensors OUT [BLOCK]: writes one answer word by word and records what the drafter would have guessed at every place
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Draft d(e, v[6], v[7]); Generator g(e, &d); auto file = read_tokens(v[3]); const int32_t * p = file.data() + 1; for (int q = 0; q < atoi(v[4]); q++) p += *p + 1;
    std::vector<int32_t> tk(p + 1, p + 1 + *p); const int nn = atoi(v[5]), K = v[9] ? atoi(v[9]) : 7; FILE * f = fopen(v[8], "wb");
    g.read(tk);
    Sampler pick; std::vector<int32_t> all = tk, guess; std::vector<float> sure; int next = pick(g.z), pos = tk.size();
    for (int i = 0; i < nn; i++, pos++) {
        int32_t out[16]; float s[16]; d.guess(next, pos, K, out, s); guess.insert(guess.end(), out, out + K); sure.insert(sure.end(), s, s + K); all.push_back(next);
        e.forward(&next, 1, pos); d.feed(1, pos); d.hear(&next, 1); e.logits(e.hidden, 1, g.z); next = pick(g.z);
    }
    all.push_back(next); const int32_t head[4] = {(int) tk.size(), nn, K, (int) all.size()}; fwrite(head, 4, 4, f); fwrite(all.data(), 4, all.size(), f); fwrite(guess.data(), 4, guess.size(), f); fwrite(sure.data(), 4, sure.size(), f); fclose(f);
    double hits = 0, passes = 0; for (int i = 0; i < nn;) { int k = 0; while (k < K && i + k + 1 <= nn && guess[i * K + k] == all[tk.size() + i + k + 1]) k++; i += k + 1; hits += k; passes++; } printf("request %s, block %d: %.2f words per pass if all guesses are checked\n", v[4], K, nn / passes);
}
