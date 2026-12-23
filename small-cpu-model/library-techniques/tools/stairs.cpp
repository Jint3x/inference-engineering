// stairs MODEL WEIGHTS PROMPTS QUESTION ROUNDS TABLE: measures passes with 1 to 25 words after 600 and after 3,000 words of a prompt, all sizes in turns,
// and writes the table that PACE=TABLE gives to the guessing (lookup.h). The prompt needs 3,200 words. Takes about two minutes; run it once per machine type.
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int c, char ** v) {
    if (c < 7) { fprintf(stderr, "stairs MODEL WEIGHTS PROMPTS QUESTION ROUNDS TABLE\n"); return 1; }
    Engine e(v[1], v[2], 4, 4096); e.margin = 10; auto file = read_tokens(v[3]); const int32_t * p = file.data() + 1; for (int q = atoi(v[4]); q > 0; q--) p += *p + 1;
    if (*p++ < 3200) { fprintf(stderr, "the prompt is too short\n"); return 1; }
    const int R = std::max(1, atoi(v[5])); const std::vector<int> size = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25}; float * z = (float *) big_alloc((size_t) VOCAB * 4 * 25); FILE * out = fopen(v[6], "w"); if (!out) return 1;
    int have = 0; for (int n : {600, 3000}) {
        for (; have < n + 130; have += MAX_BATCH) e.forward(p + have, MAX_BATCH, have);
        std::vector<std::vector<double>> t(size.size());
        for (int r = -1; r < R; r++) for (size_t w = 0; w < size.size(); w++) { const int at = n + (r + 1) * 5 % 100; const double a = now(); e.forward(p + at, size[w], at); e.logits(e.hidden, size[w], z); if (r >= 0) t[w].push_back(1e3 * (now() - a)); }
        for (size_t w = 0; w < size.size(); w++) { std::sort(t[w].begin(), t[w].end()); fprintf(out, "%d %d %.2f\n", n, size[w], t[w][R / 2]); printf("after %d words, pass with %d: %.1f ms\n", n, size[w], t[w][R / 2]); }
    }
    fclose(out); return 0;
}
