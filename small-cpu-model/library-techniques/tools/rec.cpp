// rec MODEL WEIGHTS PROMPTS REQUEST N_NEW DRAFT.mcq DRAFT.safetensors OUT: greedy answer word by word, with the drafter's candidates and the model's 32 best words at every place
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Draft d(e, v[6], v[7]); Generator g(e, &d); auto file = read_tokens(v[3]); const int32_t * p = file.data() + 1; for (int q = 0; q < atoi(v[4]); q++) p += *p + 1;
    std::vector<int32_t> tk(p + 1, p + 1 + *p); const int nn = atoi(v[5]); FILE * f = fopen(v[8], "wb"); g.read(tk); const int32_t head[2] = {(int) tk.size(), nn}; fwrite(head, 4, 2, f); fwrite(tk.data(), 4, tk.size(), f);
    Sampler pick; int next = pick(g.z), pos = tk.size(); std::vector<int> o(VOCAB); e.margin = 20;
    for (int i = 0; i < nn; i++, pos++) {
        int32_t out[8]; float s[8]; d.guess(next, pos, 7, out, s); fwrite(&next, 4, 1, f); fwrite(out, 4, 7, f); fwrite(s, 4, 7, f); fwrite(d.cand_id, 4, 7 * 48, f); fwrite(d.cand_s, 4, 7 * 48, f);
        e.forward(&next, 1, pos); d.feed(1, pos); d.hear(&next, 1); e.logits(e.hidden, 1, g.z); for (int k = 0; k < VOCAB; k++) o[k] = k; std::partial_sort(o.begin(), o.begin() + 32, o.end(), [&](int a, int b) { return g.z[a] > g.z[b]; });
        int32_t ids[32]; float zs[32]; for (int k = 0; k < 32; k++) { ids[k] = o[k]; zs[k] = g.z[o[k]]; } fwrite(ids, 4, 32, f); fwrite(zs, 4, 32, f); next = o[0];   // what follows this word
    }
    fclose(f);
}
