// How unequal are the weights of a word's 16 experts? Writes them for real text: [layer 1..27][word][16], sorted from large to small, and the expert numbers
#include "engine.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 8192); auto tok = read_tokens(v[3]); const int from = atoi(v[4]), n = atoi(v[5]); FILE * f = fopen(v[6], "wb");
    std::vector<float> w((size_t) 28 * n * 160);
    for (int i = 0; i + 64 <= n; i += 64) { e.gate_dump = w.data(); e.gate_at = i; e.gate_n = n; e.forward(&tok[from + i], 64, i); }
    fwrite(w.data(), 4, w.size(), f); fclose(f);
}
