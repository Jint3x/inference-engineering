// same: passes with and without the cheaper fetch list give the same bits
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) { Engine e(v[1], v[2], 4, 4096); Reader r(e); auto text = read_tokens("../mt/c1.tok"); r.forward(text.data(), 1024, 0); std::vector<float> a((size_t) 8 * VOCAB), b = a; int bad = 0, n = 0; e.help = false; for (int q = 0; q < 30; q++) for (int M : {1, 3, 8}) { CHEAP = 0; e.forward(&text[1024 + 30 * q], M, 1024); e.logits(e.hidden, M, a.data()); CHEAP = 1; e.forward(&text[1024 + 30 * q], M, 1024); e.logits(e.hidden, M, b.data()); n++; bad += memcmp(a.data(), b.data(), (size_t) M * VOCAB * 4) != 0; } printf("%d of %d passes differ\n", bad, n); }
