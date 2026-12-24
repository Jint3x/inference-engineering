// Is the best word still the best one when only words within `margin` get exact scores? marg MODEL WEIGHTS HIDDEN COUNT
#include "../src/engine.h"
#include <cstdio>
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 1024); const int n = atoi(v[4]); FILE * f = fopen(v[3], "rb"); std::vector<float> h((size_t) n * D); if (fread(h.data(), 4, h.size(), f) != h.size()) return 1;
    std::vector<float> out((size_t) 8 * VOCAB); const float ms[] = {30, 14, 10, 8, 6}; int wrong[5] = {};
    for (int i = 0; i + 8 <= n; i += 8) { int right[8]; for (int k = 0; k < 5; k++) { e.margin = ms[k]; e.logits(&h[(size_t) i * D], 8, out.data()); for (int m = 0; m < 8; m++) { const float * o = &out[(size_t) m * VOCAB]; const int b = std::max_element(o, o + VOCAB) - o; if (!k) right[m] = b; else wrong[k] += b != right[m]; } } }
    for (int k = 1; k < 5; k++) printf("margin %.0f: %d of %d wrong\n", ms[k], wrong[k], n / 8 * 8);
}
