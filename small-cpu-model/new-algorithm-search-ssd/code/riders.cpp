// riders MODEL SMALL NAME SEQ SKIP STEP: how often a rider names the same next word as the exact model, by the number of exact words before it
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 8192); std::string name = v[3]; const int L = atoi(v[4]), skip = atoi(v[5]), step = atoi(v[6]); auto tok = read_tokens((name + ".bin").c_str()); std::vector<int32_t> mask; if (FILE * f = fopen((name + ".mask").c_str(), "rb")) { fclose(f); mask = read_tokens((name + ".mask").c_str()); }
    const int R = 6, Es[] = {1, 2, 3, 4, 6}; long hit[5][R] = {}, n[5] = {}; double own[5] = {}; long on[5] = {}; float * z = (float *) big_alloc((size_t) VOCAB * 4 * 16); Reader rd(e); auto top = [&](int m) { const float * a = z + (size_t) m * VOCAB; return (int) (std::max_element(a, a + VOCAB) - a); };
    for (int s = 0; s < (int) tok.size() / L; s++) { const int32_t * t = &tok[(size_t) s * L]; for (int i = 0; i < L; i += Reader::MOST) rd.forward(t + i, std::min<int>(Reader::MOST, L - i), i);
        for (int p = skip; p + 13 < L; p += step) { bool ok = true; if (!mask.empty()) for (int i = 0; i < 13; i++) ok &= mask[(size_t) s * L + p + i] != 0; if (!ok) continue;
            e.riders_from = 1 << 30; e.forward(t + p, 12, p); e.logits(e.hidden, 12, z); int ref[12]; for (int i = 0; i < 12; i++) ref[i] = top(i);
            for (int k = 0; k < 5; k++) { const int E = Es[k]; e.riders_from = E; e.rider_own = 0; e.rider_n = 0; e.forward(t + p, E + R, p); e.logits(e.hidden, E + R, z); for (int i = 0; i < R; i++) hit[k][i] += top(E + i) == ref[E + i]; n[k]++; own[k] += e.rider_own; on[k] += e.rider_n; }
            e.riders_from = 1 << 30; e.forward(t + p, 12, p); } }
    for (int k = 0; k < 5; k++) { printf("%d exact words (%ld places): own experts' weight present %.2f; rider names the exact model's word:", Es[k], n[k], own[k] / on[k]); for (int i = 0; i < R; i++) printf(" %.3f", (double) hit[k][i] / n[k]); puts(""); }
}
