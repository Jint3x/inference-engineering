// evw MODEL WEIGHTS DRAFT DRAFT.safetensors STEP CONVERSATION... : hits and time per draft by how far back the drafter may look, at places the agent wrote
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 16384); Draft d(e, v[3], v[4]); Reader r(e); const int step = atoi(v[5]); const int W[] = {6144}; constexpr int K = 1; FILE * o = fopen("evf.dat", "ab"), * oh = fopen("evf.s", "ab"); std::vector<float> fin; auto * flush = (uint8_t *) big_alloc((size_t) 160 << 20); memset(flush, 1, (size_t) 160 << 20);
    for (int a = 6; a < c; a++) { auto t = read_tokens((std::string(v[a]) + ".tok").c_str()), k = read_tokens((std::string(v[a]) + ".msk").c_str()); const int n = t.size(); d.hear(t.data(), n); std::vector<float> tap((size_t) n * Engine::TAPS * D); long first[K] = {}, all[K] = {}, places = 0; std::vector<double> ms[K]; int fed = 0;
        fin.resize((size_t) n * D); for (int i = 0; i < n; i += Reader::MOST) { const int m = std::min<int>(Reader::MOST, n - i); r.forward(&t[i], m, i, &tap[(size_t) i * Engine::TAPS * D]); memcpy(&fin[(size_t) i * D], r.xn, (size_t) m * D * 4); }
        for (int i = 4000; i + 8 < n; i++) { if (!k[i] || !k[i + 1] || i % step) continue; while (fed < i) { const int m = std::min(64, i - fed); d.feed(m, fed, fed, tap.data()); fed += m; }
            for (int w = 0; w < K; w++) { d.window = W[w]; int g[8]; float s[8]; const double t0 = Draft::now(); d.guess(t[i], i, 7, g, s); ms[w].push_back(1e3 * (Draft::now() - t0)); int q = 0; while (q < 7 && g[q] == t[i + 1 + q]) q++; first[w] += q > 0; { const int32_t h[4] = {atoi(v[a] + 1), i, W[w], q}; fwrite(h, 4, 4, o); fwrite(s, 4, 7, o); fwrite(g, 4, 7, o); fwrite(&SCORES, sizeof SCORES, 1, oh); } all[w] += q; } places++; }
        printf("%s, %d words, %ld places\n", v[a], n, places); for (int w = 0; w < K; w++) { std::sort(ms[w].begin(), ms[w].end()); printf("  newest %10d words: first right %.4f, in a row %.3f, %.2f ms\n", W[w], (double) first[w] / places, (double) all[w] / places, ms[w][places / 2]); } fflush(stdout); }
}
