// Path search: is the reported error right, is it the best path when columns don't interact, and how large is the error on normal numbers?
#include "../src/gptq.h"
#include <random>
#include <cstdio>
int main() {
    std::mt19937 g(3); std::normal_distribution<float> N; const int rows = 1024, cols = 512; std::vector<float> w((size_t) rows * cols); for (auto & x : w) x = N(g);
    std::vector<float> Lc((size_t) cols * cols, 0.f), d(w.size()), d2(w.size()); for (int i = 0; i < cols; i++) Lc[(size_t) i * cols + i] = 1;
    for (int b : {2, 3, 4}) {
        QMat q; q.rows = rows; q.cols = cols; q.bits.assign(cols / G, b); q.levels[b] = fit_levels(w.data(), rows, cols, b, false); double t0 = omp_get_wtime(), e = gptq(w.data(), Lc.data(), q, d.data()), t1 = omp_get_wtime(), s = 0, z = 0, m = 0, df = 0; dequantize(q, d2.data());
        for (size_t i = 0; i < w.size(); i++) { s += (w[i] - d[i]) * (w[i] - d[i]); z += w[i] * w[i]; m += w[i] - d[i]; df = std::max(df, (double) std::fabs(d[i] - d2[i])); }
        printf("%d bits: error %.5f (%.2f dB), reported %.5f, mean error %.5f, spread %.4f, packed differs by %.1g, %.2f s\n", b, s / z, -10 * log10(s / z), e, m / w.size(), q.levels[b].spread, df, t1 - t0);
        Trellis t(q.levels[b]); float I[G * G] = {}; for (int i = 0; i < G; i++) I[i * G + i] = 1; double a = 0, c = 0; for (int n = 0; n < 50; n++) { float x[G], sc[16], er[16]; uint8_t o[16][G]; for (auto & y : x) y = N(g) * 40; for (auto & y : sc) y = 1; t.many(x, I, sc, 4, er, o); a += er[0];
            std::vector<double> k(t.S, 1e30); k[0] = 0; for (int r = G - 1; r >= 0; r--) { std::vector<double> l(t.S, 1e30); for (int u = 0; u < 64; u++) l[u & (t.S - 1)] = std::min(l[u & (t.S - 1)], k[u >> b] + (x[r] - t.T[u]) * (x[r] - t.T[u])); k = l; } c += *std::min_element(k.begin(), k.end()); }
        printf("   path error %.1f, best possible %.1f\n", a / 50, c / 50);
    }
}
