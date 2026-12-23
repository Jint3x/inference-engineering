// How much better than independent levels is a code where each value looks at a sliding window of L bits, K new bits per value?
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
static double run(const std::vector<float> & x, int K, int L, std::vector<float> & T, std::vector<double> * num, std::vector<double> * den) {
    const int S = 1 << (L - K), B = 1 << K, n = x.size(), m = S - 1; std::vector<float> c(S, 0), d(S); std::vector<int16_t> from((size_t) n * S);   // window = older bits * 2^K + new bits
    for (int i = 0; i < n; i++) { std::fill(d.begin(), d.end(), 1e30f); int16_t * f = &from[(size_t) i * S];
        for (int s = 0; s < S; s++) for (int b = 0; b < B; b++) { const int w = s * B + b, t = w & m; const float e = c[s] + (x[i] - T[w]) * (x[i] - T[w]); if (e < d[t]) { d[t] = e; f[t] = w; } }
        const float lo = *std::min_element(d.begin(), d.end()); (void) lo; std::swap(c, d); if (i % 256 == 255) { float z = *std::min_element(c.begin(), c.end()); for (auto & q : c) q -= z; } }
    int t = std::min_element(c.begin(), c.end()) - c.begin(); double err = 0;
    for (int i = n - 1; i >= 0; i--) { const int w = from[(size_t) i * S + t]; err += (x[i] - T[w]) * (x[i] - T[w]); if (num) { (*num)[w] += x[i]; (*den)[w]++; } t = w >> K; }
    return err / n;
}
int main(int c, char ** v) {
    const int K = atoi(v[1]), L = atoi(v[2]), tries = atoi(v[3]), n = 6000; std::mt19937 g(1); std::normal_distribution<float> N; std::vector<float> x(n), y(100000); for (auto & a : x) a = N(g); for (auto & a : y) a = N(g);
    double best = 1e9; std::vector<float> bt;
    for (int t = 0; t < tries; t++) { std::vector<float> T(1 << L); const int S = 1 << (L - K), B = 1 << K; std::vector<int> p(S); 
        for (int s = 0; s < S; s++) p[s] = s; if (t) std::shuffle(p.begin(), p.end(), g);
        for (int s = 0; s < S; s++) for (int b = 0; b < B; b++) { int bb = b; if (t % 3 == 1) bb = ((b & 1) << (K - 1)) | (b >> 1); if (t % 3 == 2) { bb = 0; for (int k = 0; k < K; k++) bb |= ((b >> k) & 1) << (K - 1 - k); }
            const double u = (bb * S + p[s] + 0.5) / (S * B); double z = std::sqrt(2) * 1.25; double lo = -5, hi = 5; for (int k = 0; k < 40; k++) { double m = (lo + hi) / 2; (0.5 * std::erfc(-m / std::sqrt(2)) < u ? lo : hi) = m; } T[s * B + b] = lo * z / 1.25 * 1.0; }
        double e = 0; for (int it = 0; it < 25; it++) { std::vector<double> a(1 << L, 0), d(1 << L, 0); e = run(x, K, L, T, &a, &d); for (int i = 0; i < 1 << L; i++) if (d[i] > 0) T[i] = a[i] / d[i]; }
        if (e < best) { best = e; bt = T; } }
    printf("{"); for (float q : bt) printf("%.4g,", q); printf("}\n"); const double e = run(y, K, L, bt, nullptr, nullptr); printf("%d new bits, window %d: error %.5f (%.2f dB), limit %.2f dB\n", K, L, e, -10 * std::log10(e), 6.0206 * K);
}
