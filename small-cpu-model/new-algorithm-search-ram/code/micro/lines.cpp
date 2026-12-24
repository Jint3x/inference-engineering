// Is the latency of a single line a fixed property of its address? Random lines, several rounds, each round with cold caches. Also per core.
#include "common.h"
#include <x86intrin.h>
static double GHZ; static inline double line_ns(const char * p) { unsigned a; _mm_mfence(); _mm_lfence(); const uint64_t t = __rdtscp(&a); _mm_lfence(); (void) *(const volatile char *) p; _mm_lfence(); return (__rdtscp(&a) - t) / GHZ; }
int main() {
    init((size_t) 6 << 30); pin(1); { const uint64_t a = __rdtsc(); const double t = now(); while (now() - t < 0.05); GHZ = (__rdtsc() - a) / 0.05 / 1e9; }
    const int N = 60000, R = 8; std::vector<size_t> ad(N); uint64_t x = 42; for (auto & a : ad) { x = x * 6364136223846793005ull + 1442695040888963407ull; a = (x >> 20) % (SIZE / 64) * 64; } std::vector<std::vector<float>> v(R, std::vector<float>(N));
    for (int r = 0; r < R; r++) { pin(r % 4); par(4, [&](int t) { for (int i = N / 4 * t; i < N / 4 * (t + 1); i++) _mm_clflush(buf + ad[i]); }); pin(r % 4); usleep(1000); for (int i = 0; i < N; i++) { _mm_prefetch(buf + (ad[i] & ~(size_t) 4095) + ((ad[i] + 2048) & 4095), _MM_HINT_T0); _mm_mfence(); for (volatile int w = 0; w < 60; w++); v[r][i] = line_ns(buf + ad[i]); } }   // the page's translation is fetched first
    auto med = [&](int i, std::vector<int> rs) { std::vector<float> q; for (int r : rs) q.push_back(v[r][i]); std::sort(q.begin(), q.end()); return q[q.size() / 2]; };
    auto corr = [&](auto f, auto g) { double a = 0, b = 0, aa = 0, bb = 0, ab = 0; for (int i = 0; i < N; i++) { double p = std::min(300.f, f(i)), q = std::min(300.f, g(i)); a += p; b += q; aa += p * p; bb += q * q; ab += p * q; } return (ab - a * b / N) / std::sqrt((aa - a * a / N) * (bb - b * b / N)); };
    int h[30] = {}; for (int i = 0; i < N; i++) h[std::min(29, (int) v[0][i] / 10)]++; printf("one round, ns/10:"); for (int q : h) printf(" %d", q); printf("\n"); memset(h, 0, sizeof h); for (int i = 0; i < N; i++) h[std::min(29, (int) med(i, {0, 1, 2, 3, 4, 5, 6, 7}) / 10)]++; printf("median of 8, ns/10:"); for (int q : h) printf(" %d", q); printf("\n");
    printf("correlation between single rounds, same core %.2f, other core %.2f %.2f %.2f; medians of odd and even groups %.2f\n", corr([&](int i) { return v[0][i]; }, [&](int i) { return v[4][i]; }), corr([&](int i) { return v[0][i]; }, [&](int i) { return v[1][i]; }), corr([&](int i) { return v[0][i]; }, [&](int i) { return v[2][i]; }), corr([&](int i) { return v[0][i]; }, [&](int i) { return v[3][i]; }), corr([&](int i) { return med(i, {0, 1, 2}); }, [&](int i) { return med(i, {4, 5, 6}); }));
    FILE * f = fopen("lines.txt", "w"); for (int i = 0; i < N; i++) { fprintf(f, "%zu", ad[i]); for (int r = 0; r < R; r++) fprintf(f, " %.0f", v[r][i]); fprintf(f, "\n"); } fclose(f);
}
