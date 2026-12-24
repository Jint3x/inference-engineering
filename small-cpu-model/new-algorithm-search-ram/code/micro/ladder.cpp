// Latency (dependent loads) and bandwidth by region size, 1 core and 4 cores
#include "common.h"
int main() {
    init((size_t) 6 << 30); std::vector<uint32_t> next;
    for (size_t R : {(size_t) 1 << 20, (size_t) 4 << 20, (size_t) 16 << 20, (size_t) 32 << 20, (size_t) 64 << 20, (size_t) 128 << 20, (size_t) 200 << 20, (size_t) 300 << 20, (size_t) 400 << 20, (size_t) 600 << 20, (size_t) 2 << 30}) {
        // latency: visit lines in a scrambled order held in the lines themselves, one line per 4 KB page step to stay inside huge pages
        const size_t L = R / 64; uint64_t a = 0; size_t step = (L / 2 + 12345) | 1; while (gcd(step, L) != 1) step += 2;
        for (size_t i = 0, p = 0; i < L; i++) { size_t q = (p + step) % L; *(uint64_t *) (buf + p * 64) = q * 64; p = q; }   // stride of about half the region: no prefetcher follows it
        const size_t N = std::min<size_t>(L, 3000000); uint64_t p = 0; for (size_t i = 0; i < std::min<size_t>(L, 20000000); i++) p = *(uint64_t *) (buf + p); double t = now(); for (size_t i = 0; i < N; i++) p = *(uint64_t *) (buf + p); t = now() - t; sink += p;
        double bw[2]; int k = 0; for (int T : {1, 4}) { double best = 0; const int reps = R < (64u << 20) ? 40 : 5; std::atomic<int> ready{0}; std::vector<double> el(T); par(T, [&](int c) { const char * q = buf + R / T * c; size_t n = R / T / 4096 * 4096; for (int w = 0; w < 2; w++) sink += read_all(q, n); ready++; while (ready < T); double a = now(); for (int r = 0; r < reps; r++) sink += read_all(q, n); el[c] = now() - a; }); double m = 0; for (double x : el) m = std::max(m, x); bw[k++] = (double) R * reps / m / 1e9; }
        printf("%5zu MB: latency %6.1f ns, read %6.1f GB/s with 1 core, %6.1f with 4\n", R >> 20, t / N * 1e9, bw[0], bw[1]); fflush(stdout);
    }
}
