// Does the hardware fetch further lines of a page by itself after a few touches, to where, and does that go beyond the core's own limit?
// Touch the first K lines of every page (spaced by STEP lines), WAY pages at the same time, then look where the other lines are.
#include "common.h"
#include <x86intrin.h>
static double GHZ; static double line_ns(const char * p) { unsigned a; _mm_mfence(); _mm_lfence(); const uint64_t t = __rdtscp(&a); _mm_lfence(); (void) *(const volatile char *) p; _mm_lfence(); return (__rdtscp(&a) - t) / GHZ; }
int main() {
    init((size_t) 4 << 30); pin(1); { const uint64_t a = __rdtsc(); const double t = now(); while (now() - t < 0.05); GHZ = (__rdtsc() - a) / 0.05 / 1e9; } size_t at = 0;
    for (int K : {1, 2, 3, 4, 8, 16, 32, 64}) for (int step : {1, 2}) { if (K * step > 64) continue; const size_t R = 384 << 10; long l2 = 0, l3 = 0, far = 0; double t = 0; size_t got = 0; std::vector<int> where(64);
        for (int r = 0; r < 60; r++) { const char * p = buf + at; at = (at + (8 << 20)) % (SIZE - (8 << 20)); for (size_t i = 0; i < R; i += 4096) (void) *(const volatile char *) (p + i + 63 * 64 * (K * step < 60)); _mm_mfence(); usleep(5);
            const double a = now(); for (size_t i = 0; i < R; i += 4096) for (int k = 0; k < K; k++) _mm_prefetch(p + i + k * step * 64, _MM_HINT_T0); for (int k = 0; k < K; k++) (void) *(const volatile char *) (p + R - 4096 + k * step * 64); _mm_mfence(); t += now() - a; got += R / 4096 * K; usleep(3);
            uint64_t x = r * 7919 + 1; for (int s = 0; s < 40; s++) { x = x * 6364136223846793005ull + 1442695040888963407ull; const int ln = (x >> 40) % 63; const size_t pg = (x >> 20) % (R / 4096); const bool touched = ln % step == 0 && ln / step < K; if (touched) continue; const double n = line_ns(p + pg * 4096 + ln * 64); if (n < 45) { l2++; where[ln]++; } else if (n < 105) l3++; else far++; } }
        const double all = std::max(1L, l2 + l3 + far); printf("%2d lines touched, step %d: %5.1f GB/s touched; untouched lines found near %4.1f %%, in the L3 %4.1f %%, still in RAM %4.1f %%\n", K, step, got * 64 / t / 1e9, 100 * l2 / all, 100 * l3 / all, 100 * far / all); }
    // latency marks
    int h[25] = {}; for (int k = 0; k < 3000; k++) h[std::min(24, (int) (line_ns(buf + ((size_t) k * 5 * 4096 + 64 * (k * 7 % 64) + ((size_t) 3 << 30)) % SIZE) / 10))]++; printf("cold lines ns/10:"); for (int x : h) printf(" %d", x); printf("\n");
}
