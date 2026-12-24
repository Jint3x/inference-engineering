// Can a core compute from its L2 at full speed while lines from RAM come in? Loads from 512 KB in the L2, and prefetches of cold lines at a fixed pace.
#include "common.h"
#include <x86intrin.h>
int main() {
    init((size_t) 4 << 30); double GHZ; { const uint64_t a = __rdtsc(); const double t = now(); while (now() - t < 0.05); GHZ = (__rdtsc() - a) / 0.05 / 1e9; } printf("tsc %.2f GHz\n", GHZ);
    for (int T : {1, 4}) for (double rate : {0., 4., 8., 10., 12., 13., 14., 15., 16., 17., 18., 20., 30.}) { double lo[4], fa[4], wait[4]; std::atomic<int> r{0};
        par(T, [&](int c) { const char * p = buf + ((size_t) 1 << 30) * c; char * hot = (char *) aligned_alloc(2 << 20, 2 << 20); madvise(hot, 2 << 20, MADV_HUGEPAGE); memset(hot, 1, 512 << 10); size_t far = 0, near = 0; r++; while (r < T); __m512i s = _mm512_setzero_si512(); const double per = rate ? 64 / rate * GHZ : 0; const uint64_t t0 = __rdtsc(); uint64_t t = t0, blocked = 0; size_t loads = 0; const uint64_t end = t0 + (uint64_t) (0.12 * GHZ * 1e9);
            while (t < end) { for (int k = 0; k < 64; k += 8) { const char * h = hot + near; for (int j = 0; j < 8; j++) s = _mm512_add_epi8(s, _mm512_load_si512(h + j * 64)); near = (near + 512) & ((512 << 10) - 1); } t = __rdtsc(); if (rate) { const size_t due = (t - t0) / per; int n = 0; while (far < due && n < 32) { _mm_prefetch(p + (far * 64) % ((size_t) 1 << 30), _MM_HINT_T1); far++; n++; } } loads += 64; } lo[c] = loads * 64.;
            sink += _mm512_reduce_add_epi64(s); const double el = (t - t0) / GHZ; lo[c] /= el; fa[c] = far * 64 / el; wait[c] = blocked / GHZ / el; });
        printf("%d cores, pace %4.0f GB/s: got %5.1f from RAM and %6.1f from L2 per core\n", T, rate, fa[0], lo[0]); fflush(stdout); }
}
