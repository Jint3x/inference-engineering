// memory_read: reading speed of 4 threads with different ways to fetch ahead, in turns
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
struct W { const char * name; int t0, t1, t2, nta, streams; };
int main() {
    const size_t N = (size_t) 3 << 30; char * m = (char *) mmap(nullptr, N + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); m = (char *) (((uintptr_t) m + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(m, N, MADV_HUGEPAGE); { std::vector<std::thread> th; for (int t = 0; t < 4; t++) th.emplace_back([=] { memset(m + N / 4 * t, t + 1, N / 4); }); for (auto & x : th) x.join(); }
    const std::vector<W> S = {{"T1 12K, T0 1K", 1024, 12288, 0, 0, 1}, {"T1 12K, T0 4K", 4096, 12288, 0, 0, 1}, {"T1 64K, T0 1K", 1024, 65536, 0, 0, 1}, {"T1 12K, T0 1K, T2 24K", 1024, 12288, 24576, 0, 1}, {"T2 48K", 1024, 12288, 49152, 0, 1}, {"T2 64K", 1024, 12288, 65536, 0, 1}, {"T2 96K", 1024, 12288, 98304, 0, 1}, {"T2 128K", 1024, 12288, 131072, 0, 1}, {"T2 64K, T1 24K", 1024, 24576, 65536, 0, 1}, {"T2 64K, T1 6K", 1024, 6144, 65536, 0, 1}, {"2 streams T2 64K", 1024, 12288, 65536, 0, 2}, {"T1 12K, T0 1K, again", 1024, 12288, 0, 0, 1}};
    const size_t piece = (size_t) 32 << 20; std::vector<std::vector<double>> r(S.size()); size_t off = 0; volatile int sink = 0;
    for (int q = 0; q < 24; q++) for (size_t k0 = 0; k0 < S.size(); k0++) { const size_t k = (k0 + q * 5) % S.size(); const W s = S[k]; std::atomic<int> go{0}; std::vector<std::thread> th; std::vector<double> tm(4);
        for (int t = 0; t < 4; t++) th.emplace_back([&, t] { const char * p = m + (off + piece * t) % N; go++; while (go < 4) _mm_pause(); const double a = now(); __m512i z = _mm512_setzero_si512(); const size_t len = piece / s.streams;
            for (size_t i = 0; i < len; i += 64) for (int j = 0; j < s.streams; j++) { const char * o = p + len * j + i; if (s.t0) _mm_prefetch(o + s.t0, _MM_HINT_T0); if (s.t1) _mm_prefetch(o + s.t1, _MM_HINT_T1); if (s.t2) _mm_prefetch(o + s.t2, _MM_HINT_T2); if (s.nta) _mm_prefetch(o + s.nta, _MM_HINT_NTA); z = _mm512_xor_si512(z, _mm512_load_si512(o)); }
            tm[t] = now() - a; sink = sink + _mm512_reduce_add_epi32(z); });
        for (auto & x : th) x.join(); double worst = 0; for (double x : tm) worst += x / 4; r[k].push_back(4 * piece / worst / 1e9); off = (off + 4 * piece) % N; }
    for (size_t k = 0; k < S.size(); k++) { std::sort(r[k].begin(), r[k].end()); printf("%-28s %5.1f GB/s (best quarter %.1f)\n", S[k].name, r[k][12], r[k][18]); }
}
