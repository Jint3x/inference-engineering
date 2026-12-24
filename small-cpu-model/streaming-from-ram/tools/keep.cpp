// keep: a pass reads HOT MB that every word needs and COLD MB that change. Can the hot part stay in the shared cache?
#include <immintrin.h>
#include <sys/mman.h>
#include <pthread.h>
#include <time.h>
#include <atomic>
#include <thread>
#include <vector>
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <random>
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
static volatile uint64_t sink; static void pin(int t) { cpu_set_t c; CPU_ZERO(&c); CPU_SET(t, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); }
static std::atomic<int> at{0}; static void meet(int T) { const int g = at.load() / T; if (at.fetch_add(1) % T == T - 1) return; while (at.load() / T == g) _mm_pause(); }
static inline __m512i rd(const char * p, size_t n, int how) { __m512i a = _mm512_setzero_si512();
    for (size_t i = 0; i < n; i += 64) { if (how == 1) _mm_prefetch(p + i + 1536, _MM_HINT_NTA); else { _mm_prefetch(p + i + 12288, _MM_HINT_T1); _mm_prefetch(p + i + 1024, _MM_HINT_T0); } a = _mm512_xor_si512(a, _mm512_load_si512(p + i)); if (how == 2 && i >= 4096) _mm_clflushopt((void *) (p + i - 4096)); if (how == 3 && (i & 64) && i >= 4096) { _mm_clflushopt((void *) (p + i - 4096)); } }
    return a; }
int main() {
    const size_t N = (size_t) 6 << 30, M = 1 << 20; char * b = (char *) mmap(nullptr, N + 2 * M, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); b = (char *) (((uintptr_t) b + 2 * M - 1) & ~(uintptr_t) (2 * M - 1)); madvise(b, N, MADV_HUGEPAGE); { std::vector<std::thread> t; for (int k = 0; k < 4; k++) t.emplace_back([=] { memset(b + N / 4 * k, 1, N / 4); }); for (auto & x : t) x.join(); }
    const char * name[] = {"cold read normally", "cold read without entering the shared cache (NTA)", "cold lines thrown out after use (clflushopt)", "every second line thrown out"}; const int T = 4;
    for (int hot : {64, 128, 192}) for (int cold : {300, 1000}) { std::vector<double> H[4], C[4];
        std::vector<std::thread> th; std::vector<std::array<double, 2>> d(T); for (int t = 0; t < T; t++) th.emplace_back([&, t] { pin(t); std::mt19937_64 r(t + hot); __m512i a = _mm512_setzero_si512();
            for (int round = 0; round < 3; round++) for (int how = 0; how < 4; how++) for (int pass = 0; pass < 5; pass++) { meet(T); double s = now(); const size_t part = hot * M / T; a = _mm512_xor_si512(a, rd(b + part * t, part, 0)); meet(T); const double h = now() - s; s = now(); for (int k = 0; k < cold / T; k++) a = _mm512_xor_si512(a, rd(b + 256 * M + r() % ((N - 257 * M) / M) * M, M, how)); meet(T); const double c = now() - s; if (t == 0 && pass > 1) H[how].push_back(h), C[how].push_back(c); }
            sink += _mm512_reduce_add_epi64(a); }); for (auto & x : th) x.join();
        for (int how = 0; how < 4; how++) { auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }; const double h = med(H[how]), c = med(C[how]); printf("hot %3d MB, cold %4d MB, %-52s hot %5.1f GB/s, cold %5.1f GB/s, pass %5.2f ms\n", hot, cold, name[how], hot * 1.048576e6 / h / 1e9, cold / T * T * 1.048576e6 / c / 1e9, 1e3 * (h + c)); } }
}
