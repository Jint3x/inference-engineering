// l3: read speed by working set (is there usable shared cache?) and single-core speed by kind of fetch
#include <immintrin.h>
#include <sys/mman.h>
#include <pthread.h>
#include <unistd.h>
#include <time.h>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <random>
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
static volatile uint64_t sink; static void pin(int t) { cpu_set_t c; CPU_ZERO(&c); CPU_SET(t, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); }
template <int H> static inline void pf(const char * p) { if constexpr (H == 0) _mm_prefetch(p, _MM_HINT_T0); if constexpr (H == 1) _mm_prefetch(p, _MM_HINT_T1); if constexpr (H == 2) _mm_prefetch(p, _MM_HINT_T2); if constexpr (H == 3) _m_prefetchw((void *) p); }
int main() {
    const size_t N = (size_t) 4 << 30; char * b = (char *) mmap(nullptr, N + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); b = (char *) (((uintptr_t) b + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(b, N, MADV_HUGEPAGE); { std::vector<std::thread> t; for (int k = 0; k < 4; k++) t.emplace_back([=] { memset(b + N / 4 * k, 1, N / 4); }); for (auto & x : t) x.join(); }
    for (int T : {1, 4}) for (size_t mb : {1, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 768, 2048}) { std::vector<double> r; for (int k = 0; k < 3; k++) { std::atomic<int> ready{0}; std::vector<std::thread> th; std::vector<double> d(T); const size_t part = (mb << 20) / T; const int rep = std::max<size_t>(2, ((size_t) (T == 1 ? 1 : 2) << 30) / (mb << 20));
        for (int t = 0; t < T; t++) th.emplace_back([&, t] { pin(t); const char * p = b + part * t; __m512i a = _mm512_setzero_si512(); auto go = [&](int n) { for (int q = 0; q < n; q++) for (size_t i = 0; i < part; i += 64) { _mm_prefetch(p + i + 12288, _MM_HINT_T1); _mm_prefetch(p + i + 1024, _MM_HINT_T0); a = _mm512_xor_si512(a, _mm512_load_si512(p + i)); } }; go(1); ready++; while (ready < T) _mm_pause(); const double s = now(); go(rep); d[t] = now() - s; sink += _mm512_reduce_add_epi64(a); });
        for (auto & x : th) x.join(); r.push_back((double) (mb << 20) * rep / *std::max_element(d.begin(), d.end()) / 1e9); } std::sort(r.begin(), r.end()); printf("%d threads, %5zu MB again and again: %6.1f GB/s\n", T, mb, r[1]); fflush(stdout); }
    // one core, cold memory: how many lines can be on the way
    pin(0); std::mt19937_64 rnd(3); auto cold = [&](auto f) { __m512i a = _mm512_setzero_si512(); const double s = now(); size_t n = 0; while (now() - s < 0.05) { const char * p = b + rnd() % (N >> 20) * (1 << 20); a = _mm512_xor_si512(a, f(p)); n += 1 << 20; } sink += _mm512_reduce_add_epi64(a); return n / (now() - s) / 1e9; };
    std::vector<std::vector<double>> r(12); const char * name[12] = {"loads only", "T1 6 KB", "T1 12 KB", "T1 24 KB", "T2 12 KB", "write hint 12 KB", "T1 12 KB in bursts of 16", "T1 12 KB in bursts of 48", "T1, four places in 4 pages at once", "T1 random order over 16 KB (no hardware fetching)", "T0 only, 3 KB", "T1 12 KB, one load per line pair skipped (fetch only)"};
    for (int k = 0; k < 11; k++) for (int v = 0; v < 12; v++) r[v].push_back(cold([&](const char * p) { __m512i a = _mm512_setzero_si512(); const size_t E = 1 << 20;
        #define LD(q) a = _mm512_xor_si512(a, _mm512_load_si512(q))
        if (v == 0) for (size_t i = 0; i < E; i += 64) LD(p + i);
        if (v == 1) for (size_t i = 0; i < E; i += 64) { pf<1>(p + i + 6144); LD(p + i); }
        if (v == 2) for (size_t i = 0; i < E; i += 64) { pf<1>(p + i + 12288); LD(p + i); }
        if (v == 3) for (size_t i = 0; i < E; i += 64) { pf<1>(p + i + 24576); LD(p + i); }
        if (v == 4) for (size_t i = 0; i < E; i += 64) { pf<2>(p + i + 12288); LD(p + i); }
        if (v == 5) for (size_t i = 0; i < E; i += 64) { pf<3>(p + i + 12288); LD(p + i); }
        if (v == 6) for (size_t i = 0; i < E; i += 1024) { for (int j = 0; j < 1024; j += 64) pf<1>(p + i + j + 12288); for (int j = 0; j < 1024; j += 64) LD(p + i + j); }
        if (v == 7) for (size_t i = 0; i < E; i += 4096) { for (int j = 0; j < 4096; j += 64) pf<1>(p + i + j + 12288); for (int j = 0; j < 4096; j += 64) LD(p + i + j); }
        if (v == 8) for (size_t i = 0; i < E / 4; i += 64) for (int s = 0; s < 4; s++) { pf<1>(p + s * E / 4 + i + 3072); LD(p + s * E / 4 + i); }
        if (v == 9) for (size_t i = 0; i < E; i += 16384) for (int j = 0; j < 256; j++) { const size_t o = (j * 173 % 256) * 64; pf<1>(p + i + 16384 + o); LD(p + i + o); }
        if (v == 10) for (size_t i = 0; i < E; i += 64) { pf<0>(p + i + 3072); LD(p + i); }
        if (v == 11) for (size_t i = 0; i < E; i += 64) pf<1>(p + i);
        return a; }));
    for (int v = 0; v < 12; v++) { std::sort(r[v].begin(), r[v].end()); printf("one core, cold, %-52s %5.1f GB/s (best %.1f)\n", name[v], r[v][5], r[v][10]); }
}
