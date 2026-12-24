// colour : does a stream that avoids some line places of every page leave the lines there in the shared cache?
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <immintrin.h>
#include <thread>
#include <time.h>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
static char * big(size_t n) { char * p = (char *) mmap(nullptr, n + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (char *) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(p, n, MADV_HUGEPAGE); return p; }
static uint64_t sink;
// reads `bytes` using only the lines a..b-1 of every group of 2^g lines (g = 6: a page of 4 KB, 11: 128 KB)
static void part(const char * p, size_t bytes, int g, int a, int b) { __m512i z = _mm512_setzero_si512(); const size_t G = (size_t) 64 << g; const size_t groups = bytes / ((size_t) (b - a) * 64); for (size_t k = 0; k < groups; k++) for (int i = a; i < b; i++) { const int j = i + 32; const char * f = j < b ? p + k * G + (size_t) j * 64 : p + (k + 1) * G + (size_t) (a + (j - b)) * 64; _mm_prefetch(f, _MM_HINT_T1); z = _mm512_xor_si512(z, _mm512_load_si512(p + k * G + (size_t) i * 64)); } __atomic_fetch_add(&sink, _mm512_reduce_add_epi64(z), __ATOMIC_RELAXED); }
template <class F> static double all(F f) { std::atomic<int> go{0}; double d[4]; std::vector<std::thread> t; for (int i = 0; i < 4; i++) t.emplace_back([&, i] { cpu_set_t s; CPU_ZERO(&s); CPU_SET(i, &s); sched_setaffinity(0, sizeof s, &s); go++; while (go < 4) _mm_pause(); const double a = now(); f(i); d[i] = now() - a; }); for (auto & x : t) x.join(); return *std::max_element(d, d + 4); }
int main() {
    const size_t S = (size_t) 4 << 30, H = (size_t) 1 << 30; char * s = big(S), * h = big(H); all([&](int i) { for (size_t k = S / 4 * i; k < S / 4 * (i + 1); k += 64) s[k] = 1; for (size_t k = H / 4 * i; k < H / 4 * (i + 1); k += 64) h[k] = 1; });
    struct Way { const char * name; int g, a, b, c, d; }; const Way w[] = {{"no colours", 6, 0, 64, 0, 64}, {"page: stream lines 0-47, hot 48-63", 6, 0, 48, 48, 64}, {"page: stream lines 0-31, hot 32-63", 6, 0, 32, 32, 64}, {"128 KB: stream 0-1535, hot 1536-2047", 11, 0, 1536, 1536, 2048}, {"128 KB: stream 0-1023, hot 1024-2047", 11, 0, 1024, 1024, 2048}};
    for (size_t hot : {(size_t) 16 << 20, (size_t) 32 << 20, (size_t) 64 << 20}) for (auto & x : w) { std::vector<double> g0, g1; for (int r = 0; r < 5; r++) { auto rd = [&] { return all([&](int i) { part(h + H / 4 * i, hot / 4, x.g, x.c, x.d); }); }; rd(); rd(); const double a = rd(); all([&](int i) { part(s + S / 4 * i, (size_t) 300 << 20, x.g, x.a, x.b); }); const double b = rd(); g0.push_back(hot / a / 1e9); g1.push_back(hot / b / 1e9); }
        std::sort(g0.begin(), g0.end()); std::sort(g1.begin(), g1.end()); printf("hot %2zu MB, %-38s read again at once %5.1f GB/s, after a stream of 1.2 GB %5.1f\n", hot >> 20, x.name, g0[2], g1[2]); fflush(stdout); }
}
