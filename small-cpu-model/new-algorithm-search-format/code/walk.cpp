// walk : (1) latency of dependent reads: anywhere in 1 GB, 64 per 4 KB page, 4096 per 2 MB piece. (2) streams: plain, with the address of the page after next looked up early, and line orders that spread the page changes
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <string>
#include <thread>
#include <time.h>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
static char * big(size_t n) { char * p = (char *) mmap(nullptr, n + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (char *) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(p, n, MADV_HUGEPAGE); return p; }
constexpr size_t N = (size_t) 6 << 30, C = N / 4;
static uint64_t rnd(uint64_t & s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static double chase(const char * p, size_t group, uint64_t seed) {   // addresses computed from the value read, so each waits for the one before
    uint64_t s = seed | 1, z = 0; const size_t R = (size_t) 1 << 30, in = group / 64; const int K = 200000; const double a = now(); size_t base = 0; for (int i = 0; i < K; i++) { if (i % std::min<size_t>(in, 64) == 0 || group > R) base = rnd(s) % (R / group) * group; z += *(const volatile uint64_t *) (p + base + (rnd(s) + (z & 1)) % in * 64); } return (now() - a) / K * 1e9;
}
static uint64_t sink;
// orders of 64 KB blocks: 0 lines in a row. 1: a line from each of 16 pages in turn, all pages change together. 2: 16 pages in turn, page k starts k*4 lines later, so that one page changes every 64 lines
template <int KIND> static __m512i stream(const char * p, size_t n) {
    __m512i z = _mm512_setzero_si512();
    if constexpr (KIND == 0 || KIND == 3 || KIND == 4) for (size_t i = 0; i < n; i += 64) { _mm_prefetch(p + i + 4096, _MM_HINT_T1); if constexpr (KIND == 3) if (i % 4096 == 0) _mm_prefetch(p + i + 12288 + 64 * 32, _MM_HINT_T1); if constexpr (KIND == 4) if (i % 4096 == 0) _mm_prefetch(p + i + 32768 + 64 * 32, _MM_HINT_T1); z = _mm512_xor_si512(z, _mm512_load_si512(p + i)); }
    else { static thread_local std::vector<uint32_t> o; if (o.empty()) { o.resize(1024); for (int i = 0; i < 1024; i++) { const int page = i % 16, line = i / 16; o[i] = (page * 64 + (KIND == 2 ? (line + page * 4) % 64 : line)) * 64; } }
        for (size_t b = 0; b + 65536 <= n; b += 65536) for (int i = 0; i < 1024; i++) { const size_t q = i + 64 < 1024 ? b + o[i + 64] : b + 65536 + o[i + 64 - 1024]; _mm_prefetch(p + q, _MM_HINT_T1); z = _mm512_xor_si512(z, _mm512_load_si512(p + b + o[i])); } }
    return z;
}
int main() {
    char * p = big(N); std::vector<std::thread> t; for (int k = 0; k < 4; k++) t.emplace_back([=] { for (size_t i = C * k; i < C * (k + 1); i += 64) *(uint64_t *) (p + i) = i; }); for (auto & x : t) x.join(); t.clear();
    { FILE * f = fopen("/proc/meminfo", "r"); char l[200]; while (fgets(l, 200, f)) if (strstr(l, "AnonHuge")) fputs(l, stdout); fclose(f); }
    for (int r = 0; r < 3; r++) printf("dependent reads: anywhere %.0f ns, 64 per 4 KB page %.0f, 64 per 2 MB piece %.0f, 64 per 64 KB %.0f\n", chase(p, 64, 11 + r) , chase(p, 4096, 5 + r), chase(p, 2 << 20, 7 + r), chase(p, 65536, 9 + r));
    using F = __m512i (*)(const char *, size_t); const F f[] = {stream<0>, stream<3>, stream<4>, stream<1>, stream<2>}; const char * name[] = {"lines in a row", "same, page address looked up 3 pages ahead", "same, 8 pages ahead", "16 pages in turn, changing together", "16 pages in turn, changes spread out"};
    for (int T : {1, 4}) { std::vector<std::vector<double>> g(5); for (int r = 0; r < 9; r++) for (int w = 0; w < 5; w++) { const int k = (w + r) % 5; const size_t n = (size_t) 192 << 20, at = ((size_t) (r * 5 + w) * n) % (C - n - (1 << 20)); std::atomic<int> go{0}; std::vector<double> d(T); std::vector<std::thread> h;
            for (int i = 0; i < T; i++) h.emplace_back([&, i] { cpu_set_t s; CPU_ZERO(&s); CPU_SET(i, &s); sched_setaffinity(0, sizeof s, &s); go++; while (go < T) _mm_pause(); const double a = now(); const __m512i z = f[k](p + C * i + at, n); d[i] = now() - a; __atomic_fetch_add(&sink, _mm512_reduce_add_epi64(z), __ATOMIC_RELAXED); }); for (auto & x : h) x.join(); g[k].push_back(T * n / *std::max_element(d.begin(), d.end()) / 1e9); }
        for (int k = 0; k < 5; k++) { std::sort(g[k].begin(), g[k].end()); printf("%d cores, %-44s %.1f GB/s (worst %.1f, best %.1f)\n", T, name[k], g[k][4], g[k][0], g[k][8]); } }
}
