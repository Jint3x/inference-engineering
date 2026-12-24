// flush: a pass reads HOT MB that are the same every time and COLD MB that are always new. Does throwing out used cold lines keep the hot ones in the shared cache?
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <immintrin.h>
#include <thread>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static char * big(size_t n) { char * p = (char *) mmap(nullptr, n + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (char *) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(p, n, MADV_HUGEPAGE); return p; }
static void pin(int t) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(t, &s); sched_setaffinity(0, sizeof s, &s); }
static std::atomic<uint64_t> sink;
template <int HOW> __attribute__((target("clflushopt,cldemote"))) static void scan(const char * p, size_t n) { __m512i s = _mm512_setzero_si512(); for (size_t i = 0; i < n; i += 64) { _mm_prefetch(p + i + 2048, _MM_HINT_T0); s = _mm512_add_epi64(s, _mm512_load_si512(p + i)); if (HOW == 1) _mm_clflushopt((void *) (p + i - 1024)); if (HOW == 2) _cldemote((void *) (p + i - 1024)); } sink += _mm512_reduce_add_epi64(s); }
int main() {
    const size_t C = (size_t) 6 << 30, cold = 768u << 20; char * ram = big(C), * hot = big(256 << 20); { std::vector<std::thread> th; for (int t = 0; t < 4; t++) th.emplace_back([&, t] { pin(t); memset(ram + C / 4 * t, t + 1, C / 4); memset(hot + (64u << 20) * t, 1, 64 << 20); }); for (auto & x : th) x.join(); }
    for (size_t H : {64, 128, 192}) { std::vector<double> h[3], k[3]; size_t at = 0;
        for (int r = 0; r < 5; r++) for (int how = 0; how < 3; how++) for (int pass = 0; pass < 4; pass++) { double th_[4], tc[4]; std::atomic<int> ready{0}, half{0}; std::vector<std::thread> th; const size_t o = at; at = (at + cold / 4) % (C / 4 - cold / 4);
            for (int t = 0; t < 4; t++) th.emplace_back([&, t] { pin(t); ready++; while (ready < 4) _mm_pause(); double a = now(); scan<0>(hot + (H << 20) / 4 * t, (H << 20) / 4); th_[t] = now() - a; half++; while (half < 4) _mm_pause(); a = now(); const char * p = ram + C / 4 * t + 4096 + (o & ~(size_t) 4095); if (how == 0) scan<0>(p, cold / 4); else if (how == 1) scan<1>(p, cold / 4); else scan<2>(p, cold / 4); tc[t] = now() - a; });
            for (auto & x : th) x.join(); if (pass) { h[how].push_back((H << 20) / *std::max_element(th_, th_ + 4) / 1e9); k[how].push_back(cold / *std::max_element(tc, tc + 4) / 1e9); } }
        const char * nm[3] = {"as usual", "flush used lines", "demote used lines"}; for (int i = 0; i < 3; i++) { std::sort(h[i].begin(), h[i].end()); std::sort(k[i].begin(), k[i].end()); printf("hot %3zu MB, %-18s hot part %5.1f GB/s, cold part %5.1f GB/s, pass of hot + %zu MB: %.2f ms\n", H, nm[i], h[i][h[i].size() / 2], k[i][k[i].size() / 2], cold >> 20, (H << 20) / h[i][h[i].size() / 2] / 1e6 + cold / k[i][k[i].size() / 2] / 1e6); } fflush(stdout); }
}
