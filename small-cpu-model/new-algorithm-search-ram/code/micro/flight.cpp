// Which instructions get more lines under way per core than 30 to 40? Issue rate of prefetches over cold memory, and where the lines are afterwards.
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void pin(int t) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(t, &s); sched_setaffinity(0, sizeof s, &s); }
static char * buf; static const size_t SIZE = (size_t) 6 << 30; static size_t cursor = 0;
static inline void lat_fence() { _mm_mfence(); _mm_lfence(); }
template <int K> static inline void pf(const char * p) {
    if constexpr (K == 0) _mm_prefetch(p, _MM_HINT_T0); if constexpr (K == 1) _mm_prefetch(p, _MM_HINT_T1); if constexpr (K == 2) _mm_prefetch(p, _MM_HINT_T2);
    if constexpr (K == 3) _mm_prefetch(p, _MM_HINT_NTA); if constexpr (K == 4) __builtin_prefetch(p, 1, 3); if constexpr (K == 5) asm volatile("prefetchwt1 %0"::"m"(*p)); if constexpr (K == 6) asm volatile("movdqa %0,%%xmm0"::"m"(*p):"xmm0");
}
static const char * NAME[] = {"t0", "t1", "t2", "nta", "w", "wt1", "load"};
static uint32_t perm[64];
// one line of every line in the region, in an order that the hardware prefetchers cannot follow (scrambled within 4 KB)
template <int K> static double issue(const char * p, size_t n) { const double a = now(); for (size_t i = 0; i < n; i += 4096) for (int k = 0; k < 64; k++) pf<K>(p + i + perm[k] * 64); const double b = now(); return b - a; }
static double chase_time(const char * p, size_t n) {   // mean ns of a dependent load, over a sample of lines in random order
    uint64_t x = 88172645463325252ull, s = 0; const size_t L = n / 64; const int N = 4000; const double a = now(); for (int i = 0; i < N; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; s += *(const volatile char *) (p + ((x + (s & 1)) % L) * 64); lat_fence(); } const double b = now(); return (b - a) / N * 1e9; }
template <int K> static void one(size_t R) {
    double t = 0, w = 0, c = 0, c0 = 0; const int rounds = 24; for (int r = 0; r < rounds; r++) { const char * p = buf + cursor; cursor = (cursor + R + (2 << 20)) % (SIZE - (64 << 20)); cursor &= ~(size_t) 4095; const double a = now(); issue<K>(p, R); const double b = now(); lat_fence(); const double d = now(); usleep(50); t += b - a; w += d - a; c += chase_time(p, R); }
    printf("%-5s region %5zu KB: issue %5.1f GB/s, with fence %5.1f GB/s, later load %5.1f ns\n", NAME[K], R >> 10, rounds * R / t / 1e9, rounds * R / w / 1e9, c / rounds);
}
int main(int argc, char ** v) {
    pin(1); buf = (char *) mmap(nullptr, SIZE + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); buf = (char *) (((uintptr_t) buf + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(buf, SIZE, MADV_HUGEPAGE);
    std::vector<std::thread> th; for (int t = 0; t < 4; t++) th.emplace_back([=] { for (size_t i = SIZE / 4 * t; i < SIZE / 4 * (t + 1); i += 64) *(uint64_t *) (buf + i) = i; }); for (auto & x : th) x.join();
    for (int i = 0; i < 64; i++) perm[i] = (i * 37 + 11) % 64;
    for (int rep = 0; rep < 2; rep++) for (size_t R : {(size_t) 1 << 20, (size_t) 16 << 20}) { one<0>(R); one<1>(R); one<2>(R); one<3>(R); one<4>(R); one<5>(R); one<6>(R); }
}
