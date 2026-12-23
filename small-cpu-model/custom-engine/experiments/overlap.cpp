// How well do reading and multiplying overlap? Expert-shaped blocks (column groups of 128 strips, 4 bits) from 4 GB of memory,
// each variant in turn so that all see the same moments. Prints the median GB/s of all 4 cores together.
#include "../src/kernels.h"
#include <cstdio>
#include <ctime>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <atomic>
#include <sched.h>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
constexpr int B = 4, S = 128; constexpr size_t CB = S * 16 + S * 64 * B;   // 34816 bytes per column group
typedef void (*Fn)(const uint8_t * p, size_t n, __m512i lut, const GroupX * x, float * const * y, int dist);
template <int HINT> inline __attribute__((always_inline)) void pf(const uint8_t * p, int d) { if constexpr (HINT >= 0) for (int i = 0; i < B; i++) _mm_prefetch((const char *) p + d + 64 * i, (_mm_hint) HINT); }
static std::atomic<long> sink;
template <int HINT> void raw(const uint8_t * p, size_t n, __m512i, const GroupX *, float * const *, int d) { __m512i a = _mm512_setzero_si512(); for (size_t i = 0; i < n * CB; i += 256) { pf<HINT>(p + i, d); for (int k = 0; k < 256; k += 64) a = _mm512_add_epi32(a, _mm512_load_si512(p + i + k)); } sink += _mm512_reduce_add_epi32(a); }
template <int M> inline __attribute__((always_inline)) void unit(const uint8_t * sc, const uint8_t * p, __m512i lut, const Spread<B> & sq, const Inputs<M> & in, float * const * y, int s) {
    __m512i w[8]; unpack8<B>(p, lut, sq, w); __m512 a[M]; for (int m = 0; m < M; m++) a[m] = _mm512_load_ps(y[m] + 16 * s); group_mul<M>(w, in, 0, scale_values(_mm_load_si128((const __m128i *) (sc + 16 * s))), a); for (int m = 0; m < M; m++) _mm512_store_ps(y[m] + 16 * s, a[m]);
}
template <int M, int HINT, int WAYS> void mul(const uint8_t * p, size_t n, __m512i lut, const GroupX * x, float * const * y, int d) {
    const Spread<B> sq; Inputs<M> in[WAYS]; float f[M]; for (int w = 0; w < WAYS; w++) for (int m = 0; m < M; m++) { f[m] = x[m].scale; in[w].q[m] = (const int32_t *) x[m].q + w, in[w].scale[m] = &f[m], in[w].off[m] = &x[m].off; }
    for (size_t g = 0; g + WAYS <= n; g += WAYS) for (int s = 0; s < S; s++) for (int w = 0; w < WAYS; w++) { const uint8_t * sc = p + (g + w) * CB, * q = sc + S * 16 + (size_t) s * 64 * B; pf<HINT>(q, d); unit<M>(sc, q, lut, sq, in[w], y, s); }
}
// Fetch a whole stretch of the future at once, then work through one that has arrived
template <int M, int HINT, int BURST> void burst(const uint8_t * p, size_t n, __m512i lut, const GroupX * x, float * const * y, int d) {
    const Spread<B> sq; Inputs<M> in; float f[M]; for (int m = 0; m < M; m++) { f[m] = x[m].scale; in.q[m] = (const int32_t *) x[m].q, in.scale[m] = &f[m], in.off[m] = &x[m].off; }
    for (size_t g = 0; g < n; g++) for (int s = 0; s < S; s++) { const uint8_t * sc = p + g * CB, * q = sc + S * 16 + (size_t) s * 64 * B; if (s % (BURST / 256) == 0) for (int i = 0; i < BURST; i += 64) _mm_prefetch((const char *) q + d + i, (_mm_hint) HINT); unit<M>(sc, q, lut, sq, in, y, s); }
}
int main(int c, char ** v) {
    const size_t N = (size_t) 4 << 30; auto * b = (uint8_t *) mmap(0, N + (4 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); b = (uint8_t *) (((size_t) b + (2 << 20) - 1) & ~(size_t) ((2 << 20) - 1)); madvise(b, N, MADV_HUGEPAGE);
    { std::vector<std::thread> t; for (int i = 0; i < 4; i++) t.emplace_back([&, i] { for (size_t k = N / 4 * i; k < N / 4 * (i + 1); k += 8) *(uint64_t *) (b + k) = k * 0x9E3779B97F4A7C15ull; }); for (auto & x : t) x.join(); }
    struct V { const char * name; Fn f; int d; }; std::vector<V> vs = {
        {"read, near", raw<_MM_HINT_T0>, 1024}, {"read, far T2", raw<_MM_HINT_T2>, 4096}, {"read, no hint", raw<-1>, 0},
        {"1 input T0 2K", mul<1, _MM_HINT_T0, 1>, 2048}, {"1 input none", mul<1, -1, 1>, 0}, {"1 input T0 512", mul<1, _MM_HINT_T0, 1>, 512}, {"1 input T1 2K", mul<1, _MM_HINT_T1, 1>, 2048}, {"1 input T1 4K", mul<1, _MM_HINT_T1, 1>, 4096}, {"1 input T2 4K", mul<1, _MM_HINT_T2, 1>, 4096}, {"1 input NTA 2K", mul<1, _MM_HINT_NTA, 1>, 2048},
        {"2 streams T0 1K", mul<1, _MM_HINT_T0, 2>, 1024}, {"2 streams none", mul<1, -1, 2>, 0}, {"4 streams T0 1K", mul<1, _MM_HINT_T0, 4>, 1024}, {"4 streams none", mul<1, -1, 4>, 0}, {"8 streams none", mul<1, -1, 8>, 0}, {"8 streams T0 512", mul<1, _MM_HINT_T0, 8>, 512},
        {"burst 2K T1 at 4K", burst<1, _MM_HINT_T1, 2048>, 4096}, {"burst 4K T1 at 4K", burst<1, _MM_HINT_T1, 4096>, 4096}, {"burst 1K T0 at 2K", burst<1, _MM_HINT_T0, 1024>, 2048},
        {"5 inputs T0 2K", mul<5, _MM_HINT_T0, 1>, 2048}, {"5 inputs none", mul<5, -1, 1>, 0}, {"5 inputs T1 4K", mul<5, _MM_HINT_T1, 1>, 4096}, {"5 inputs 4 streams", mul<5, _MM_HINT_T0, 4>, 1024}};
    const int R = c > 1 ? atoi(v[1]) : 12; const size_t piece = 1500, per = N / 4 / CB; std::vector<std::vector<double>> sp(vs.size()); Levels l; for (int i = 0; i < 64; i++) l.c[i] = i * 3 - 90; const __m512i lut = Table(l).lut; std::atomic<int> at{0}, done{0}; std::vector<std::thread> t; double t0 = 0;
    for (int i = 0; i < 4; i++) t.emplace_back([&, i] {
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(i, &cs); sched_setaffinity(0, sizeof cs, &cs); alignas(64) static thread_local float y[8][16 * S]; alignas(64) int8_t q[64]; for (int k = 0; k < 64; k++) q[k] = k * 5 % 200 - 100; GroupX x[8]; float * py[8]; for (int m = 0; m < 8; m++) x[m] = {q, 1e-6f, 0}, py[m] = y[m]; size_t pos = 0; int round = 0;
        auto meet = [&] { const int r = round++; if (++at == 4 * (r + 1)) done = r + 1; else while (done.load() <= r) _mm_pause(); };
        for (int r = 0; r < R; r++) for (size_t k = 0; k < vs.size(); k++) { if (pos + piece + 1 > per) pos = 0; meet(); if (!i) t0 = now(); vs[k].f(b + N / 4 * i / 4096 * 4096 + pos * CB, piece, lut, x, py, vs[k].d); meet(); if (!i) sp[k].push_back(4 * piece * CB / (now() - t0) / 1e9); pos += piece; }
    });
    for (auto & x : t) x.join();
    for (size_t k = 0; k < vs.size(); k++) { auto s = sp[k]; std::sort(s.begin(), s.end()); printf("%-20s median %5.1f   10%% %5.1f   90%% %5.1f GB/s\n", vs[k].name, s[s.size() / 2], s[s.size() / 10], s[s.size() * 9 / 10]); }
}
