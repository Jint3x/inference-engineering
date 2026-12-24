// kb: how many GB/s of 4-bit weights the row kernel uses up when the weights lie in L1, L2, L3 or memory, on 1 or 4 cores
#include "kernels.h"
#include <random>
#include <thread>
#include <vector>
#include <cstdio>
#include <sys/mman.h>
#include <pthread.h>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main() {
    const size_t N = (size_t) 2 << 30; uint8_t * b = (uint8_t *) mmap(nullptr, N + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); b = (uint8_t *) (((uintptr_t) b + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(b, N, MADV_HUGEPAGE); std::mt19937 r(1); for (size_t i = 0; i < N; i += 4) *(uint32_t *) (b + i) = i * 2654435761u;
    const int groups = 64; const size_t pair = 2 * 1024 + 512 * groups; const __m512i lut = _mm512_set1_epi8(100); static XQ<2048> x[8]; for (auto & y : x) { for (int i = 0; i < 2048; i++) y.q[i] = i % 100; for (int g = 0; g < groups; g++) y.scale[g] = 1e-9f, y.off[g] = 1; }
    volatile float sink = 0;
    for (int ch : {0, 1}) for (int off : {1, 0}) for (int T : {4}) for (size_t kb : {34, 1088, 450000}) for (int M : {1, 2, 4, 8}) { CHEAP = ch; T0 = off; std::vector<double> v; for (int rep = 0; rep < 3; rep++) { std::vector<std::thread> th; std::atomic<int> ready{0}; std::vector<double> s(T); for (int t = 0; t < T; t++) th.emplace_back([&, t] { cpu_set_t c; CPU_ZERO(&c); CPU_SET(t, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c);
        const uint8_t * p = b + N / 4 * t; const int n = kb * 1024 / pair; const XQ<2048> * px[8]; for (int m = 0; m < 8; m++) px[m] = &x[m]; alignas(64) float y[8][32]; float * o[8]; for (int m = 0; m < 8; m++) o[m] = y[m]; tape.off = false; tape.clear(); auto run = [&](int k) { for (int q = 0; q < k; q++) { tape.clear(); tape.push(p, n * pair); for (int i = 0; i < n; i++) { if (M == 1) duo_strips<1>(p + i * pair, groups, lut, 1.f, px, o); if (M == 2) duo_strips<2>(p + i * pair, groups, lut, 1.f, px, o); if (M == 4) duo_strips<4>(p + i * pair, groups, lut, 1.f, px, o); if (M == 8) duo_strips<8>(p + i * pair, groups, lut, 1.f, px, o); } } };
        run(1); ready++; while (ready < T) _mm_pause(); const int k = std::max<size_t>(1, ((size_t) 200 << 20) / (n * pair) / M); const double a = now(); run(k); s[t] = (double) k * n * pair / (now() - a) / 1e9; sink = sink + y[0][0]; }); for (auto & z : th) z.join(); double z = 0; for (double q : s) z += q; v.push_back(z / T); } std::sort(v.begin(), v.end()); if (M == 1) printf("cheap %d near fetch %d ", ch, off); printf("%s%d cores, %6zu KB each, %d words: %5.1f GB/s per core%s", M == 1 ? "" : "  | ", T, kb, M, v[1], M == 8 ? "\n" : ""); }
}
