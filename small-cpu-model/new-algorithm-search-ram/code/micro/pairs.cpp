// Which of the 4 processors share a physical core? Compute and memory speed alone, in pairs, all together.
#include "common.h"
static double spin() { double t = now(); __m512 a[10]; for (auto & x : a) x = _mm512_set1_ps(1.0001f); for (int i = 0; i < 20000000; i++) for (auto & x : a) { x = _mm512_fmadd_ps(x, x, x); asm volatile("" : "+v"(x)); } return 20000000. * 10 / (now() - t) / 1e9; }
int main() {
    init((size_t) 4 << 30); std::vector<std::vector<int>> sets = {{0}, {1}, {2}, {3}, {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}, {0, 1, 2}, {0, 1, 2, 3}};
    for (int rep = 0; rep < 2; rep++) for (auto & s : sets) {
        std::atomic<int> r{0}; std::vector<double> bw(4), fl(4), l2(4); std::vector<std::thread> th; const int T = s.size();
        for (int c : s) th.emplace_back([&, c] { pin(c); const char * p = buf + ((size_t) 1 << 30) * c; r++; while (r < T); double t = now(); sink += read_all(p, (size_t) 1 << 30); bw[c] = 1.0737 / (now() - t); r++; while (r < 2 * T); fl[c] = spin(); r++; while (r < 3 * T); t = now(); for (int k = 0; k < 2000; k++) sink += read_all(p, 1 << 20); l2[c] = 2000 * 1.048576e-3 / (now() - t); });
        for (auto & x : th) x.join(); printf("{"); for (int c : s) printf("%d ", c); double a = 0, b = 0, d = 0; for (int c : s) a += bw[c], b += fl[c], d += l2[c]; printf("} RAM %.1f GB/s (", a); for (int c : s) printf("%.1f ", bw[c]); printf(")  FMA %.1f G/s  L2 %.0f GB/s\n", b, d); fflush(stdout);
    }
}
