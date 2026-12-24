// Search for the reading order that the memory system likes best. A block of P pages is visited in runs of r lines per page in turn; own fetches run `lead` lines ahead (0: none)
// with hint h; at each new page one extra fetch goes to line 0 of the page `trig` pages later. All four cores, random settings, then the best ones again in turns.
#include "common.h"
struct Set { int P, r, lead, h, trig, flip; double gb = 0; };
static uint64_t run(const char * base, size_t n, const Set & s) {
    const int N = s.P * 64; std::vector<int> o(N); int k = 0; for (int c = 0; c < 64 / s.r; c++) for (int p = 0; p < s.P; p++) for (int i = 0; i < s.r; i++) { int ln = c * s.r + i; if (s.flip) ln = 63 - ln; o[k++] = p * 4096 + ln * 64; } const size_t B = (size_t) s.P * 4096; __m512i a = _mm512_setzero_si512();
    std::vector<int> fo(N); for (int i = 0; i < N; i++) { const int j = i + s.lead; fo[i] = (j / N) * B + o[j % N]; } const int * O = o.data(), * F = fo.data();
    #define LOOP(FETCH) for (size_t b = 0; b + B <= n; b += B) { const char * p = base + b; for (int i = 0; i < N; i++) { FETCH; if (s.trig && (O[i] & 4095) == (s.flip ? 4032 : 0)) _mm_prefetch(p + O[i] + s.trig * 4096, _MM_HINT_T1); a = _mm512_xor_si512(a, _mm512_load_si512(p + O[i])); } }
    if (!s.lead) { LOOP() } else if (s.h == 0) { LOOP(_mm_prefetch(p + F[i], _MM_HINT_T0)) } else { LOOP(_mm_prefetch(p + F[i], _MM_HINT_T1)) }
    return _mm512_reduce_add_epi64(a);
}
static size_t at = 0; static double measure(const Set & s, size_t R) { double el[4]; std::atomic<int> rd{0}; at = (at + (48 << 20)) % ((size_t) 1300 << 20); par(4, [&](int c) { const char * p = buf + ((size_t) 1500 << 20) * c + at; rd++; while (rd < 4); const double t = now(); sink += run(p, R, s); el[c] = now() - t; }); double b = 0; for (double e : el) b += R / e / 1e9; return b; }
int main() {
    init((size_t) 6 << 30); std::vector<Set> v; uint64_t x = 99; auto rnd = [&](int n) { x = x * 6364136223846793005ull + 1442695040888963407ull; return (int) ((x >> 33) % n); };
    v.push_back({1, 64, 48, 1, 0, 0}); v.push_back({1, 64, 48, 1, 1, 0}); v.push_back({1, 64, 0, 1, 1, 0}); v.push_back({1, 64, 0, 1, 0, 0});
    const int P[] = {1, 1, 2, 3, 4, 6, 8, 16}, r[] = {1, 2, 4, 8, 16, 32, 64}, L[] = {0, 8, 16, 24, 32, 40, 48, 64, 96, 128, 256, 512}, T[] = {0, 0, 1, 1, 2, 3, 4, 8}; while (v.size() < 260) { Set s{P[rnd(8)], r[rnd(7)], L[rnd(12)], rnd(2), T[rnd(8)], rnd(4) == 0}; if (s.P == 1) s.r = 64; v.push_back(s); }
    for (auto & s : v) { double m[3]; for (double & q : m) q = measure(s, 24 << 20); std::sort(m, m + 3); s.gb = m[1]; } std::vector<Set> top(v.begin(), v.begin() + 4); std::sort(v.begin() + 4, v.end(), [](const Set & a, const Set & b) { return a.gb > b.gb; }); for (int i = 4; i < 18; i++) top.push_back(v[i]);
    std::vector<std::vector<double>> again(top.size()); for (int k = 0; k < 11; k++) for (size_t i = 0; i < top.size(); i++) again[i].push_back(measure(top[i], 48 << 20)); for (size_t i = 0; i < top.size(); i++) { auto & q = again[i]; std::sort(q.begin(), q.end()); const Set & s = top[i]; printf("%s pages at once %2d, run %2d, lead %3d %s, next page +%d%s: %5.1f GB/s (first %.1f)\n", i < 4 ? "plain " : "found ", s.P, s.r, s.lead, s.h ? "T1" : "T0", s.trig, s.flip ? ", downwards" : "", q[5], s.gb); }
    printf("worst of the search: %.1f, median %.1f\n", v.back().gb, v[v.size() / 2].gb);
}
