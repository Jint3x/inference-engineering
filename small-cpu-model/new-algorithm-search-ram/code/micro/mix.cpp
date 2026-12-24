// Two roads at once: some lines go straight to the first cache (non-temporal), the rest through the second cache. A line that never enters the second cache pushes nothing out of it.
#include "common.h"
template <int NT, int OF> static uint64_t mix(const char * p, size_t n, int far, int nl) {   // NT of every OF lines non-temporal, fetched nl lines ahead; the others `far` lines ahead into the L2 and 24 ahead into the L1
    __m512i a = _mm512_setzero_si512(); for (size_t i = 0; i < n; i += OF * 64) {
        #pragma GCC unroll 16
        for (int k = 0; k < OF; k++) { const char * q = p + i + k * 64; if (k < NT) _mm_prefetch(q + (size_t) nl / OF * OF * 64, _MM_HINT_NTA); else if (far) { _mm_prefetch(q + (size_t) far / OF * OF * 64, _MM_HINT_T1); } a = _mm512_xor_si512(a, _mm512_load_si512(q)); } } return _mm512_reduce_add_epi64(a); }
typedef uint64_t (*Fn)(const char *, size_t, int, int); struct Set { const char * n; Fn f; int far, nl; };
int main() {
    init((size_t) 6 << 30); std::vector<Set> v = {{"all through the L2", mix<0, 8>, 48, 0}, {"all through the L2, 0", mix<0, 8>, 0, 0}, {"all non-temporal", mix<8, 8>, 0, 16}, {"all non-temporal", mix<8, 8>, 0, 32}}; for (int nl : {8, 16, 32, 64, 128}) for (int far : {0, 48, 128}) { v.push_back({"1 of 8 nt", mix<1, 8>, far, nl}); v.push_back({"2 of 8 nt", mix<2, 8>, far, nl}); v.push_back({"1 of 2 nt", mix<4, 8>, far, nl}); v.push_back({"1 of 4 nt", mix<1, 4>, far, nl}); }
    for (int T : {1, 4}) { std::vector<std::vector<double>> r(v.size()); size_t at = 0; const size_t R = 32 << 20; for (int k = 0; k < 9; k++) for (size_t s = 0; s < v.size(); s++) { double el[4] = {}; std::atomic<int> rd{0}; at = (at + (40 << 20)) % ((size_t) 1300 << 20); par(T, [&](int c) { const char * p = buf + ((size_t) 1500 << 20) * c + at; rd++; while (rd < T); const double t = now(); sink += v[s].f(p, R, v[s].far, v[s].nl); el[c] = now() - t; }); double b = 0; for (int c = 0; c < T; c++) b += R / el[c] / 1e9; r[s].push_back(b); }
        std::vector<int> o(v.size()); for (size_t s = 0; s < v.size(); s++) { std::sort(r[s].begin(), r[s].end()); o[s] = s; } std::sort(o.begin() + 4, o.end(), [&](int a, int b) { return r[a][4] > r[b][4]; }); printf("%d cores:", T); for (int i = 0; i < 9; i++) printf(" %s (L2 %d ahead, nt %d ahead) %.1f;", v[o[i]].n, v[o[i]].far, v[o[i]].nl, r[o[i]][4]); printf(" worst %.1f\n", r[o.back()][4]); }
}
