// A stream of cold lines: each line is prefetched LEAD lines ahead, later loaded once and used for K vector operations. The same work, woven in different ways:
// B lines per round: B loads with their computing, then B prefetches in a row.
#include "common.h"
#include <x86intrin.h>
template <int B, int K, int HINT> static uint64_t weave(const char * p, size_t n, size_t lead) {
    __m512i a[8]; for (auto & x : a) x = _mm512_setzero_si512(); const __m512i c = _mm512_set1_epi8(3);
    for (size_t i = 0; i < n; i += B * 64) {
        for (int b = 0; b < B; b++) { const __m512i v = _mm512_load_si512(p + i + b * 64);
            #pragma GCC unroll 32
            for (int k = 0; k < K; k++) { a[k % 8] = _mm512_dpbusd_epi32(a[k % 8], v, c); asm volatile("" : "+v"(a[k % 8])); } if (!K) { a[b % 8] = _mm512_xor_si512(a[b % 8], v); } }
        #pragma GCC unroll 64
        for (int b = 0; b < B; b++) _mm_prefetch(p + i + lead + b * 64, (_mm_hint) HINT);
    }
    for (int k = 1; k < 8; k++) a[0] = _mm512_xor_si512(a[0], a[k]); return _mm512_reduce_add_epi64(a[0]);
}
typedef uint64_t (*Fn)(const char *, size_t, size_t);
template <int K> static void row(int T, size_t lead) {
    const Fn f[] = {weave<1, K, _MM_HINT_T1>, weave<4, K, _MM_HINT_T1>, weave<8, K, _MM_HINT_T1>, weave<16, K, _MM_HINT_T1>, weave<32, K, _MM_HINT_T1>, weave<64, K, _MM_HINT_T1>}; const int N = sizeof f / sizeof *f; static std::vector<double> best[N]; for (auto & b : best) b.clear(); double hot = 1e9; static size_t at = 0;
    const size_t R = (size_t) 24 << 20;
    for (int r = 0; r < 9; r++) for (int i = 0; i < N; i++) { std::atomic<int> rd{0}; double el[4]; const size_t from = at; at = (at + R) % ((size_t) 1400 << 20); par(T, [&](int c) { const char * p = buf + ((size_t) 1500 << 20) * c + from; rd++; while (rd < T); const double t = now(); sink += f[i](p, R, lead * 64); el[c] = now() - t; }); best[i].push_back(*std::max_element(el, el + T)); }
    { pin(1); const char * p = buf; for (int r = 0; r < 200; r++) { const double t = now(); sink += weave<16, K, _MM_HINT_T1>(p, 1 << 20, 0); hot = std::min(hot, now() - t); } }
    printf("%d cores, %2d operations per line, lead %5zu: computing alone %5.1f GB/s; from RAM by lines per round 1,4,8,16,32,64:", T, K, lead, 1.048576e-3 / hot); for (auto & b : best) { std::sort(b.begin(), b.end()); printf(" %5.1f", R / b[b.size() / 2] / 1e9); } printf("\n"); fflush(stdout);
}
int main() { init((size_t) 6000 << 20); for (size_t lead : {256, 2048}) { row<0>(4, lead); row<2>(4, lead); row<4>(4, lead); row<8>(4, lead); row<16>(4, lead); row<24>(4, lead); } }
