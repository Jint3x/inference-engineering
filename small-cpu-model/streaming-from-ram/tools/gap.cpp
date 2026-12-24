// gap MODEL WEIGHTS: time of a pass against a plain read of the same number of bytes, in turns
#include "generate.h"
#include <random>
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 4096); Reader r(e); std::vector<int32_t> t(1024); std::mt19937_64 g(1); auto text = read_tokens("../mt/c1.tok"); const size_t N = (size_t) 2 << 30; char * b = (char *) big_alloc(N); e.pool.run([&](int k) { memset(b + N / 4 * k, 1, N / 4); });
    r.forward(text.data(), 1024, 0); std::vector<float> z((size_t) 16 * VOCAB); volatile float sink = 0; auto now = [] { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; };
    const int W[] = {1, 2, 4, 8}; std::vector<double> P[4], B[4], R[4]; uint64_t last[4] = {}; e.pool.run([&](int k) { last[k] = tape.end; });
    for (int q = 0; q < 24; q++) for (int w = 0; w < 4; w++) { const int M = W[w]; const int32_t * at = &text[1024 + 40 * q + 8 * w]; double s = now(); e.forward(at, M, 1024); const double f = now() - s; e.logits(e.hidden, M, z.data()); const double p = now() - s; (void) f; uint64_t end[4]; e.pool.run([&](int k) { end[k] = tape.end; }); double by = 0; for (int k = 0; k < 4; k++) by += 64. * (end[k] - last[k]), last[k] = end[k];
        const size_t part = 200 << 20; const size_t from = (g() % 1100) << 20; s = now(); e.pool.run([&](int k) { const char * x = b + from + part * k; __m512 a = _mm512_setzero_ps(); for (size_t i = 0; i < part; i += 64) { _mm_prefetch(x + i + 12288, _MM_HINT_T1); _mm_prefetch(x + i + 1024, _MM_HINT_T0); a = _mm512_add_ps(a, _mm512_load_ps(x + i)); } if (k == 0) sink = sink + _mm512_reduce_add_ps(a); }); R[w].push_back(4. * part / (now() - s) / 1e9); P[w].push_back(p); B[w].push_back(by); }
    auto med = [](std::vector<double> x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; }; for (int w = 0; w < 4; w++) printf("%d words: %6.2f ms, fetches %.3f GB, so %.1f GB/s; plain read beside it %.1f GB/s, that would be %.2f ms\n", W[w], 1e3 * med(P[w]), med(B[w]) / 1e9, med(B[w]) / med(P[w]) / 1e9, med(R[w]), med(B[w]) / med(R[w]) / 1e6);
}
