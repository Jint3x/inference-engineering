// kernels: ns per group (16 rows x 32 columns) for 1 to 8 words. A: one sum after the other, B: columns outside, C: B in two halves, D: two strips at once
#include "generate.h"
#include <thread>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
#define AI inline __attribute__((always_inline))
// B: columns outside, words inside
template <int M> AI void gB(const __m512i * w, const Inputs<M> & x, int g, const __m512 v, __m512 * acc) {
    const int32_t * q[M]; __m512i s[M];
    #pragma GCC unroll 8
    for (int m = 0; m < M; m++) { q[m] = x.q[m] + g * 8; s[m] = _mm512_set1_epi32(-x.off[m][g]); }
    #pragma GCC unroll 8
    for (int k = 0; k < 8; k++)
        #pragma GCC unroll 8
        for (int m = 0; m < M; m++) s[m] = _mm512_dpbusd_epi32(s[m], w[k], _mm512_set1_epi32(q[m][k]));
    #pragma GCC unroll 8
    for (int m = 0; m < M; m++) acc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s[m]), _mm512_mul_ps(v, _mm512_set1_ps(x.scale[m][g])), acc[m]);
}
// C: the same in two halves
template <int M> AI void gC(const __m512i * w, const Inputs<M> & x, int g, const __m512 v, __m512 * acc) {
    const int32_t * q[M]; __m512i s[M], r[M];
    #pragma GCC unroll 8
    for (int m = 0; m < M; m++) { q[m] = x.q[m] + g * 8; s[m] = _mm512_set1_epi32(-x.off[m][g]); r[m] = _mm512_setzero_si512(); }
    #pragma GCC unroll 8
    for (int k = 0; k < 8; k += 2) {
        #pragma GCC unroll 8
        for (int m = 0; m < M; m++) s[m] = _mm512_dpbusd_epi32(s[m], w[k], _mm512_set1_epi32(q[m][k]));
        #pragma GCC unroll 8
        for (int m = 0; m < M; m++) r[m] = _mm512_dpbusd_epi32(r[m], w[k + 1], _mm512_set1_epi32(q[m][k + 1])); }
    #pragma GCC unroll 8
    for (int m = 0; m < M; m++) acc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(s[m], r[m])), _mm512_mul_ps(v, _mm512_set1_ps(x.scale[m][g])), acc[m]);
}
template <int K, int M> __attribute__((noinline)) void strip(const uint8_t * blk, const __m512i lut, const XQ<D> * const * x, float * const * y, int near) {
    static const Spread<PAIRS> sp; Inputs<M> in; for (int m = 0; m < M; m++) in.q[m] = (const int32_t *) x[m]->q, in.scale[m] = x[m]->scale, in.off[m] = x[m]->off; __m512 a[M]; for (auto & v : a) v = _mm512_setzero_ps(); const uint8_t * p = blk + 1024;
    for (int g = 0; g < 64; g++, p += 256) { fetch_ahead<PAIRS>(p, near); __m512i w[8]; unpack8<PAIRS>(p, lut, sp, w); const __m512 v = scale_values(_mm_load_si128((const __m128i *) (blk + 16 * g))); if constexpr (K == 0) group_mul<M>(w, in, g, v, a); else if constexpr (K == 1) gB<M>(w, in, g, v, a); else gC<M>(w, in, g, v, a); }
    for (int m = 0; m < M; m++) _mm512_storeu_ps(y[m], a[m]);
}
// D: two strips side by side, columns outside
template <int M> __attribute__((noinline)) void two(const uint8_t * blk, size_t block, const __m512i lut, const XQ<D> * const * x, float * const * y, int near) {
    Inputs<M> in; for (int m = 0; m < M; m++) in.q[m] = (const int32_t *) x[m]->q, in.scale[m] = x[m]->scale, in.off[m] = x[m]->off; __m512 a[2][M]; for (auto & r : a) for (auto & v : r) v = _mm512_setzero_ps(); const uint8_t * p = blk + 1024;
    for (int g = 0; g < 64; g++, p += 256) { fetch_ahead<PAIRS>(p, near); fetch_ahead<PAIRS>(p + block, near); __m512i s[2][M];
        #pragma GCC unroll 2
        for (int j = 0; j < 2; j++)
            #pragma GCC unroll 8
            for (int m = 0; m < M; m++) s[j][m] = _mm512_set1_epi32(-in.off[m][g]);
        #pragma GCC unroll 4
        for (int k = 0; k < 4; k++) { const __m512i z0 = _mm512_load_si512(p + 64 * k), z1 = _mm512_load_si512(p + block + 64 * k); 
            #pragma GCC unroll 2
            for (int h = 0; h < 2; h++) { const __m512i w0 = _mm512_permutexvar_epi8(h ? _mm512_srli_epi16(z0, 4) : z0, lut), w1 = _mm512_permutexvar_epi8(h ? _mm512_srli_epi16(z1, 4) : z1, lut);
                #pragma GCC unroll 8
                for (int m = 0; m < M; m++) { const __m512i q = _mm512_set1_epi32(in.q[m][g * 8 + 2 * k + h]); s[0][m] = _mm512_dpbusd_epi32(s[0][m], w0, q); s[1][m] = _mm512_dpbusd_epi32(s[1][m], w1, q); } } }
        const __m512 v0 = scale_values(_mm_load_si128((const __m128i *) (blk + 16 * g))), v1 = scale_values(_mm_load_si128((const __m128i *) (blk + block + 16 * g)));
        #pragma GCC unroll 8
        for (int m = 0; m < M; m++) { const __m512 f = _mm512_set1_ps(in.scale[m][g]); a[0][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s[0][m]), _mm512_mul_ps(v0, f), a[0][m]); a[1][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s[1][m]), _mm512_mul_ps(v1, f), a[1][m]); } }
    for (int j = 0; j < 2; j++) for (int m = 0; m < M; m++) _mm512_storeu_ps(y[m] + 16 * j, a[j][m]);
}
int main() {
    const size_t block = 64 * 16 + 64 * 256; uint8_t * w = (uint8_t *) big_alloc(block * 64); for (size_t i = 0; i < block * 64; i++) w[i] = i * 7919 >> 3; Levels lv; for (int i = 0; i < 64; i++) lv.c[i] = (i & 15) * 8 - 60; const __m512i lut = Table(lv).lut;
    auto * x = (XQ<D> *) big_alloc(8 * sizeof(XQ<D>)); float * f = (float *) big_alloc(D * 4); for (int m = 0; m < 8; m++) { for (int i = 0; i < D; i++) f[i] = 0.01f * (rand() % 200 - 100); quantize<D>(f, x[m]); }
    alignas(64) float ref[8][16 * 8];
    for (int S : {8, 64}) for (int K = 0; K < 4; K++) { printf("%d strips, %c:", S, "ABCD"[K]);
        #define T(M) { double best = 1e9; const XQ<D> * px[8]; float * py[8]; alignas(64) static float y[8][16 * 64]; for (int turn = 0; turn < 12; turn++) { const double a = now(); const int R = 3200 / S; for (int r = 0; r < R; r++) for (int s = 0; s < S; s += 2) { for (int m = 0; m < M; m++) px[m] = &x[m], py[m] = y[m] + 16 * s; const uint8_t * b = w + block * s; if (K == 3) two<M>(b, block, lut, px, py, 2048); else for (int j = 0; j < 2; j++) { if (K == 0) strip<0, M>(b + block * j, lut, px, py, 2048); else if (K == 1) strip<1, M>(b + block * j, lut, px, py, 2048); else strip<2, M>(b + block * j, lut, px, py, 2048); for (int m = 0; m < M; m++) py[m] += 16; } } best = std::min(best, (now() - a) / R / S / 64 * 1e9); } double e = 0; if (K == 0) memcpy(ref, y, 0); static float keep[9][8][1024]; if (K == 0) memcpy(keep[M], y, sizeof y); else for (int m = 0; m < M; m++) for (int i = 0; i < 16 * S; i++) e += std::fabs(keep[M][m][i] - y[m][i]); printf("  %d: %.1f%s", M, best, e == 0 ? "" : "!"); }
        T(1) T(2) T(3) T(4) T(5) T(6) T(7) T(8) puts(" ns"); }
    const double a = now(); for (long i = 0; i < 300000000; i++) { uint64_t z = i; asm volatile("add $1, %0\nadd $1, %0\nadd $1, %0\nadd $1, %0" : "+r"(z)); } printf("clock about %.2f GHz\n", 1.2 / (now() - a));
}
