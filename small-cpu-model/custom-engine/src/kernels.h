// Matrix kernels for the packed format, AVX-512 with VNNI and VBMI (Ice Lake and later).
#pragma once
#include "qformat.h"
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>

extern int PF_ROWS, PF_COLS;   // how far ahead weights are fetched, in bytes
inline int WAYS_ROWS = 1, WAYS_COLS = 1;   // how many places in memory a thread reads from at the same time (1, 2 or 4)

// One input vector in int8, with one scale per group of 32
template <int N> struct XQ {
    alignas(64) int8_t q[N]; alignas(64) float scale[N / G]; int32_t off[N / G];
};
inline void quantize_group(const float * x, float extra, int8_t * q, float & scale, int32_t & off) {
    const __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
    const float m = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
    if (!(m > 0)) { memset(q, 0, 32); scale = 0; off = 0; return; }
    const __m512 inv = _mm512_set1_ps(127.f / m); const __m512i ia = _mm512_cvtps_epi32(_mm512_mul_ps(a, inv)), ib = _mm512_cvtps_epi32(_mm512_mul_ps(b, inv));
    _mm_store_si128((__m128i *) q, _mm512_cvtepi32_epi8(ia)); _mm_store_si128((__m128i *) (q + 16), _mm512_cvtepi32_epi8(ib));
    scale = m / 127.f * extra; off = 128 * _mm512_reduce_add_epi32(_mm512_add_epi32(ia, ib));
}
template <int N> inline void quantize(const float * x, XQ<N> & o) { for (int g = 0; g < N / G; g++) quantize_group(x + g * G, 1, o.q + g * G, o.scale[g], o.off[g]); }

// Windows to unsigned bytes (level + 128)
struct Table { __m512i lut; explicit Table(const Levels & l) { alignas(64) uint8_t t[64]; for (int i = 0; i < 64; i++) t[i] = (uint8_t) (l.c[l.bits <= 4 ? i : i & ((1 << l.bits) - 1)] + 128); lut = _mm512_load_si512(t); } };
template <int B> struct Spread {   // brings the bytes that a lane (2 rows x 4 columns) needs into it, then cuts out 8 windows (the lookup ignores the top two bits)
    __m512i place, shift[2]; __mmask64 last;
    Spread() {
        alignas(64) uint8_t p[64], s[2][64]; last = 0;
        for (int i = 0; i < 64; i++) { const int q = i / 8, j = i % 8;
            if (B <= 4) { p[i] = 16 * std::min(j % 4, 2) + 2 * q + j / 4; for (int o : {0, 1}) s[o][i] = 32 * (j / 4) + (4 * B * o) % 8 + B * (j % 4); if (j % 4 < (B == 2 ? 1 : 2)) last |= 1ull << i; }
            else { p[i] = q * B + std::min(j, B - 1); s[0][i] = s[1][i] = B * j; } }
        place = _mm512_load_si512(p); for (int o : {0, 1}) shift[o] = _mm512_load_si512(s[o]);
    }
};
// w[k]: 16 rows x 4 columns of unsigned bytes. Reads up to 48 bytes past the end.
template <int B> inline __attribute__((always_inline)) void unpack8(const uint8_t * p, const __m512i lut, const Spread<B> & sp, __m512i * w) {
    #pragma GCC unroll 8
    for (int k = 0; k < 8; k++) {
        const uint8_t * a = p + (B <= 4 ? k * B / 2 * 16 : 8 * B * k); const __m512i z = B == 2 ? _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) a)) : _mm512_loadu_si512(a);
        const __m512i y = B <= 4 && k == 7 ? _mm512_maskz_permutexvar_epi8(sp.last, sp.place, z) : _mm512_permutexvar_epi8(sp.place, z);
        w[k] = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(sp.shift[k & 1], y), lut);
    }
}
template <int B> inline __attribute__((always_inline)) void fetch_ahead(const uint8_t * p, int dist) {
    #pragma GCC unroll 6
    for (int i = 0; i < B; i++) _mm_prefetch((const char *) p + dist + 64 * i, _MM_HINT_T0);
}
inline __attribute__((always_inline)) __m512i dot8(const __m512i * w, const int8_t * q) {
    const int32_t * x = (const int32_t *) q; __m512i s = _mm512_setzero_si512();
    #pragma GCC unroll 8
    for (int k = 0; k < 8; k++) s = _mm512_dpbusd_epi32(s, w[k], _mm512_set1_epi32(x[k]));
    return s;
}

// One group (32 columns x 16 rows) times M inputs, everything in registers: acc[m] += scale * scale of the input * (w . q - 128 * sum q)
template <int M> struct Inputs { const int32_t * q[M]; const float * scale[M]; const int32_t * off[M]; };
template <int M> inline __attribute__((always_inline)) void group_mul(const __m512i * w, const Inputs<M> & x, int g, const __m512 v, __m512 * acc) {
    #pragma GCC unroll 8
    for (int m = 0; m < M; m++) {
        const int32_t * q = x.q[m] + g * 8; __m512i s = _mm512_dpbusd_epi32(_mm512_set1_epi32(-x.off[m][g]), w[0], _mm512_set1_epi32(q[0]));
        #pragma GCC unroll 8
        for (int k = 1; k < 8; k++) s = _mm512_dpbusd_epi32(s, w[k], _mm512_set1_epi32(q[k]));
        acc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_mul_ps(v, _mm512_set1_ps(x.scale[m][g])), acc[m]);
    }
}
template <int B, int M, class X> inline void strip_fixed(const uint8_t * sc, const uint8_t * p, int g0, int g1, const __m512i lut, const X * const * x, __m512 * acc) {
    static const Spread<B> sp; const Spread<B> s = sp; Inputs<M> in; for (int m = 0; m < M; m++) in.q[m] = (const int32_t *) x[m]->q, in.scale[m] = x[m]->scale, in.off[m] = x[m]->off;
    __m512 a[M]; for (int m = 0; m < M; m++) a[m] = acc[m];
    for (int g = g0; g < g1; g++, p += 64 * B) { fetch_ahead<B>(p, PF_ROWS); __m512i w[8]; unpack8<B>(p, lut, s, w); group_mul<M>(w, in, g, scale_values(_mm_load_si128((const __m128i *) (sc + 16 * g))), a); }
    for (int m = 0; m < M; m++) acc[m] = a[m];
}
#define BY_INPUTS(M, call) switch (M) { case 1: call(1); break; case 2: call(2); break; case 3: call(3); break; case 4: call(4); break; case 5: call(5); break; case 6: call(6); break; case 7: call(7); break; default: call(8); }

// acc[m] += column groups g0..g1-1 of one strip, all stored with B bits, times M inputs. p points at their codes.
template <int B, class X> inline void strip_part(const uint8_t * sc, const uint8_t * p, int g0, int g1, const __m512i lut, const X * const * x, int M, __m512 * acc) {
    if (M <= 8) {
        #define F(m) strip_fixed<B, m>(sc, p, g0, g1, lut, x, acc)
        BY_INPUTS(M, F)
        #undef F
        return;
    }
    static const Spread<B> sp; const Spread<B> s = sp;   // many inputs: unpack each group once
    for (int g = g0; g < g1; g++, p += 64 * B) {
        fetch_ahead<B>(p, PF_ROWS); __m512i w[8]; unpack8<B>(p, lut, s, w); const __m512 v = scale_values(_mm_load_si128((const __m128i *) (sc + 16 * g)));
        for (int m = 0; m < M; m += 4) { const int n = std::min(4, M - m);
            #define F(k) { Inputs<k> in; for (int i = 0; i < k; i++) in.q[i] = (const int32_t *) x[m + i]->q, in.scale[i] = x[m + i]->scale, in.off[i] = x[m + i]->off; group_mul<k>(w, in, g, v, acc + m); }
            switch (n) { case 1: F(1) break; case 2: F(2) break; case 3: F(3) break; default: F(4) }
            #undef F
        }
    }
}
// y[m][0..15] = one strip times M inputs
template <int B, int N> inline void strip_mul(const uint8_t * blk, const __m512i lut, float base, const XQ<N> * const * x, int M, float * const * y) {
    __m512 acc[128]; for (int m = 0; m < M; m++) acc[m] = _mm512_setzero_ps();
    strip_part<B>(blk, blk + (N / G * 16 + 63) / 64 * 64, 0, N / G, lut, x, M, acc);
    for (int m = 0; m < M; m++) _mm512_storeu_ps(y[m], _mm512_mul_ps(acc[m], _mm512_set1_ps(base)));
}

// S strips side by side, `block` bytes apart: y[m][0..16*S-1]
template <int B, int M, int S, class X> inline void strips_fixed(const uint8_t * blk, size_t block, int groups, const __m512i lut, float base, const X * const * x, float * const * y) {
    static const Spread<B> sp; const Spread<B> s = sp; Inputs<M> in; for (int m = 0; m < M; m++) in.q[m] = (const int32_t *) x[m]->q, in.scale[m] = x[m]->scale, in.off[m] = x[m]->off;
    __m512 a[S][M]; for (auto & r : a) for (auto & v : r) v = _mm512_setzero_ps(); const uint8_t * p = blk + (groups * 16 + 63) / 64 * 64;
    for (int g = 0; g < groups; g++, p += 64 * B)
        #pragma GCC unroll 4
        for (int k = 0; k < S; k++) { const uint8_t * q = p + block * k; fetch_ahead<B>(q, PF_ROWS); __m512i w[8]; unpack8<B>(q, lut, s, w); group_mul<M>(w, in, g, scale_values(_mm_load_si128((const __m128i *) (blk + block * k + 16 * g))), a[k]); }
    const __m512 bs = _mm512_set1_ps(base); for (int k = 0; k < S; k++) for (int m = 0; m < M; m++) _mm512_storeu_ps(y[m] + 16 * k, _mm512_mul_ps(a[k][m], bs));
}
// `count` strips one after the other in memory times M inputs: y[m][0..16*count-1]
template <int B, int N> inline void strips_mul(const uint8_t * blk, size_t block, int count, const __m512i lut, float base, const XQ<N> * const * x, int M, float * const * y) {
    float * o[128]; const int S = M <= 8 ? WAYS_ROWS : 1; int s = 0;
    for (; S > 1 && s + S <= count; s += S) { for (int m = 0; m < M; m++) o[m] = y[m] + 16 * s;
        #define F(m) if (S == 2) strips_fixed<B, m, 2>(blk + block * s, block, N / G, lut, base, x, o); else strips_fixed<B, m, 4>(blk + block * s, block, N / G, lut, base, x, o)
        BY_INPUTS(M, F)
        #undef F
    }
    for (; s < count; s++) { for (int m = 0; m < M; m++) o[m] = y[m] + 16 * s; strip_mul<B, N>(blk + block * s, lut, base, x, M, o); }
}

struct GroupX { const int8_t * q; float scale; int32_t off; };   // 32 inputs of one token
template <int B, int M, int S> inline void column_ways(const uint8_t * blk, const __m512i lut, float base, int strips, const GroupX * x, float * const * y) {   // S stretches of the column at the same time
    static const Spread<B> sp; const Spread<B> sq = sp; const uint8_t * sc = blk, * p = blk + (strips * 16 + 63) / 64 * 64; Inputs<M> in; float f[M]; for (int m = 0; m < M; m++) in.q[m] = (const int32_t *) x[m].q, f[m] = x[m].scale * base, in.scale[m] = &f[m], in.off[m] = &x[m].off;
    const int part = strips / S;
    for (int i = 0; i < part; i++, p += 64 * B)
        #pragma GCC unroll 4
        for (int k = 0; k < S; k++) { const int s = i + k * part; const uint8_t * q = p + (size_t) k * part * 64 * B; fetch_ahead<B>(q, PF_COLS); __m512i w[8]; unpack8<B>(q, lut, sq, w); __m512 a[M]; for (int m = 0; m < M; m++) a[m] = _mm512_load_ps(y[m] + 16 * s);
            group_mul<M>(w, in, 0, scale_values(_mm_load_si128((const __m128i *) (sc + 16 * s))), a); for (int m = 0; m < M; m++) _mm512_store_ps(y[m] + 16 * s, a[m]); }
}
template <int B, int M> inline void column_fixed(const uint8_t * blk, const __m512i lut, float base, int strips, const GroupX * x, float * const * y) {
    static const Spread<B> sp; const Spread<B> sq = sp; const uint8_t * sc = blk, * p = blk + (strips * 16 + 63) / 64 * 64; Inputs<M> in; float f[M]; for (int m = 0; m < M; m++) in.q[m] = (const int32_t *) x[m].q, f[m] = x[m].scale * base, in.scale[m] = &f[m], in.off[m] = &x[m].off;
    for (int s = 0; s < strips; s++, p += 64 * B) {
        fetch_ahead<B>(p, PF_COLS); __m512i w[8]; unpack8<B>(p, lut, sq, w); __m512 a[M]; for (int m = 0; m < M; m++) a[m] = _mm512_load_ps(y[m] + 16 * s);
        group_mul<M>(w, in, 0, scale_values(_mm_load_si128((const __m128i *) (sc + 16 * s))), a); for (int m = 0; m < M; m++) _mm512_store_ps(y[m] + 16 * s, a[m]);
    }
}
// y[m][0..16*strips-1] += one column group times 32 inputs of M tokens
template <int B> inline void column_mul(const uint8_t * blk, const __m512i lut, float base, int strips, const GroupX * x, int M, float * const * y) {
    for (int m = 0; m < M; m += 8) {
        #define F(k) if (WAYS_COLS == 1) column_fixed<B, k>(blk, lut, base, strips, x + m, y + m); else if (WAYS_COLS == 2) column_ways<B, k, 2>(blk, lut, base, strips, x + m, y + m); else column_ways<B, k, 4>(blk, lut, base, strips, x + m, y + m)
        BY_INPUTS(M - m, F)
        #undef F
    }
}
// ---- AMX (Sapphire Rapids and later): 16 inputs times one group in one instruction. Used for 3 inputs and more.
#define AMX __attribute__((target("amx-tile,amx-int8")))
inline bool amx_ready() {   // asks Linux once for the right to use the tiles
    static const bool ok = [] { __builtin_cpu_init(); unsigned a, b, c, d; asm volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(7), "c"(0)); return !getenv("NO_AMX") && (d >> 24 & 1) && (d >> 25 & 1) && syscall(SYS_arch_prctl, 0x1023, 18) == 0; }(); return ok;
}
constexpr int AMX_FROM = 3;
// tiles: 0 = a group of weights (8 rows of 16 x 4 bytes), 1 and 2 = 16 inputs and their results, 3 and 4 = the last M % 16 inputs and their results
AMX inline void amx_shape(int rest) {
    static thread_local int now = -1; if (rest == now) return; now = rest;
    alignas(64) struct { uint8_t palette, start, none[14]; uint16_t width[16]; uint8_t rows[16]; } c = {}; c.palette = 1; const int r = std::max(1, rest);
    const int w[5] = {64, 32, 64, 32, 64}, h[5] = {8, 16, 16, r, r}; for (int i = 0; i < 5; i++) c.width[i] = w[i], c.rows[i] = h[i]; _tile_loadconfig(&c);
}
// M inputs side by side: q[group][input][32], scale[group][input]
struct Packed { int M = 0; int8_t * q; float * scale; };
template <class X> inline void pack_inputs(const X * const * x, int M, int groups, Packed & o) { o.M = M; for (int m = 0; m < M; m++) for (int g = 0; g < groups; g++) { _mm256_store_si256((__m256i *) (o.q + ((size_t) g * M + m) * G), _mm256_load_si256((const __m256i *) (x[m]->q + g * G))); o.scale[(size_t) g * M + m] = x[m]->scale[g]; } }
inline __m512i signed_levels(__m512i lut) { return _mm512_xor_si512(lut, _mm512_set1_epi8((char) 128)); }
// In steps of a few groups: unpack, multiply, add up. A tile can't take weights straight from the store buffer, so mixing the steps stalls.
constexpr int STEP = 16;
template <int B> AMX inline void strip_amx(const uint8_t * sc, const uint8_t * p, int groups, const __m512i lut, const Packed & x, __m512 * acc) {
    static const Spread<B> sp; const Spread<B> s = sp; const __m512i sl = signed_levels(lut); const int M = x.M, full = M / 16, rest = M % 16; amx_shape(rest); alignas(64) __m512i w[STEP * 8]; alignas(64) static thread_local __m512i c[STEP * 128];
    for (int g0 = 0; g0 < groups; g0 += STEP) {
        const int n = std::min(STEP, groups - g0); for (int i = 0; i < n; i++, p += 64 * B) { fetch_ahead<B>(p, PF_ROWS); unpack8<B>(p, sl, s, w + 8 * i); }
        for (int i = 0; i < n; i++) { const int8_t * q = x.q + (size_t) (g0 + i) * M * G; __m512i * o = c + (size_t) i * M; _tile_loadd(0, w + 8 * i, 64);
            for (int b = 0; b < full; b++) { _tile_loadd(1, q + b * 16 * G, G); _tile_zero(2); _tile_dpbssd(2, 1, 0); _tile_stored(2, o + b * 16, 64); }
            if (rest) { _tile_loadd(3, q + full * 16 * G, G); _tile_zero(4); _tile_dpbssd(4, 3, 0); _tile_stored(4, o + full * 16, 64); } }
        for (int i = 0; i < n; i++) { const __m512 v = scale_values(_mm_load_si128((const __m128i *) (sc + 16 * (g0 + i)))); const float * f = x.scale + (size_t) (g0 + i) * M; const __m512i * o = c + (size_t) i * M; for (int m = 0; m < M; m++) acc[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(o[m]), _mm512_mul_ps(v, _mm512_set1_ps(f[m])), acc[m]); }
    }
}
// y[m][0..15] = one strip times the packed inputs
template <int B, int N> inline void strip_mul(const uint8_t * blk, const __m512i lut, float base, const Packed & x, float * const * y) {
    __m512 acc[128]; for (int m = 0; m < x.M; m++) acc[m] = _mm512_setzero_ps();
    strip_amx<B>(blk, blk + (N / G * 16 + 63) / 64 * 64, N / G, lut, x, acc);
    for (int m = 0; m < x.M; m++) _mm512_storeu_ps(y[m], _mm512_mul_ps(acc[m], _mm512_set1_ps(base)));
}
// y[m][0..16*strips-1] += one column group times 32 values of M inputs, q[m][32]
template <int B> AMX inline void column_amx(const uint8_t * blk, const __m512i lut, float base, int strips, const int8_t * q, const float * scale, int M, float * const * y) {
    static const Spread<B> sp; const Spread<B> sq = sp; const __m512i sl = signed_levels(lut); const uint8_t * sc = blk, * p = blk + (strips * 16 + 63) / 64 * 64; const int full = M / 16, rest = M % 16; amx_shape(rest); alignas(64) __m512i w[STEP * 8]; alignas(64) static thread_local __m512i c[STEP * 128];
    if (full == 1) _tile_loadd(1, q, G); if (rest) _tile_loadd(3, q + full * 16 * G, G);
    for (int s0 = 0; s0 < strips; s0 += STEP) {
        const int n = std::min(STEP, strips - s0); for (int i = 0; i < n; i++, p += 64 * B) { fetch_ahead<B>(p, PF_COLS); unpack8<B>(p, sl, sq, w + 8 * i); }
        for (int i = 0; i < n; i++) { __m512i * o = c + (size_t) i * M; _tile_loadd(0, w + 8 * i, 64);
            for (int b = 0; b < full; b++) { if (full > 1) _tile_loadd(1, q + b * 16 * G, G); _tile_zero(2); _tile_dpbssd(2, 1, 0); _tile_stored(2, o + b * 16, 64); }
            if (rest) { _tile_zero(4); _tile_dpbssd(4, 3, 0); _tile_stored(4, o + full * 16, 64); } }
        for (int m = 0; m < M; m++) { const __m512 f = _mm512_set1_ps(scale[m] * base); float * o = y[m] + 16 * s0; for (int i = 0; i < n; i++) _mm512_store_ps(o + 16 * i, _mm512_fmadd_ps(_mm512_cvtepi32_ps(c[(size_t) i * M + m]), _mm512_mul_ps(scale_values(_mm_load_si128((const __m128i *) (sc + 16 * (s0 + i)))), f), _mm512_load_ps(o + 16 * i))); }
    }
}
#define BY_BITS(b, call) switch (b) { case 2: call(2); break; case 3: call(3); break; case 4: call(4); break; case 5: call(5); break; default: call(6); }

inline __m512 exp_ps(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x); r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
    __m512 p = _mm512_set1_ps(1.f / 720); for (float c : {1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    return _mm512_scalef_ps(p, n);
}
inline __m512 sigmoid_ps(__m512 x) { const __m512 one = _mm512_set1_ps(1); return _mm512_div_ps(one, _mm512_add_ps(one, exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), x)))); }
