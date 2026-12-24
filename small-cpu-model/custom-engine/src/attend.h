// Attention over earlier words with the CPU's matrix unit (AMX with BF16). Keys and values are stored as tiles. All words of a
// pass go through the same stretch of positions together, so the stretch is read from memory once and then stays in the L2 cache.
// 8 instead of 16 bits per number would make a pass 2 to 4 % faster after 14,000 words, but raises the loss (KL) by 0.0005 to 0.001, mostly through the keys.
#pragma once
#include "kernels.h"
#include "model.h"
#include <algorithm>
#include <cmath>

#define AMXB __attribute__((target("amx-tile,amx-bf16,avx512bf16")))

inline bool amx_bf16_ready() { static const bool ok = [] { unsigned a, b, c, d; asm volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(7), "c"(0)); return amx_ready() && (d >> 22 & 1); }(); return ok; }

// Every tile has 64 bytes per row. `last`: rows of tiles 2, 3 and 5 (the prompt reader needs fewer at the end of a batch)
AMXB inline void tile_shape(int last) {
    static thread_local int now = -1; if (now == last) return;
    now = last; alignas(64) struct { uint8_t palette, start, none[14]; uint16_t width[16]; uint8_t rows[16]; } c = {}; c.palette = 1;
    for (int i = 0; i < 8; i++) c.width[i] = 64, c.rows[i] = 16;
    c.rows[2] = c.rows[3] = c.rows[5] = last; _tile_loadconfig(&c);
}
inline __m512i to_bf16(__m512 a) { return _mm512_add_epi32(_mm512_castps_si512(a), _mm512_set1_epi32(0x7fff)); }   // rounded, value in the upper halves
inline __m256i pack_bf16(__m512 a) { return _mm512_cvtepi32_epi16(_mm512_srli_epi32(to_bf16(a), 16)); }

// e^x for x <= 0, exact to 2e-4. The result is rounded to BF16 (4e-3) anyway.
inline __m512 weight_ps(__m512 x) {
    const __m512 y = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), r = _mm512_reduce_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);   // y = whole + r, |r| <= 0.5
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(0.0550070f), r, _mm512_set1_ps(0.2422087f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.6932829f)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.f));
    return _mm512_scalef_ps(p, _mm512_sub_ps(y, r));
}

struct Partial { alignas(64) float out[HEADS][HD]; float max[HEADS], sum[HEADS]; };   // weighted values before dividing by `sum`. Weights are relative to `max`

struct Store {
    static constexpr int Q = HEADS / KVH, STRETCH = 256, ROUND = 128, TOGETHER = 16;   // query heads per key head; positions per step; threads split a multiple of this; most words per call
    uint16_t * K = nullptr, * V = nullptr; size_t ctx = 0;
    // Keys: 16 positions x 32 dims per tile [16 pairs of dims][16 positions][2]. Values: 32 positions x 16 dims [16 pairs of positions][16 dims][2].
    const uint16_t * keys(int l, int h, int p) const { return K + ((size_t) (l * KVH + h) * ctx + p) * HD; }
    const uint16_t * values(int l, int h, int p) const { return V + ((size_t) (l * KVH + h) * ctx + p) * HD; }
    template <class Alloc> void allocate(int layers, int positions, Alloc get) { ctx = positions; const size_t n = (size_t) layers * KVH * ctx * HD * 2; K = (uint16_t *) get(n); V = (uint16_t *) get(n); }

    void put(int l, int h, int p, const float * k, const float * v) {
        uint16_t * a = (uint16_t *) keys(l, h, p / 16 * 16), * b = (uint16_t *) values(l, h, p / 32 * 32); alignas(64) uint16_t kb[HD], vb[HD];
        for (int i = 0; i < HD; i += 16) { _mm256_store_si256((__m256i *) (kb + i), pack_bf16(_mm512_loadu_ps(k + i))); _mm256_store_si256((__m256i *) (vb + i), pack_bf16(_mm512_loadu_ps(v + i))); }
        for (int i = 0; i < HD; i += 2) memcpy(a + i / 32 * 512 + i % 32 / 2 * 32 + p % 16 * 2, kb + i, 4);
        for (int i = 0; i < HD; i++) b[i / 16 * 512 + p % 32 / 2 * 32 + i % 16 * 2 + p % 2] = vb[i];
    }
    // The stretch of positions that thread t of T works on for a word that sees n positions. It only depends on n, so a word gets the same result in every batch.
    static int bound(int n, int t, int T) { return (n + ROUND - 1) / ROUND * (ROUND / 32) * t / T * 32; }

    // Words 0..M-1 (at most TOGETHER) look at positions from..to-1 of key head h, but word m only at the first n[m]. from is a multiple of 32.
    // query[m]: 16 heads, each HD floats, `gap` floats from head to head
    AMXB void look(int l, int h, int M, const float * const * query, int gap, const int * n, int from, int to, Partial * const * P) const {
        alignas(64) static thread_local uint16_t q[TOGETHER][4][16][32], W[TOGETHER][Q][STRETCH]; alignas(64) static thread_local float S[TOGETHER][Q][STRETCH]; tile_shape(16);
        const __m512 f = _mm512_set1_ps(1 / std::sqrt((float) HD));
        for (int m = 0; m < M; m++) for (int i = 0; i < Q; i++) { for (int d = 0; d < HD; d += 16) _mm256_store_si256((__m256i *) &q[m][d / 32][i][d % 32], pack_bf16(_mm512_mul_ps(_mm512_loadu_ps(query[m] + (size_t) i * gap + d), f)));
            P[m]->max[h * Q + i] = -INFINITY; P[m]->sum[h * Q + i] = 0; memset(P[m]->out[h * Q + i], 0, HD * 4); }
        alignas(64) uint16_t odd[32]; for (int i = 0; i < 32; i++) odd[i] = 2 * i + 1;
        const __m512i upper = _mm512_load_si512(odd);   // the upper halves of two vectors
        for (int c = from; c < to; c += STRETCH) {
            const int size = std::min(STRETCH, to - c), kb = (size + 15) / 16, vb = (size + 31) / 32; const uint16_t * k = keys(l, h, c), * v = values(l, h, c);
            // tiles: 0, 1 word m with key blocks b, b + 1; 2, 3 word m + 1; 4, 5 the words; 6, 7 the keys
            for (int b = 0; b < kb; b += 2) for (int m = 0; m < M; m += 2) { const int o = m + 1 < M ? m + 1 : m; const uint16_t * k0 = k + (size_t) b * 16 * HD, * k1 = k0 + 16 * HD, * v0 = v + (size_t) b * 16 * HD;
                _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                for (int g = 0; g < 4; g++) {
                    if (m == 0) for (int i = g * 512; i < (g + 1) * 512; i += 32) { _mm_prefetch((const char *) (k0 + 32 * HD + i), _MM_HINT_T0); _mm_prefetch((const char *) (k1 + 32 * HD + i), _MM_HINT_T0); _mm_prefetch((const char *) (v0 + 2 * i), _MM_HINT_T1); _mm_prefetch((const char *) (v0 + 2 * i + 32), _MM_HINT_T1); }   // the next keys, and the values that belong to these
                    _tile_loadd(4, q[m][g], 64); _tile_loadd(6, k0 + g * 512, 64); _tile_loadd(7, k1 + g * 512, 64); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); if (o > m) { _tile_loadd(5, q[o][g], 64); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); } }
                _tile_stored(0, S[m][0] + b * 16, STRETCH * 4); _tile_stored(1, S[m][0] + b * 16 + 16, STRETCH * 4); if (o > m) { _tile_stored(2, S[o][0] + b * 16, STRETCH * 4); _tile_stored(3, S[o][0] + b * 16 + 16, STRETCH * 4); } }
            for (int m = 0; m < M; m++) { tape.idle(32); const int seen = std::min(size, n[m] - c); if (seen <= 0) { memset(W[m], 0, sizeof W[m]); continue; } const int full = seen / 16; const __mmask16 rest = (1u << seen % 16) - 1;
                for (int i = 0; i < Q; i++) { const float * s = S[m][i]; uint16_t * w = W[m][i]; float & top = P[m]->max[h * Q + i], & all = P[m]->sum[h * Q + i];
                    __m512 mx = _mm512_set1_ps(-INFINITY); for (int b = 0; b < full; b++) mx = _mm512_max_ps(mx, _mm512_load_ps(s + b * 16)); if (rest) mx = _mm512_mask_max_ps(mx, rest, mx, _mm512_load_ps(s + full * 16));
                    const float here = _mm512_reduce_max_ps(mx); if (here > top) { const float r = std::exp(top - here); top = here; all *= r; float * o = P[m]->out[h * Q + i]; for (int d = 0; d < HD; d += 16) _mm512_store_ps(o + d, _mm512_mul_ps(_mm512_load_ps(o + d), _mm512_set1_ps(r))); }
                    const __m512 t = _mm512_set1_ps(top); __m512 sum = _mm512_setzero_ps(); int b = 0;
                    for (; b + 1 < full; b += 2) { const __m512 p = weight_ps(_mm512_sub_ps(_mm512_load_ps(s + b * 16), t)), q = weight_ps(_mm512_sub_ps(_mm512_load_ps(s + b * 16 + 16), t)); sum = _mm512_add_ps(sum, _mm512_add_ps(p, q)); _mm512_store_si512(w + b * 16, _mm512_permutex2var_epi16(to_bf16(p), upper, to_bf16(q))); }
                    for (; b < full; b++) { const __m512 p = weight_ps(_mm512_sub_ps(_mm512_load_ps(s + b * 16), t)); sum = _mm512_add_ps(sum, p); _mm256_store_si256((__m256i *) (w + b * 16), pack_bf16(p)); }
                    if (rest) { const __m512 p = _mm512_maskz_mov_ps(rest, weight_ps(_mm512_sub_ps(_mm512_load_ps(s + b * 16), t))); sum = _mm512_add_ps(sum, p); _mm256_store_si256((__m256i *) (w + b * 16), pack_bf16(p)); b++; }
                    for (; b < vb * 2; b++) _mm256_store_si256((__m256i *) (w + b * 16), _mm256_setzero_si256());
                    all += _mm512_reduce_add_ps(sum); } }
            // tiles: 0, 1 word m with dims d, d + 1; 2, 3 word m + 1; 4, 5 the weights; 6, 7 the values
            for (int m = 0; m < M; m += 2) { tape.idle(32); const int o = m + 1 < M ? m + 1 : m; float * a = P[m]->out[h * Q], * z = P[o]->out[h * Q];
                for (int d = 0; d < HD / 16; d += 2) {
                    _tile_loadd(0, a + d * 16, HD * 4); _tile_loadd(1, a + d * 16 + 16, HD * 4); if (o > m) { _tile_loadd(2, z + d * 16, HD * 4); _tile_loadd(3, z + d * 16 + 16, HD * 4); }
                    for (int b = 0; b < vb; b++) { const uint16_t * x = v + (size_t) b * 32 * HD + d * 512; _tile_loadd(4, W[m][0] + b * 32, STRETCH * 2); _tile_loadd(6, x, 64); _tile_loadd(7, x + 512, 64); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); if (o > m) { _tile_loadd(5, W[o][0] + b * 32, STRETCH * 2); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); } }
                    _tile_stored(0, a + d * 16, HD * 4); _tile_stored(1, a + d * 16 + 16, HD * 4); if (o > m) { _tile_stored(2, z + d * 16, HD * 4); _tile_stored(3, z + d * 16 + 16, HD * 4); }
                } }
        }
    }
};
