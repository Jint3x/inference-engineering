// Trellis-coded quantization for the packed format. In a row, each weight picks its value from 64 levels with a 6-bit
// window: its own K bits, then the bits of the columns after it. The columns are fixed from last to first, so the
// window is "state x 2^K + new bits", and the search keeps the best path into each state, with that path's own errors.
#pragma once
#include "qformat.h"
#include <algorithm>
#include <cmath>
#include <vector>

struct Trellis {
    int K, S, P; __m512 t[16], lv[4]; __m512i from_[16]; float T[64];   // S states, P = 16 / S scales tried at once: lane = scale * S + state
    Trellis(int bits, const float * levels) {
        K = bits; S = 64 >> K; P = 16 / S; memcpy(T, levels, 256); for (int h = 0; h < 4; h++) lv[h] = _mm512_loadu_ps(T + 16 * h);
        for (int u = 0; u < 1 << K; u++) { alignas(64) float a[16]; alignas(64) int32_t p[16]; for (int i = 0; i < 16; i++) { const int w = u * S + i % S; a[i] = T[w]; p[i] = i / S * S + (w >> K); } t[u] = _mm512_load_ps(a); from_[u] = _mm512_load_si512(p); }
    }
    static std::vector<float> floats(const Levels & l) { return std::vector<float>(l.c, l.c + 64); }
    explicit Trellis(const Levels & l) : Trellis(l.bits, floats(l).data()) {}
    // One row of a group. The error of column i is c[i] - sum over j >= i of value[j] * L[j][i]; l[j * G + i] = L[j][i].
    // Tries P scales, writes the windows of each and its squared error.
    template <int K_> inline void run(const float * c, const float * l, const float * scale, float * err, uint8_t (*window)[G]) const {
        constexpr int U = 1 << K_, S_ = 64 >> K_; __m512 r[G]; for (int i = 0; i < G; i++) r[i] = _mm512_set1_ps(c[i]);
        alignas(64) float s16[16], start[16]; for (int i = 0; i < 16; i++) { s16[i] = scale[i / S_]; start[i] = i % S_ ? 1e30f : 0; }
        const __m512 sc = _mm512_load_ps(s16); __m512 cost = _mm512_load_ps(start); alignas(64) int32_t back[G][16];
        for (int i = G - 1; i >= 0; i--) {
            const __m512 ls = _mm512_mul_ps(sc, _mm512_set1_ps(l[i * G + i])), x = r[i]; __m512 best; __m512i from, win = _mm512_setzero_si512();
            { const __m512 d = _mm512_fnmadd_ps(t[0], ls, _mm512_permutexvar_ps(from_[0], x)); best = _mm512_fmadd_ps(d, d, _mm512_permutexvar_ps(from_[0], cost)); }
            #pragma GCC unroll 16
            for (int u = 1; u < U; u++) {
                const __m512 d = _mm512_fnmadd_ps(t[u], ls, _mm512_permutexvar_ps(from_[u], x)), e = _mm512_fmadd_ps(d, d, _mm512_permutexvar_ps(from_[u], cost));
                const __mmask16 k = _mm512_cmp_ps_mask(e, best, _CMP_LT_OQ); best = _mm512_min_ps(e, best); win = _mm512_mask_mov_epi32(win, k, _mm512_set1_epi32(u));
            }
            // window = u * S + state, came from state window >> K
            const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), st = _mm512_and_si512(lane, _mm512_set1_epi32(S_ - 1));
            win = _mm512_or_si512(_mm512_slli_epi32(win, 6 - K_), st); from = _mm512_or_si512(_mm512_andnot_si512(_mm512_set1_epi32(S_ - 1), lane), _mm512_srli_epi32(win, K_));
            _mm512_store_si512(back[i], win); cost = best;
            const __m512 v = _mm512_mul_ps(_mm512_mask_blend_ps(_mm512_test_epi32_mask(win, _mm512_set1_epi32(32)), _mm512_permutex2var_ps(lv[0], win, lv[1]), _mm512_permutex2var_ps(lv[2], win, lv[3])), sc);
            const float * li = l + i * G; for (int j = 0; j < i; j++) r[j] = _mm512_fnmadd_ps(v, _mm512_set1_ps(li[j]), _mm512_permutexvar_ps(from, r[j]));
        }
        alignas(64) float end[16]; _mm512_store_ps(end, cost);
        for (int p = 0; p < 16 / S_; p++) { int s = 0; for (int i = 1; i < S_; i++) if (end[p * S_ + i] < end[p * S_ + s]) s = i; err[p] = end[p * S_ + s]; for (int i = 0; i < G; i++) { window[p][i] = back[i][p * S_ + s]; s = window[p][i] >> K_; } }
    }
    inline void many(const float * c, const float * l, const float * scale, int n, float * err, uint8_t (*window)[G]) const {   // n: a multiple of P
        for (int i = 0; i < n; i += P) { if (K == 2) run<2>(c, l, scale + i, err + i, window + i); else if (K == 3) run<3>(c, l, scale + i, err + i, window + i); else run<4>(c, l, scale + i, err + i, window + i); }
    }
};

// Starting levels, in standard deviations of a normal source (found by random restarts of path + averages)
inline const float * start_levels(int bits) {
    static const float t2[64] = {-1.768,0.09419,-0.7391,1.174,-1.256,0.2566,-0.5286,1.181,-0.9056,0.6154,-0.0861,1.62,-0.8074,1.072,0.1317,2.47,-1.968,0.05424,-0.8331,0.7581,-1.439,0.2918,-0.4702,1.048,-1.587,-0.09083,-0.6223,1.219,-1.093,0.8424,-0.1036,1.827,-0.6538,1.198,0.2888,2.531,-0.696,0.8067,-0.01854,1.967,-2.649,-0.2677,-1.39,0.4168,-2.129,-0.1484,-1.024,0.54,-1.216,0.4691,-0.4149,1.445,-0.6003,0.9191,0.1877,1.964,-0.9288,0.5511,-0.008287,1.594,-2.005,0.0643,-0.9072,0.7616,}, t3[64] = {-2.043,0.1212,-1.184,0.5691,-0.7351,1.109,-0.3314,1.61,-1.337,0.5841,-0.6994,0.9577,-0.3049,1.592,0.09836,2.905,-1.387,0.473,-0.832,0.9294,-0.337,1.835,-0.001168,2.67,-1.892,0.1139,-1.197,0.4865,-0.7316,1.088,-0.275,2.013,-2.896,-0.2097,-1.739,0.2259,-1.155,0.7161,-0.6832,1.418,-2.631,-0.1307,-1.552,0.2657,-0.9977,0.809,-0.577,1.449,-2.048,0.08936,-1.362,0.5131,-0.8249,1.151,-0.315,2.082,-1.761,0.3773,-1.181,0.826,-0.6362,1.44,-0.1039,2.383,}, t4[64] = {-2.403,-1.591,-1.227,-0.9247,-0.6896,-0.4533,-0.1979,-0.0279,0.1634,0.3824,0.6416,0.8847,1.201,1.491,1.926,2.675,-2.824,-1.891,-1.409,-1.168,-0.8713,-0.6661,-0.3828,-0.1773,0.04457,0.2359,0.4666,0.7328,0.9793,1.281,1.679,2.194,-2.15,-1.604,-1.252,-0.9413,-0.6953,-0.4071,-0.1597,0.03425,0.2311,0.4642,0.6653,0.9113,1.234,1.528,1.975,3.039,-3.385,-1.888,-1.47,-1.19,-0.9346,-0.6607,-0.4309,-0.2528,-0.005549,0.2056,0.4352,0.6754,0.9791,1.272,1.656,2.289,};
    return bits == 2 ? t2 : bits == 3 ? t3 : t4;
}
