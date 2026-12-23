// Quantizes a matrix so that the error on real inputs is small (GPTQ), with free levels and searched scales.
//
// H = sum of x x^T over calibration inputs = L L^T. For one row with error e (original minus quantized),
// the output error is |L^T e|^2 = sum over i of (sum over j >= i of L[j][i] e[j])^2. Columns are fixed from last to
// first, and each one makes up for the errors of the columns after it.
#pragma once
#include "trellis.h"
#include <omp.h>

struct Nearest {   // rounds a value in -127..127 to the nearest level
    __m512i val[4]; uint8_t code[256];
    explicit Nearest(const Levels & l) {
        alignas(64) uint8_t v[256]; const int n = 1 << l.bits;
        for (int i = 0; i < 256; i++) { int best = 0; for (int k = 1; k < n; k++) if (std::abs(i - 128 - l.c[k]) < std::abs(i - 128 - l.c[best])) best = k; code[i] = best; v[i] = (uint8_t) l.c[best]; }
        for (int k = 0; k < 4; k++) val[k] = _mm512_load_si512(v + 64 * k);
    }
    __m512 operator()(__m512 x, __m512i & idx) const {
        const __m512 m = _mm512_set1_ps(127);
        x = _mm512_min_ps(_mm512_max_ps(x, _mm512_sub_ps(_mm512_setzero_ps(), m)), m);
        idx = _mm512_add_epi32(_mm512_cvtps_epi32(x), _mm512_set1_epi32(128));
        __m512i lo = _mm512_permutex2var_epi8(val[0], idx, val[1]), hi = _mm512_permutex2var_epi8(val[2], idx, val[3]);
        __m512i v = _mm512_mask_blend_epi32(_mm512_test_epi32_mask(idx, _mm512_set1_epi32(128)), lo, hi);
        return _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 24), 24));
    }
};

constexpr int TRIES = 12;   // scales tried per row and group: 8 far apart, then 4 around the best, in steps of the 8-bit scale code
inline int first_step(int i) { return 4 * i - 14; }
inline int second_step(int i) { return i < 2 ? i - 2 : i - 1; }

// Levels for the trellis code: alternates between the best scales and paths, and the averages of what each window got
inline Levels fit_trellis(const float * w, size_t rows, size_t cols, int bits, int rounds = 8) {
    double T[64], big = 0; for (int i = 0; i < 64; i++) { T[i] = start_levels(bits)[i]; big = std::max(big, std::fabs(T[i])); } for (auto & t : T) t *= 127 / big;
    double spread = big / 127; const size_t total = rows * (cols / G), want = std::min<size_t>(total, 8000); std::vector<float> I(G * G, 0.f); for (int i = 0; i < G; i++) I[i * G + i] = 1;
    for (int it = 0; it < rounds; it++) {
        float f[64]; for (int i = 0; i < 64; i++) f[i] = std::lrint(T[i]); const Trellis tr(bits, f); std::vector<double> num(64, 0), den(64, 0); double sum = 0, count = 0;
        #pragma omp parallel reduction(+:sum, count)
        {
            std::vector<double> a(64, 0), b(64, 0);
            #pragma omp for schedule(dynamic, 64)
            for (size_t n = 0; n < want; n++) {
                const size_t k = (size_t) ((n + 0.37) * total / want); const float * p = w + k / (cols / G) * cols + k % (cols / G) * G;
                double e = 1e-20; for (int j = 0; j < G; j++) e += (double) p[j] * p[j]; const float rms = std::sqrt(e / G); float x[G], s[8], err[8]; uint8_t o[8][G]; for (int j = 0; j < G; j++) x[j] = p[j] / rms;
                for (int t = 0; t < 8; t++) s[t] = spread * (1 + 0.06f * (t - 3)); tr.many(x, I.data(), s, 8, err, o); int z = 0; for (int t = 1; t < 8; t++) if (err[t] < err[z]) z = t;
                for (int j = 0; j < G; j++) { a[o[z][j]] += s[z] * x[j]; b[o[z][j]] += s[z] * s[z]; } sum += s[z]; count++;
            }
            #pragma omp critical
            for (int i = 0; i < 64; i++) { num[i] += a[i]; den[i] += b[i]; }
        }
        double m = 0; for (int i = 0; i < 64; i++) { if (den[i] > 0) T[i] = num[i] / den[i]; m = std::max(m, std::fabs(T[i])); } for (auto & t : T) t *= 127 / m; spread = sum / count * m / 127;
    }
    Levels l; l.bits = bits; l.spread = spread; for (int i = 0; i < 64; i++) l.c[i] = (int8_t) std::lrint(T[i]); return l;
}

// Independent levels (5 and 6 bits) that fit the shape of these weights: alternates between the best scale per group and the best levels
inline Levels fit_levels(const float * w, size_t rows, size_t cols, int bits, bool uniform) {
    if (bits <= 4) return fit_trellis(w, rows, cols, bits);
    Levels l; l.bits = bits; const int n = 1 << bits;
    std::vector<double> c(n);
    for (int i = 0; i < n; i++) c[i] = uniform ? (i - n / 2) * 127.0 / (n / 2) : 127 * std::sinh(1.2 * (2.0 * i / (n - 1) - 1)) / std::sinh(1.2);
    if (!uniform) {
        std::vector<const float *> g; const size_t total = rows * (cols / G), want = 6000;
        for (size_t i = 0; i < want; i++) { size_t k = (size_t) ((i + 0.37) * total / want); g.push_back(w + (k / (cols / G)) * cols + (k % (cols / G)) * G); }
        for (int it = 0; it < 12; it++) {
            std::vector<double> num(n, 0), den(n, 0);
            #pragma omp parallel
            {
                std::vector<double> a(n, 0), b(n, 0);
                #pragma omp for
                for (size_t i = 0; i < g.size(); i++) {
                    float m = 0; for (int j = 0; j < G; j++) m = std::max(m, std::fabs(g[i][j]));
                    if (m == 0) continue;
                    double best = 1e30, bs = 0; int bk[G];
                    for (int t = 0; t < 24; t++) {
                        double s = m / 127 * (0.55 + 0.025 * t), err = 0; int k[G];
                        for (int j = 0; j < G; j++) { double x = g[i][j] / s; int q = std::lower_bound(c.begin(), c.end(), x) - c.begin(); if (q == n || (q > 0 && x - c[q - 1] < c[q] - x)) q--; k[j] = q; double d = g[i][j] - s * c[q]; err += d * d; }
                        if (err < best) { best = err; bs = s; memcpy(bk, k, sizeof k); }
                    }
                    const double nrm = 1 / (m * m);   // every group counts the same
                    for (int j = 0; j < G; j++) { a[bk[j]] += nrm * bs * g[i][j]; b[bk[j]] += nrm * bs * bs; }
                }
                #pragma omp critical
                for (int i = 0; i < n; i++) { num[i] += a[i]; den[i] += b[i]; }
            }
            for (int i = 0; i < n; i++) if (den[i] > 0) c[i] = num[i] / den[i];
            std::sort(c.begin(), c.end());
            double m = std::max(std::fabs(c[0]), std::fabs(c[n - 1])); for (auto & x : c) x *= 127 / m;
        }
    }
    for (int i = 0; i < n; i++) l.c[i] = (int8_t) std::lrint(std::max(-127.0, std::min(127.0, c[i])));
    return l;
}

// W: rows x cols. Lch: cols x cols, lower Cholesky factor of H (row j holds L[j][0..j]).
// Fills q.data and, if asked, the dequantized weights. Returns the relative error e^T H e / w^T H w.
inline double gptq(const float * W, const float * Lch, QMat & q, float * deq, double * size = nullptr) {   // size: w^T H w
    const int cols = q.cols, ng = q.groups(), ns = q.strips();
    float mx = 0;
    #pragma omp parallel for reduction(max:mx)
    for (size_t i = 0; i < (size_t) q.rows * cols; i++) mx = std::max(mx, std::fabs(W[i]));
    q.base = mx * 1.1f / 127 / 1.97f;
    std::vector<size_t> off(q.blocks() + 1, 0); for (int i = 0; i < q.blocks(); i++) off[i + 1] = off[i] + q.block_bytes(i);
    q.data.assign(off.back(), 0);
    std::vector<size_t> goff(ng + 1, 0); for (int g = 0; g < ng; g++) goff[g + 1] = goff[g] + 64 * q.bits[g];
    std::vector<Nearest> near; std::vector<Trellis> trellis; int which[7] = {}; for (int b = 2; b <= 6; b++) { which[b] = b <= 4 ? trellis.size() : near.size(); bool used = false; for (auto x : q.bits) used |= x == b; if (used) { if (b <= 4) trellis.emplace_back(q.levels[b]); else near.emplace_back(q.levels[b]); } }
    const size_t sb = q.scale_bytes(); double err = 0, ref = 0;
    #pragma omp parallel reduction(+:err, ref)
    {
        std::vector<float> buf((size_t) cols * 48 + 64); float * w = (float *) (((uintptr_t) buf.data() + 63) & ~(uintptr_t) 63); float * E = w + (size_t) cols * 16; float * P = E + (size_t) cols * 16;
        #pragma omp for schedule(dynamic)
        for (int s = 0; s < ns; s++) {
            for (int r = 0; r < 16; r++) for (int j = 0; j < cols; j++) w[j * 16 + r] = W[(size_t) (s * 16 + r) * cols + j];
            for (int g = ng - 1; g >= 0; g--) {
                const int cs = g * G, ce = cs + G, bits = q.bits[g];
                __m512 a[G]; for (int i = 0; i < G; i += 8) {
                    __m512 x[8]; for (auto & y : x) y = _mm512_setzero_ps();
                    for (int j = ce; j < cols; j++) { const __m512 e = _mm512_load_ps(E + j * 16); const float * l = Lch + (size_t) j * cols + cs + i;
                        #pragma GCC unroll 8
                        for (int k = 0; k < 8; k++) x[k] = _mm512_fmadd_ps(e, _mm512_set1_ps(l[k]), x[k]); }
                    for (int k = 0; k < 8; k++) a[i + k] = x[k];
                }
                const __m512 base = _mm512_set1_ps(q.base);
                __m512 best = _mm512_set1_ps(1e30f); __m512i bc; __m512 be[G]; uint8_t code[G][R16];
                if (bits <= 4) {
                    const Trellis & tr = trellis[which[bits]]; __m512 z = _mm512_set1_ps(1e-20f), y[G]; alignas(64) float ys[G][16], z16[16], es[G][16], se[16]; alignas(64) int32_t cs16[16];
                    for (int i = 0; i < G; i++) { const __m512 t = _mm512_fmadd_ps(a[i], _mm512_set1_ps(1 / Lch[(size_t) (cs + i) * cols + cs + i]), _mm512_load_ps(w + (cs + i) * 16)); z = _mm512_fmadd_ps(t, t, z); }
                    _mm512_store_ps(z16, _mm512_mul_ps(_mm512_sqrt_ps(_mm512_mul_ps(z, _mm512_set1_ps(1.f / G))), _mm512_set1_ps(q.levels[bits].spread)));
                    for (int i = 0; i < G; i++) { y[i] = a[i]; for (int j = i; j < G; j++) y[i] = _mm512_fmadd_ps(_mm512_load_ps(w + (cs + j) * 16), _mm512_set1_ps(Lch[(size_t) (cs + j) * cols + cs + i]), y[i]); _mm512_store_ps(ys[i], y[i]); }
                    alignas(64) float l[G * G]; for (int j = 0; j < G; j++) memcpy(l + j * G, Lch + (size_t) (cs + j) * cols + cs, G * 4);
                    for (int r = 0; r < 16; r++) {
                        float c[G], s[TRIES], er[TRIES]; int id[TRIES]; uint8_t win[TRIES][G]; for (int i = 0; i < G; i++) c[i] = ys[i][r];
                        const int c0 = _mm512_cvtsi512_si32(scale_codes(_mm512_set1_ps(z16[r] / q.base))); int b = 0;
                        for (int t = 0; t < 8; t++) { id[t] = std::min(255, std::max(0, c0 + first_step(t))); s[t] = q.base * scale_value(id[t]); } tr.many(c, l, s, 8, er, win); for (int t = 1; t < 8; t++) if (er[t] < er[b]) b = t;
                        for (int t = 8; t < 12; t++) { id[t] = std::min(255, std::max(0, id[b] + second_step(t - 8))); s[t] = q.base * scale_value(id[t]); } tr.many(c, l, s + 8, 4, er + 8, win + 8); for (int t = 8; t < 12; t++) if (er[t] < er[b]) b = t;
                        cs16[r] = id[b]; se[r] = er[b]; for (int i = 0; i < G; i++) { code[i][r] = win[b][i]; es[i][r] = w[(cs + i) * 16 + r] - s[b] * tr.T[win[b][i]]; }
                    }
                    bc = _mm512_load_si512(cs16); for (int i = 0; i < G; i++) be[i] = _mm512_load_ps(es[i]); err += _mm512_reduce_add_ps(_mm512_load_ps(se));
                } else {
                const Nearest & near_ = near[which[bits]]; __m512i bi[G];
                __m512 m = _mm512_setzero_ps();
                for (int i = 0; i < G; i++) { __m512 t = _mm512_fmadd_ps(a[i], _mm512_set1_ps(1 / Lch[(size_t) (cs + i) * cols + cs + i]), _mm512_load_ps(w + (cs + i) * 16)); m = _mm512_max_ps(m, _mm512_abs_ps(t)); }
                const __m512i c0 = scale_codes(_mm512_div_ps(_mm512_mul_ps(m, _mm512_set1_ps(1 / 127.f)), base));
                bc = c0;
                auto attempt = [&](__m512i code) {
                    code = _mm512_min_epi32(_mm512_max_epi32(code, _mm512_setzero_si512()), _mm512_set1_epi32(255));
                    const __m512 sc = _mm512_mul_ps(base, scale_values(_mm512_cvtepi32_epi8(code))), inv = _mm512_div_ps(_mm512_set1_ps(1), sc);
                    __m512 e[G], obj = _mm512_setzero_ps(); __m512i id[G];
                    for (int i = G - 1; i >= 0; i--) {
                        __m512 acc = a[i]; for (int j = i + 1; j < G; j++) acc = _mm512_fmadd_ps(e[j], _mm512_set1_ps(Lch[(size_t) (cs + j) * cols + cs + i]), acc);
                        const float lii = Lch[(size_t) (cs + i) * cols + cs + i]; const __m512 wi = _mm512_load_ps(w + (cs + i) * 16);
                        const __m512 t = _mm512_fmadd_ps(acc, _mm512_set1_ps(1 / lii), wi);
                        const __m512 v = _mm512_mul_ps(near_(_mm512_mul_ps(t, inv), id[i]), sc);
                        e[i] = _mm512_sub_ps(wi, v); const __m512 d = _mm512_mul_ps(_mm512_sub_ps(t, v), _mm512_set1_ps(lii)); obj = _mm512_fmadd_ps(d, d, obj);
                    }
                    const __mmask16 k = _mm512_cmp_ps_mask(obj, best, _CMP_LT_OQ); if (!k) return;
                    best = _mm512_mask_mov_ps(best, k, obj); bc = _mm512_mask_mov_epi32(bc, k, code);
                    for (int i = 0; i < G; i++) { be[i] = _mm512_mask_mov_ps(k == 0xffff ? e[i] : be[i], k, e[i]); bi[i] = _mm512_mask_mov_epi32(k == 0xffff ? id[i] : bi[i], k, id[i]); }
                };
                for (int i = 0; i < G; i++) { be[i] = _mm512_setzero_ps(); bi[i] = _mm512_set1_epi32(128); }
                for (int d = 3; d >= -29; d -= 4) attempt(_mm512_add_epi32(c0, _mm512_set1_epi32(d)));
                const __m512i mid = bc; for (int d : {-2, -1, 1, 2}) attempt(_mm512_add_epi32(mid, _mm512_set1_epi32(d)));
                alignas(64) int32_t tmp[16]; for (int i = 0; i < G; i++) { _mm512_store_si512(tmp, bi[i]); for (int r = 0; r < 16; r++) code[i][r] = near_.code[tmp[r]]; }
                err += _mm512_reduce_add_ps(best);
                }
                for (int i = 0; i < G; i++) _mm512_store_ps(E + (cs + i) * 16, be[i]);
                const int blk = q.order == BY_ROWS ? s : g; uint8_t * d = q.data.data() + off[blk];
                _mm_storeu_si128((__m128i *) (d + 16 * (q.order == BY_ROWS ? g : s)), _mm512_cvtepi32_epi8(bc));
                pack_group(code, bits, d + sb + (q.order == BY_ROWS ? goff[g] : (size_t) s * 64 * bits));
            }
            if (deq) for (int r = 0; r < 16; r++) for (int j = 0; j < cols; j++) deq[(size_t) (s * 16 + r) * cols + j] = w[j * 16 + r] - E[j * 16 + r];
            // w^T H w for the relative error: |L^T w|^2 on one row per strip
            if (s % 8 == 0) { double z = 0; for (int i = 0; i < cols; i++) P[i] = 0; for (int j = 0; j < cols; j++) { const float x = w[j * 16]; const float * l = Lch + (size_t) j * cols; for (int i = 0; i <= j; i++) P[i] += l[i] * x; } for (int i = 0; i < cols; i++) z += (double) P[i] * P[i]; ref += z * 16 * std::min(8, ns - s); }
        }
    }
    if (size) *size = ref;
    return err / ref;
}

inline void dequantize(const QMat & q, float * W) {
    std::vector<size_t> off(q.blocks() + 1, 0); for (int i = 0; i < q.blocks(); i++) off[i + 1] = off[i] + q.block_bytes(i);
    std::vector<size_t> goff(q.groups() + 1, 0); for (int g = 0; g < q.groups(); g++) goff[g + 1] = goff[g] + 64 * q.bits[g];
    #pragma omp parallel for
    for (int s = 0; s < q.strips(); s++) for (int g = 0; g < q.groups(); g++) {
        const bool br = q.order == BY_ROWS; const uint8_t * d = q.data.data() + off[br ? s : g]; const uint8_t * sc = d + 16 * (br ? g : s);
        uint8_t code[G][R16]; unpack_group(d + q.scale_bytes() + (br ? goff[g] : (size_t) s * 64 * q.bits[g]), q.bits[g], code);
        for (int i = 0; i < G; i++) for (int r = 0; r < 16; r++) W[(size_t) (s * 16 + r) * q.cols + g * G + i] = q.base * scale_value(sc[r]) * q.levels[q.bits[g]].c[code[i][r]];
    }
}
