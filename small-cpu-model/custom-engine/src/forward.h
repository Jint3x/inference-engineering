// Reference forward pass, one layer at a time over the whole token set, with the original BF16 weights.
#pragma once
#include "model.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <immintrin.h>
#include <malloc.h>
#include <mkl.h>
#include <numeric>
#include <omp.h>

// Vectors that skip the zero fill, and memory that is kept for reuse: both matter with hundreds of 16 MB buffers
template <class T> struct NoInit : std::allocator<T> {
    template <class U> struct rebind { using other = NoInit<U>; };
    template <class U, class... A> void construct(U * p, A &&... a) { if constexpr (sizeof...(A) == 0) ::new ((void *) p) U; else ::new ((void *) p) U(std::forward<A>(a)...); }
};
using Buf = std::vector<float, NoInit<float>>;
using Buf16 = std::vector<uint16_t, NoInit<uint16_t>>;
static const bool keep_memory = [] { mallopt(M_MMAP_THRESHOLD, 1 << 30); mallopt(M_TRIM_THRESHOLD, 2047 << 20); mallopt(M_TOP_PAD, 256 << 20); return true; }();

// x split into two BF16 parts keeps about 16 bits of precision, close to float activations
struct Split { Buf16 hi, lo; };
inline void split(const float * x, size_t n, Split & s, bool both = true) {
    s.hi.resize(n); if (both) s.lo.resize(n);
    #pragma omp parallel for
    for (size_t b = 0; b < n; b += 4096)
        for (size_t i = b; i < std::min(n, b + 4096); i += 16) {
            __mmask16 m = n - i >= 16 ? 0xffff : (1u << (n - i)) - 1;
            __m512 v = _mm512_maskz_loadu_ps(m, x + i);
            __m256i h = (__m256i) _mm512_cvtneps_pbh(v);
            __m512 hf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
            __m256i l = (__m256i) _mm512_cvtneps_pbh(_mm512_sub_ps(v, hf));
            _mm256_mask_storeu_epi16(s.hi.data() + i, m, h);
            if (both) _mm256_mask_storeu_epi16(s.lo.data() + i, m, l);
        }
}
// y[n x out] = x[n x in] * w[out x in]^T
inline void mul(const Split & x, int n, const uint16_t * w, int out, int in, float * y, bool precise = true) {
    if (n == 0) return;
    cblas_gemm_bf16bf16f32(CblasRowMajor, CblasNoTrans, CblasTrans, n, out, in, 1, x.hi.data(), in, w, in, 0, y, out);
    if (precise) cblas_gemm_bf16bf16f32(CblasRowMajor, CblasNoTrans, CblasTrans, n, out, in, 1, x.lo.data(), in, w, in, 1, y, out);
}

inline void rmsnorm(const float * x, int n, const uint16_t * w, float * y) {
    float g[D]; for (int i = 0; i < D; i++) g[i] = bf16_to_float(w[i]);
    #pragma omp parallel for
    for (int t = 0; t < n; t++) {
        const float * a = x + (size_t) t * D; float * b = y + (size_t) t * D;
        double s = 0; for (int i = 0; i < D; i++) s += (double) a[i] * a[i];
        float r = 1.f / std::sqrt((float) (s / D) + EPS);
        for (int i = 0; i < D; i++) b[i] = a[i] * r * g[i];
    }
}

inline void rope(float * v, int pos) {   // HF layout: pairs are (i, i + 64)
    static const std::vector<double> freq = [] { std::vector<double> f(HD / 2); for (int i = 0; i < HD / 2; i++) f[i] = std::pow(ROPE_THETA, -2.0 * i / HD); return f; }();
    for (int i = 0; i < HD / 2; i++) {
        float c = std::cos(pos * freq[i]), s = std::sin(pos * freq[i]);
        float a = v[i], b = v[i + HD / 2];
        v[i] = a * c - b * s; v[i + HD / 2] = b * c + a * s;
    }
}

struct Hooks {
    std::function<void(int layer, const float * x, int n)> attn_in;       // input of q, gate, k, v
    std::function<void(int layer, const float * x, int n)> attn_out_in;   // input of o_proj (4096 wide)
    std::function<void(int layer, const float * x, int n, const std::vector<std::vector<int>> & rows, const std::vector<std::vector<float>> & weight)> ffn_in;
    std::function<void(int layer, int expert, const float * x, const float * h, int n)> expert;  // expert -1 is the shared one (or the dense layer)
};

struct Forward {
    const Weights & w; int seq_len; Hooks hooks; bool precise = true;
    void embed(const std::vector<int32_t> & tok, Buf & x) {
        x.resize(tok.size() * D); const uint16_t * e = w.bf16("model.embed_tokens.weight");
        #pragma omp parallel for
        for (size_t t = 0; t < tok.size(); t++) for (int i = 0; i < D; i++) x[t * D + i] = bf16_to_float(e[(size_t) tok[t] * D + i]);
    }
    void attention(int l, const float * xn, int n, float * out) {   // n = whole sequences
        Split s; split(xn, (size_t) n * D, s, precise);
        Buf qg((size_t) n * 2 * QD), k((size_t) n * KD), v((size_t) n * KD), a((size_t) n * QD);
        mul(s, n, w.bf16(Weights::layer(l, "self_attn.q_proj.weight")), 2 * QD, D, qg.data(), precise);
        mul(s, n, w.bf16(Weights::layer(l, "self_attn.k_proj.weight")), KD, D, k.data(), precise);
        mul(s, n, w.bf16(Weights::layer(l, "self_attn.v_proj.weight")), KD, D, v.data(), precise);
        const int L = seq_len;
        #pragma omp parallel for collapse(2) schedule(dynamic)
        for (int q = 0; q < n / L; q++) for (int h = 0; h < HEADS; h++) {
            const int kv = h / (HEADS / KVH);
            std::vector<float> Q(L * HD), K(L * HD), V(L * HD), S(L * L), O(L * HD);
            for (int t = 0; t < L; t++) {
                size_t r = (size_t) q * L + t;
                memcpy(&Q[t * HD], &qg[r * 2 * QD + h * 2 * HD], HD * 4);
                memcpy(&K[t * HD], &k[r * KD + kv * HD], HD * 4);
                memcpy(&V[t * HD], &v[r * KD + kv * HD], HD * 4);
                rope(&Q[t * HD], t); rope(&K[t * HD], t);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, L, L, HD, 1 / std::sqrt((float) HD), Q.data(), HD, K.data(), HD, 0, S.data(), L);
            for (int t = 0; t < L; t++) {
                float * z = &S[t * L]; float m = z[0]; for (int j = 1; j <= t; j++) m = std::max(m, z[j]);
                double sum = 0; for (int j = 0; j <= t; j++) { z[j] = std::exp(z[j] - m); sum += z[j]; }
                for (int j = 0; j <= t; j++) z[j] /= sum;
                for (int j = t + 1; j < L; j++) z[j] = 0;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, L, HD, L, 1, S.data(), L, V.data(), HD, 0, O.data(), HD);
            for (int t = 0; t < L; t++) {
                size_t r = (size_t) q * L + t;
                const float * g = &qg[r * 2 * QD + h * 2 * HD + HD]; float * o = &a[r * QD + h * HD];
                for (int i = 0; i < HD; i++) o[i] = O[t * HD + i] / (1 + std::exp(-g[i]));
            }
        }
        if (hooks.attn_out_in) hooks.attn_out_in(l, a.data(), n);
        Split so; split(a.data(), (size_t) n * QD, so, precise);
        mul(so, n, w.bf16(Weights::layer(l, "self_attn.o_proj.weight")), D, QD, out, precise);
    }
    void mlp(const Split & s, int n, const uint16_t * gate, const uint16_t * up, const uint16_t * down, int H, float * out, int l, int e, const float * x) {
        if (n == 0) return;
        Buf g((size_t) n * H), u((size_t) n * H);
        mul(s, n, gate, H, D, g.data(), precise); mul(s, n, up, H, D, u.data(), precise);
        #pragma omp parallel for
        for (int t = 0; t < n; t++) for (int i = 0; i < H; i++) { float & a = g[(size_t) t * H + i]; a = a / (1 + std::exp(-a)) * u[(size_t) t * H + i]; }
        if (hooks.expert) hooks.expert(l, e, x, g.data(), n);
        Split h; split(g.data(), (size_t) n * H, h, precise);
        mul(h, n, down, D, H, out, precise);
    }
    // Which experts each token uses, and with which weight
    void route(int l, const float * x, int n, std::vector<std::vector<int>> & rows, std::vector<std::vector<float>> & weight) {
        const uint16_t * gw = w.bf16(Weights::layer(l, "mlp.gate.weight"));
        const float * bias = (const float *) w.get(Weights::layer(l, "mlp.gate.e_score_correction_bias")).data;
        Buf G((size_t) EXPERTS * D), z((size_t) n * EXPERTS); for (size_t i = 0; i < G.size(); i++) G[i] = bf16_to_float(gw[i]);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, EXPERTS, D, 1, x, D, G.data(), D, 0, z.data(), EXPERTS);
        rows.assign(EXPERTS, {}); weight.assign(EXPERTS, {});
        for (int t = 0; t < n; t++) {
            float s[EXPERTS]; int id[EXPERTS]; for (int e = 0; e < EXPERTS; e++) { s[e] = 1 / (1 + std::exp(-z[(size_t) t * EXPERTS + e])); id[e] = e; }
            std::partial_sort(id, id + TOPK, id + EXPERTS, [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
            float sum = 0; for (int i = 0; i < TOPK; i++) sum += s[id[i]];
            for (int i = 0; i < TOPK; i++) { rows[id[i]].push_back(t); weight[id[i]].push_back(s[id[i]] / (sum + 1e-20f) * ROUTE_SCALE); }
        }
    }
    void layer(int l, Buf & x) {
        const int n = x.size() / D; Buf xn(x.size()), y(x.size());
        rmsnorm(x.data(), n, w.bf16(Weights::layer(l, "input_layernorm.weight")), xn.data());
        if (hooks.attn_in) hooks.attn_in(l, xn.data(), n);
        const int step = std::max(1, 4096 / seq_len) * seq_len;
        for (int t = 0; t < n; t += step) attention(l, &xn[(size_t) t * D], std::min(step, n - t), &y[(size_t) t * D]);
        #pragma omp parallel for
        for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
        rmsnorm(x.data(), n, w.bf16(Weights::layer(l, "post_attention_layernorm.weight")), xn.data());
        if (l == 0) {
            for (int t = 0; t < n; t += step) {
                int m = std::min(step, n - t); Split s; split(&xn[(size_t) t * D], (size_t) m * D, s, precise);
                mlp(s, m, w.bf16(Weights::layer(l, "mlp.gate_proj.weight")), w.bf16(Weights::layer(l, "mlp.up_proj.weight")), w.bf16(Weights::layer(l, "mlp.down_proj.weight")), DENSE_H, &y[(size_t) t * D], l, -1, &xn[(size_t) t * D]);
            }
        } else {
            std::vector<std::vector<int>> rows; std::vector<std::vector<float>> weight; route(l, xn.data(), n, rows, weight);
            if (hooks.ffn_in) hooks.ffn_in(l, xn.data(), n, rows, weight);
            for (int t = 0; t < n; t += step) {
                int m = std::min(step, n - t); Split s; split(&xn[(size_t) t * D], (size_t) m * D, s, precise);
                mlp(s, m, w.bf16(Weights::layer(l, "mlp.shared_experts.gate_proj.weight")), w.bf16(Weights::layer(l, "mlp.shared_experts.up_proj.weight")), w.bf16(Weights::layer(l, "mlp.shared_experts.down_proj.weight")), EH, &y[(size_t) t * D], l, -1, &xn[(size_t) t * D]);
            }
            for (int e = 0; e < EXPERTS; e++) {
                const int m = rows[e].size(); if (!m) continue;
                Buf a((size_t) m * D), o((size_t) m * D);
                #pragma omp parallel for
                for (int i = 0; i < m; i++) memcpy(&a[(size_t) i * D], &xn[(size_t) rows[e][i] * D], D * 4);
                Split s; split(a.data(), a.size(), s, precise);
                mlp(s, m, w.bf16(Weights::expert(l, e, "gate_proj")), w.bf16(Weights::expert(l, e, "up_proj")), w.bf16(Weights::expert(l, e, "down_proj")), EH, o.data(), l, e, a.data());
                #pragma omp parallel for
                for (int i = 0; i < m; i++) { float * d = &y[(size_t) rows[e][i] * D]; const float c = weight[e][i], * b = &o[(size_t) i * D]; for (int j = 0; j < D; j++) d[j] += c * b[j]; }
            }
        }
        #pragma omp parallel for
        for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
    }
    void final_norm(Buf & x) { Buf y(x.size()); rmsnorm(x.data(), x.size() / D, w.bf16("model.norm.weight"), y.data()); x.swap(y); }
    void logits(const float * h, int n, float * z) { Split s; split(h, (size_t) n * D, s); mul(s, n, w.bf16("lm_head.weight"), VOCAB, D, z, true); }
};
