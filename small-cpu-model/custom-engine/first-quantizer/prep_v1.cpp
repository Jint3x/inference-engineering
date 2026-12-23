// Quantizes the original weights layer by layer and measures the loss against the original model.
// prep WEIGHTS_DIR CALIB_TOKENS CALIB_SEQ OUT_FILE [key=value ...]
//   bits:  attn=4 (q and gate) kv=4 out=4 exp=4 down=4 shared=4 dense=4 head=4
//   other: method=gptq|plain levels=fitted|even layers=28 damp=0.01 eval=NAME:SEQ (NAME.bin and NAME.hidden, repeatable)
#include "forward.h"
#include "gptq.h"
#include <map>

struct Eval { std::string name; int L; std::vector<int32_t> tok; Buf x, ref; };

int main(int c, char ** v) {
    Weights w(v[1]); auto calib = read_tokens(v[2]); const int CL = atoi(v[3]); calib.resize(calib.size() / CL * CL);
    std::map<std::string, std::string> o{{"attn", "4"}, {"kv", "4"}, {"out", "4"}, {"exp", "4"}, {"down", "4"}, {"shared", "4"}, {"dense", "4"}, {"head", "4"}, {"method", "gptq"}, {"levels", "fitted"}, {"layers", "28"}, {"damp", "0.01"}};
    std::vector<Eval> evals;
    for (int i = 5; i < c; i++) {
        std::string a = v[i], k = a.substr(0, a.find('=')), x = a.substr(a.find('=') + 1);
        if (k == "eval") { Eval e; e.name = x.substr(0, x.rfind(':')); e.L = atoi(x.substr(x.rfind(':') + 1).c_str()); e.tok = read_tokens((e.name + ".bin").c_str()); e.ref.resize(e.tok.size() * D); FILE * f = fopen((e.name + ".hidden").c_str(), "rb"); if (!f || fread(e.ref.data(), 4, e.ref.size(), f) != e.ref.size()) { fprintf(stderr, "bad %s.hidden\n", e.name.c_str()); return 1; } fclose(f); evals.push_back(e); }
        else if (!o.count(k)) { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; } else o[k] = x;
    }
    auto bits = [&](const char * k) { return atoi(o[k].c_str()); };
    const bool plain = o["method"] == "plain", even = o["levels"] == "even"; const float damp = atof(o["damp"].c_str()); const int layers = bits("layers");
    FILE * out = std::string(v[4]) == "-" ? nullptr : fopen(v[4], "wb"); size_t total = 0;

    Weights qw = w;                                  // same tensors, replaced by dequantized ones
    std::map<std::string, std::vector<uint16_t>> store;
    auto to_float = [](const uint16_t * b, size_t n) { Buf f(n);
        #pragma omp parallel for
        for (size_t i = 0; i < n; i++) f[i] = bf16_to_float(b[i]); return f; };
    std::map<std::string, std::pair<double, int>> errs;
    // H is destroyed. rows may be a concatenation of several tensors.
    auto quantize = [&](const std::string & name, const Buf & W, int rows, int cols, Order order, int b, Buf & H, float extra, const Levels & lv, Buf & deq) {
        double tr = 0; for (int i = 0; i < cols; i++) tr += H[(size_t) i * cols + i];
        const float add = std::max(damp * (float) (tr / cols), 1e-8f);
        for (int i = 0; i < cols; i++) { float & d = H[(size_t) i * cols + i]; d += add + extra * d; }
        if (plain) { for (int i = 0; i < cols; i++) for (int j = 0; j < cols; j++) H[(size_t) i * cols + j] = i == j ? std::sqrt(H[(size_t) i * cols + i]) : 0; }
        else { if (LAPACKE_spotrf(LAPACK_ROW_MAJOR, 'L', cols, H.data(), cols)) { fprintf(stderr, "cholesky failed for %s\n", name.c_str()); exit(1); }
            #pragma omp parallel for
            for (int i = 0; i < cols; i++) memset(&H[(size_t) i * cols + i + 1], 0, (cols - 1 - i) * 4ul); }
        QMat q; q.rows = rows; q.cols = cols; q.order = order; q.bits.assign(cols / G, b); q.levels[b] = lv; deq.resize(W.size());
        const double e = gptq(W.data(), H.data(), q, deq.data()); total += q.data.size(); if (out) q.write(out, name); return e;
    };
    auto keep = [&](const std::string & tensor, const float * f, size_t n, std::vector<int64_t> shape) {   // dequantized weights go back in as BF16
        auto & b = store[tensor]; b.resize(n);
        #pragma omp parallel for
        for (size_t i = 0; i < n; i += 16) _mm256_storeu_si256((__m256i *) &b[i], (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(f + i)));
        qw.t[tensor] = Tensor{(const uint8_t *) b.data(), "BF16", shape, n * 2};
    };
    auto gram = [](const float * x, int n, int cols, const float * weight, Buf & H) {   // H += x^T diag(weight^2) x
        std::vector<MKL_BF16> b((size_t) n * cols);
        #pragma omp parallel for
        for (int i = 0; i < n; i++) for (int j = 0; j < cols; j += 16) _mm256_storeu_si256((__m256i *) &b[(size_t) i * cols + j], (__m256i) _mm512_cvtneps_pbh(_mm512_mul_ps(_mm512_loadu_ps(x + (size_t) i * cols + j), _mm512_set1_ps(weight ? weight[i] : 1))));
        cblas_gemm_bf16bf16f32(CblasRowMajor, CblasTrans, CblasNoTrans, cols, cols, n, 1, b.data(), cols, b.data(), cols, 1, H.data(), cols);
    };

    Forward f{w, CL, {}, false}; Buf x; f.embed(calib, x); const int n = calib.size();
    for (auto & e : evals) { Forward g{w, e.L}; g.embed(e.tok, e.x); }
    Buf Hx, Ho, Hh, Hs; const std::vector<std::vector<float>> * route_w = nullptr; Levels lv_in, lv_down; std::vector<double> ex_err; double t_h = 0, t_q = 0;
    f.hooks.attn_in = [&](int, const float * a, int m) { Hx.assign((size_t) D * D, 0); gram(a, m, D, nullptr, Hx); };
    f.hooks.attn_out_in = [&](int, const float * a, int m) { if (Ho.empty()) Ho.assign((size_t) QD * QD, 0); gram(a, m, QD, nullptr, Ho); };
    f.hooks.ffn_in = [&](int l, const float * a, int m, const std::vector<std::vector<int>> &, const std::vector<std::vector<float>> & weight) {
        route_w = &weight; Hs.assign((size_t) D * D, 0); gram(a, m, D, nullptr, Hs);
        Buf s, d; for (int e = 0; e < EXPERTS; e += 16) { auto a1 = to_float(w.bf16(Weights::expert(l, e, "gate_proj")), (size_t) EH * D), b1 = to_float(w.bf16(Weights::expert(l, e, "down_proj")), (size_t) EH * D); s.insert(s.end(), a1.begin(), a1.end()); d.insert(d.end(), b1.begin(), b1.end()); }
        lv_in = fit_levels(s.data(), s.size() / D, D, bits("exp"), even); lv_down = fit_levels(d.data(), d.size() / EH, EH, bits("down"), even);
    };
    auto quant_mlp = [&](int l, const std::string & name, const std::string & prefix, int H, Buf & Hin, Buf & Hhid, float extra, int bi, int bd, const Levels & a, const Levels & b) {
        Buf W = to_float(w.bf16(prefix + "gate_proj.weight"), (size_t) H * D), U = to_float(w.bf16(prefix + "up_proj.weight"), (size_t) H * D), dq; W.insert(W.end(), U.begin(), U.end()); (void) l;
        double e1 = quantize(name + ".in", W, 2 * H, D, BY_ROWS, bi, Hin, 0, a, dq);
        keep(prefix + "gate_proj.weight", dq.data(), (size_t) H * D, {H, D}); keep(prefix + "up_proj.weight", dq.data() + (size_t) H * D, (size_t) H * D, {H, D});
        Buf Dn = to_float(w.bf16(prefix + "down_proj.weight"), (size_t) H * D);
        double e2 = quantize(name + ".down", Dn, D, H, BY_COLS, bd, Hhid, extra, b, dq); keep(prefix + "down_proj.weight", dq.data(), dq.size(), {D, H});
        return std::pair<double, double>(e1, e2);
    };
    double sum_in = 0, sum_down = 0;
    f.hooks.expert = [&](int l, int e, const float * a, const float * h, int m) {
        const int H = l == 0 ? DENSE_H : EH;
        if (e < 0) { if (Hh.empty()) Hh.assign((size_t) H * H, 0); gram(h, m, H, nullptr, Hh); if (l == 0) { if (Hs.empty()) Hs.assign((size_t) D * D, 0); gram(a, m, D, nullptr, Hs); } return; }
        double t = omp_get_wtime(); Buf Hi((size_t) D * D, 0.f), Hd((size_t) EH * EH, 0.f); gram(a, m, D, (*route_w)[e].data(), Hi); gram(h, m, EH, (*route_w)[e].data(), Hd);
        double c2 = 0; for (float r : (*route_w)[e]) c2 += r * r;   // rarely used experts lean on the whole layer's inputs
        const float mix = 512.f / (m + 512.f) * c2 / n;
        #pragma omp parallel for
        for (size_t i = 0; i < Hi.size(); i++) Hi[i] += mix * Hs[i];
        t_h += omp_get_wtime() - t; t = omp_get_wtime();
        auto r = quant_mlp(l, "layer" + std::to_string(l) + ".expert" + std::to_string(e), Weights::layer(l, "mlp.experts." + std::to_string(e) + "."), EH, Hi, Hd, 64.f / (m + 64.f), bits("exp"), bits("down"), lv_in, lv_down); sum_in += r.first; sum_down += r.second;
        t_q += omp_get_wtime() - t;
    };
    for (int l = 0; l < layers; l++) {
        double t0 = omp_get_wtime(); store.clear(); Ho.clear(); Hh.clear(); Hs.clear(); sum_in = sum_down = t_h = t_q = 0; int used = 0; const std::string L = "layer" + std::to_string(l);
        f.layer(l, x);
        Buf dq;
        {   // attention: per head 128 query rows, then 128 gate rows, as in the original file
            Buf Q = to_float(w.bf16(Weights::layer(l, "self_attn.q_proj.weight")), (size_t) 2 * QD * D), K = to_float(w.bf16(Weights::layer(l, "self_attn.k_proj.weight")), (size_t) KD * D), V = to_float(w.bf16(Weights::layer(l, "self_attn.v_proj.weight")), (size_t) KD * D), O = to_float(w.bf16(Weights::layer(l, "self_attn.o_proj.weight")), (size_t) D * QD);
            Buf H2 = Hx; K.insert(K.end(), V.begin(), V.end());
            double e1 = quantize(L + ".q_gate", Q, 2 * QD, D, BY_ROWS, bits("attn"), Hx, 0, fit_levels(Q.data(), 2 * QD, D, bits("attn"), even), dq); keep(Weights::layer(l, "self_attn.q_proj.weight"), dq.data(), dq.size(), {2 * QD, D});
            double e2 = quantize(L + ".k_v", K, 2 * KD, D, BY_ROWS, bits("kv"), H2, 0, fit_levels(K.data(), 2 * KD, D, bits("kv"), even), dq); keep(Weights::layer(l, "self_attn.k_proj.weight"), dq.data(), (size_t) KD * D, {KD, D}); keep(Weights::layer(l, "self_attn.v_proj.weight"), dq.data() + (size_t) KD * D, (size_t) KD * D, {KD, D});
            double e3 = quantize(L + ".o", O, D, QD, BY_COLS, bits("out"), Ho, 0, fit_levels(O.data(), D, QD, bits("out"), even), dq); keep(Weights::layer(l, "self_attn.o_proj.weight"), dq.data(), dq.size(), {D, QD});
            printf("layer %2d  q+gate %.5f  k+v %.5f  o %.5f", l, e1, e2, e3);
        }
        if (l == 0) { Buf a = to_float(w.bf16("model.layers.0.mlp.gate_proj.weight"), (size_t) DENSE_H * D), b = to_float(w.bf16("model.layers.0.mlp.down_proj.weight"), (size_t) DENSE_H * D);
            auto r = quant_mlp(l, L + ".dense", "model.layers.0.mlp.", DENSE_H, Hs, Hh, 0, bits("dense"), bits("dense"), fit_levels(a.data(), DENSE_H, D, bits("dense"), even), fit_levels(b.data(), D, DENSE_H, bits("dense"), even)); printf("  dense %.5f %.5f", r.first, r.second);
        } else {
            for (int e = 0; e < EXPERTS; e++) if (!store.count(Weights::expert(l, e, "down_proj"))) { Buf Hi = Hs, Hd((size_t) EH * EH, 0.f); for (int i = 0; i < EH; i++) Hd[(size_t) i * EH + i] = 1; auto r = quant_mlp(l, L + ".expert" + std::to_string(e), Weights::layer(l, "mlp.experts." + std::to_string(e) + "."), EH, Hi, Hd, 0, bits("exp"), bits("down"), lv_in, lv_down); sum_in += r.first; sum_down += r.second; used++; }
            Buf a = to_float(w.bf16(Weights::layer(l, "mlp.shared_experts.gate_proj.weight")), (size_t) EH * D), b = to_float(w.bf16(Weights::layer(l, "mlp.shared_experts.down_proj.weight")), (size_t) EH * D);
            auto r = quant_mlp(l, L + ".shared", Weights::layer(l, "mlp.shared_experts."), EH, Hs, Hh, 0, bits("shared"), bits("shared"), fit_levels(a.data(), EH, D, bits("shared"), even), fit_levels(b.data(), D, EH, bits("shared"), even));
            printf("  shared %.5f %.5f  experts %.5f %.5f (%d without data)", r.first, r.second, sum_in / EXPERTS, sum_down / EXPERTS, used);
        }
        double t1 = omp_get_wtime();
        for (auto & e : evals) { Forward g{qw, e.L, {}, false}; g.layer(l, e.x); }
        for (auto & s : store) qw.t[s.first] = w.t[s.first];
        printf("  | %.1f s (H %.1f, quantize experts %.1f, eval %.1f)\n", omp_get_wtime() - t0, t_h, t_q, omp_get_wtime() - t1); fflush(stdout);
    }
    store.clear();
    if (layers < LAYERS) return 0;
    // Output layer
    f.final_norm(x); { Buf H((size_t) D * D, 0.f); gram(x.data(), n, D, nullptr, H); Buf().swap(x); Buf W = to_float(w.bf16("lm_head.weight"), (size_t) VOCAB * D), dq; double e = quantize("head", W, VOCAB, D, BY_ROWS, bits("head"), H, 0, fit_levels(W.data(), VOCAB, D, bits("head"), even), dq); keep("lm_head.weight", dq.data(), dq.size(), {VOCAB, D}); printf("head %.5f, file %.3f GB\n", e, total / 1e9); }
    if (out) fclose(out);
    for (auto & e : evals) for (int exact_head = 0; exact_head < 2; exact_head++) {
        Forward g{qw, e.L}, r{w, e.L}; Buf h = e.x; g.final_norm(h); const int first = e.L / 2, m = e.L - 1 - first; Buf z((size_t) m * VOCAB), z0((size_t) m * VOCAB); double kl = 0, kl2 = 0, same = 0, nq = 0, n0 = 0; long cnt = 0;
        for (int s = 0; s < (int) e.tok.size() / e.L; s++) {
            (exact_head ? r : g).logits(&h[((size_t) s * e.L + first) * D], m, z.data()); r.logits(&e.ref[((size_t) s * e.L + first) * D], m, z0.data());
            #pragma omp parallel for reduction(+:kl, kl2, same, nq, n0)
            for (int i = 0; i < m; i++) {
                const float * a = &z[(size_t) i * VOCAB], * b = &z0[(size_t) i * VOCAB]; int ia = 0, ib = 0; for (int j = 1; j < VOCAB; j++) { if (a[j] > a[ia]) ia = j; if (b[j] > b[ib]) ib = j; }
                double sa = 0, sb = 0; for (int j = 0; j < VOCAB; j++) { sa += std::exp(a[j] - a[ia]); sb += std::exp(b[j] - b[ib]); }
                const double la = a[ia] + std::log(sa), lb = b[ib] + std::log(sb); double k = 0; for (int j = 0; j < VOCAB; j++) k += std::exp(b[j] - lb) * ((b[j] - lb) - (a[j] - la));
                const int t = e.tok[(size_t) s * e.L + first + i + 1]; kl += k; kl2 += k * k; same += ia == ib; nq += la - a[t]; n0 += lb - b[t];
            }
            cnt += m;
        }
        kl /= cnt; printf("%s (%ld tokens)%s: KL %.4f +- %.4f, same top token %.1f%%, perplexity %.4f against %.4f, ratio %.4f\n", e.name.substr(e.name.rfind('/') + 1).c_str(), cnt, exact_head ? ", original output layer" : "", kl, std::sqrt((kl2 / cnt - kl * kl) / cnt), 100 * same / cnt, std::exp(nq / cnt), std::exp(n0 / cnt), std::exp((nq - n0) / cnt)); fflush(stdout);
    }
}
