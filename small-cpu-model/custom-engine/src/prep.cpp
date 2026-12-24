// Quantizes the original weights layer by layer, with several bit widths at once, and measures the loss of
// mixtures of them against the original model.
// prep WEIGHTS_DIR CALIB_TOKENS CALIB_SEQ OUT_FILE [key=value ...]
//   mix=NAME:attn,kv,out,exp,down,shared,dense,head   bits of each part, repeatable
//   other: method=gptq|plain levels=fitted|even layers=28 from=0 (first layer to quantize) damp=0.01 eval=NAME:SEQ (NAME.bin and NAME.hidden, repeatable)
// OUT_FILE gets every matrix in every width that a mixture uses, named "layer3.expert5.in@4". "-" writes nothing.
#include "forward.h"
#include "gptq.h"
#include <map>
#include <set>
#include <sstream>

enum Part { ATTN, KV, OUT, EXP, DOWN, SHARED, DENSE, HEAD, PARTS };
struct Mix { std::string name; int bits[PARTS]; };
struct Eval { std::string name; int L; std::vector<int32_t> tok; Buf ref; std::vector<Buf> x; };   // x: one state per mixture

int main(int c, char ** v) {
    Weights w(v[1]); auto calib = read_tokens(v[2]); const int CL = atoi(v[3]); calib.resize(calib.size() / CL * CL);
    std::map<std::string, std::string> o{{"method", "gptq"}, {"levels", "fitted"}, {"layers", "28"}, {"from", "0"}, {"damp", "0.01"}, {"table", ""}, {"plan", ""}};
    std::vector<Eval> evals; std::vector<Mix> mixes;
    for (int i = 5; i < c; i++) {
        std::string a = v[i], k = a.substr(0, a.find('=')), x = a.substr(a.find('=') + 1);
        if (k == "eval") { Eval e; e.name = x.substr(0, x.rfind(':')); e.L = atoi(x.substr(x.rfind(':') + 1).c_str()); e.tok = read_tokens((e.name + ".bin").c_str()); e.ref.resize(e.tok.size() * D); FILE * f = fopen((e.name + ".hidden").c_str(), "rb"); if (!f || fread(e.ref.data(), 4, e.ref.size(), f) != e.ref.size()) { fprintf(stderr, "bad %s.hidden\n", e.name.c_str()); return 1; } fclose(f); evals.push_back(e); }
        else if (k == "mix") { Mix m; m.name = x.substr(0, x.find(':')); std::stringstream s(x.substr(x.find(':') + 1)); std::string b; int j = 0; while (std::getline(s, b, ',') && j < PARTS) m.bits[j++] = atoi(b.c_str()); if (j != PARTS) { fprintf(stderr, "bad mix %s\n", x.c_str()); return 1; } mixes.push_back(m); }
        else if (!o.count(k)) { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; } else o[k] = x;
    }
    std::set<int> widths[PARTS]; for (auto & m : mixes) for (int p = 0; p < PARTS; p++) widths[p].insert(m.bits[p]);
    std::map<std::string, int> plan; if (!o["plan"].empty()) { FILE * f = fopen(o["plan"].c_str(), "r"); char nm[64]; int b; if (!f) { perror("plan"); return 1; } while (fscanf(f, "%63s %d", nm, &b) == 2) plan[nm] = b; fclose(f); }   // bits per matrix. The file then has no "@bits" in its names.
    const bool plain = o["method"] == "plain", even = o["levels"] == "even"; const float damp = atof(o["damp"].c_str()); const int layers = atoi(o["layers"].c_str());
    FILE * out = std::string(v[4]) == "-" ? nullptr : fopen(v[4], "wb"), * table = o["table"].empty() ? nullptr : fopen(o["table"].c_str(), "w"); std::map<std::string, size_t> size;   // table: matrix, bits, relative error, size of its output, bytes

    std::map<std::string, Buf16> store; std::map<std::string, Part> part_of;   // dequantized "tensor@bits"
    auto to_float = [](const uint16_t * b, size_t n) { Buf f(n);
        #pragma omp parallel for
        for (size_t i = 0; i < n; i++) f[i] = bf16_to_float(b[i]); return f; };
    using LevelSet = std::map<int, Levels>;
    auto fit = [&](const Buf & W, int rows, int cols, Part p) { LevelSet s; for (int b : plan.empty() ? widths[p] : std::set<int>{3, 4, 5, 6}) s[b] = fit_levels(W.data(), rows, cols, b, even); return s; };
    struct Piece { std::string tensor; size_t n; };
    // Quantizes W in every width that part p needs. H is destroyed. pieces: which original tensors W is made of.
    auto quantize = [&](const std::string & name, const Buf & W, int rows, int cols, Order order, Part p, Buf & H, float extra, const LevelSet & lv, const std::vector<Piece> & pieces, double * errs) {
        double tr = 0; for (int i = 0; i < cols; i++) tr += H[(size_t) i * cols + i];
        const float add = std::max(damp * (float) (tr / cols), 1e-8f);
        for (int i = 0; i < cols; i++) { float & d = H[(size_t) i * cols + i]; d += add + extra * d; }
        if (plain) { for (int i = 0; i < cols; i++) for (int j = 0; j < cols; j++) H[(size_t) i * cols + j] = i == j ? std::sqrt(H[(size_t) i * cols + i]) : 0; }
        else { const int n = cols; int info; spotrf_("U", &n, H.data(), &n, &info); if (info) { fprintf(stderr, "cholesky failed for %s\n", name.c_str()); exit(1); }   // upper in column order = lower in row order
            #pragma omp parallel for
            for (int i = 0; i < cols; i++) memset(&H[(size_t) i * cols + i + 1], 0, (cols - 1 - i) * 4ul); }
        static Buf deq; int k = 0;
        for (int want : widths[p]) {
            const auto pl = plan.find(name); if (!plan.empty() && pl == plan.end()) { fprintf(stderr, "no plan for %s\n", name.c_str()); exit(1); } const int b = plan.empty() ? want : pl->second;
            QMat q; q.rows = rows; q.cols = cols; q.order = order; q.bits.assign(cols / G, b); q.levels[b] = lv.at(b); deq.resize(W.size());
            double ref; const double er = gptq(W.data(), H.data(), q, deq.data(), &ref); errs[k++] += er; const std::string id = plan.empty() ? name + "@" + std::to_string(b) : name; if (table) fprintf(table, "%s %d %.6g %.6g %zu\n", name.c_str(), b, er, ref, q.data.size()); size[id] = q.data.size(); if (out) q.write(out, id);
            const float * f = deq.data();
            for (auto & t : pieces) { Buf16 & s = store[t.tensor + "@" + std::to_string(want)]; s.resize(t.n); part_of[t.tensor] = p;
                #pragma omp parallel for
                for (size_t i = 0; i < t.n; i += 16) _mm256_storeu_si256((__m256i *) &s[i], (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(f + i)));
                f += t.n; }
        }
    };
    auto show = [&](const char * what, Part p, const double * e, double div) { printf("  %s", what); int k = 0; for (int b : widths[p]) printf(" %d:%.5f", b, e[k++] / div); };
    auto gram = [](const float * x, int n, int cols, const float * weight, Buf & H) {   // H += x^T diag(weight^2) x
        static Buf16 b; b.resize((size_t) n * cols);
        #pragma omp parallel for
        for (int i = 0; i < n; i++) for (int j = 0; j < cols; j += 16) _mm256_storeu_si256((__m256i *) &b[(size_t) i * cols + j], (__m256i) _mm512_cvtneps_pbh(_mm512_mul_ps(_mm512_loadu_ps(x + (size_t) i * cols + j), _mm512_set1_ps(weight ? weight[i] : 1))));
        cblas_gemm_bf16bf16f32(CblasRowMajor, CblasTrans, CblasNoTrans, cols, cols, n, 1, b.data(), cols, b.data(), cols, 1, H.data(), cols);
    };

    Forward f{w, CL, {}, false}; Buf x; f.embed(calib, x); const int n = calib.size();
    for (auto & e : evals) { Forward g{w, e.L}; e.x.resize(mixes.size()); for (auto & y : e.x) g.embed(e.tok, y); }
    Buf Hx, Ho, Hh, Hs; const std::vector<std::vector<float>> * route_w = nullptr; LevelSet lv_in, lv_down; double t_h = 0, t_q = 0, e_in[8], e_down[8]; std::set<int> done;
    f.hooks.attn_in = [&](int, const float * a, int m) { Hx.assign((size_t) D * D, 0); gram(a, m, D, nullptr, Hx); };
    f.hooks.attn_out_in = [&](int, const float * a, int m) { if (Ho.empty()) Ho.assign((size_t) QD * QD, 0); gram(a, m, QD, nullptr, Ho); };
    f.hooks.ffn_in = [&](int l, const float * a, int m, const std::vector<std::vector<int>> &, const std::vector<std::vector<float>> & weight) {
        route_w = &weight; Hs.assign((size_t) D * D, 0); gram(a, m, D, nullptr, Hs);
        Buf s, d; for (int e = 0; e < EXPERTS; e += 16) { auto a1 = to_float(w.bf16(Weights::expert(l, e, "gate_proj")), (size_t) EH * D), b1 = to_float(w.bf16(Weights::expert(l, e, "down_proj")), (size_t) EH * D); s.insert(s.end(), a1.begin(), a1.end()); d.insert(d.end(), b1.begin(), b1.end()); }
        lv_in = fit(s, s.size() / D, D, EXP); lv_down = fit(d, d.size() / EH, EH, DOWN);
    };
    auto quant_mlp = [&](const std::string & name, const std::string & prefix, int H, Buf & Hin, Buf & Hhid, float extra, Part pi, Part pd, const LevelSet & a, const LevelSet & b, double * e1, double * e2) {
        const size_t N = (size_t) H * D; Buf W = to_float(w.bf16(prefix + "gate_proj.weight"), N), U = to_float(w.bf16(prefix + "up_proj.weight"), N); W.insert(W.end(), U.begin(), U.end());
        quantize(name + ".in", W, 2 * H, D, BY_ROWS, pi, Hin, 0, a, {{prefix + "gate_proj.weight", N}, {prefix + "up_proj.weight", N}}, e1);
        quantize(name + ".down", to_float(w.bf16(prefix + "down_proj.weight"), N), D, H, BY_COLS, pd, Hhid, extra, b, {{prefix + "down_proj.weight", N}}, e2);
    };
    auto expert_prefix = [](int l, int e) { return Weights::layer(l, "mlp.experts." + std::to_string(e) + "."); };
    f.hooks.expert = [&](int l, int e, const float * a, const float * h, int m) {
        const int H = l == 0 ? DENSE_H : EH;
        if (e < 0) { if (Hh.empty()) Hh.assign((size_t) H * H, 0); gram(h, m, H, nullptr, Hh); if (l == 0) { if (Hs.empty()) Hs.assign((size_t) D * D, 0); gram(a, m, D, nullptr, Hs); } return; }
        if (table) fprintf(table, "use layer%d.expert%d %d\n", l, e, m);
        double t = omp_get_wtime(); static Buf Hi, Hd; Hi.assign((size_t) D * D, 0.f); Hd.assign((size_t) EH * EH, 0.f); gram(a, m, D, (*route_w)[e].data(), Hi); gram(h, m, EH, (*route_w)[e].data(), Hd);
        double c2 = 0; for (float r : (*route_w)[e]) c2 += r * r;   // rarely used experts lean on the whole layer's inputs
        const float mix = 512.f / (m + 512.f) * c2 / n;
        #pragma omp parallel for
        for (size_t i = 0; i < Hi.size(); i++) Hi[i] += mix * Hs[i];
        t_h += omp_get_wtime() - t; t = omp_get_wtime();
        quant_mlp("layer" + std::to_string(l) + ".expert" + std::to_string(e), expert_prefix(l, e), EH, Hi, Hd, 64.f / (m + 64.f), EXP, DOWN, lv_in, lv_down, e_in, e_down); done.insert(e);
        t_q += omp_get_wtime() - t;
    };
    const int from = atoi(o["from"].c_str()); if (from) { auto h = f.hooks; f.hooks = {}; for (int l = 0; l < from; l++) f.layer(l, x); f.hooks = h; if (!evals.empty()) { puts("from= skips the first layers, so there is nothing to evaluate"); return 1; } }
    for (int l = from; l < layers; l++) {
        double t0 = omp_get_wtime(); Ho.clear(); Hh.clear(); Hs.clear(); done.clear(); t_h = t_q = 0; std::fill(e_in, e_in + 8, 0); std::fill(e_down, e_down + 8, 0); const std::string L = "layer" + std::to_string(l);
        f.layer(l, x); const double t_f = omp_get_wtime() - t0 - t_h - t_q; double e1[8] = {}, e2[8] = {}, e3[8] = {}, e4[8] = {}, e5[8] = {};
        {   // attention: per head 128 query rows, then 128 gate rows, as in the original file
            const std::string p = Weights::layer(l, "self_attn."); const size_t N = (size_t) KD * D;
            Buf Q = to_float(w.bf16(p + "q_proj.weight"), (size_t) 2 * QD * D), K = to_float(w.bf16(p + "k_proj.weight"), N), V = to_float(w.bf16(p + "v_proj.weight"), N), O = to_float(w.bf16(p + "o_proj.weight"), (size_t) D * QD);
            Buf H2 = Hx; K.insert(K.end(), V.begin(), V.end());
            quantize(L + ".q_gate", Q, 2 * QD, D, BY_ROWS, ATTN, Hx, 0, fit(Q, 2 * QD, D, ATTN), {{p + "q_proj.weight", Q.size()}}, e1);
            quantize(L + ".k_v", K, 2 * KD, D, BY_ROWS, KV, H2, 0, fit(K, 2 * KD, D, KV), {{p + "k_proj.weight", N}, {p + "v_proj.weight", N}}, e2);
            quantize(L + ".o", O, D, QD, BY_COLS, OUT, Ho, 0, fit(O, D, QD, OUT), {{p + "o_proj.weight", O.size()}}, e3);
            printf("layer %2d", l); show("q+gate", ATTN, e1, 1); show("k+v", KV, e2, 1); show("o", OUT, e3, 1);
        }
        const Part ps = l ? SHARED : DENSE; const int H = l ? EH : DENSE_H; const std::string p = Weights::layer(l, l ? "mlp.shared_experts." : "mlp.");
        if (l) for (int e = 0; e < EXPERTS; e++) if (!done.count(e)) { Buf Hi = Hs, Hd((size_t) EH * EH, 0.f); for (int i = 0; i < EH; i++) Hd[(size_t) i * EH + i] = 1; quant_mlp(L + ".expert" + std::to_string(e), expert_prefix(l, e), EH, Hi, Hd, 0, EXP, DOWN, lv_in, lv_down, e_in, e_down); }
        quant_mlp(L + (l ? ".shared" : ".dense"), p, H, Hs, Hh, 0, ps, ps, fit(to_float(w.bf16(p + "gate_proj.weight"), (size_t) H * D), H, D, ps), fit(to_float(w.bf16(p + "down_proj.weight"), (size_t) H * D), D, H, ps), e4, e5);
        show(l ? "shared in" : "dense in", ps, e4, 1); show("down", ps, e5, 1); if (l) { show("experts in", EXP, e_in, EXPERTS); show("down", DOWN, e_down, EXPERTS); }
        const double t1 = omp_get_wtime();
        for (auto & e : evals) for (size_t i = 0; i < mixes.size(); i++) {
            Weights qw; for (auto & a : w.t) if (a.first.rfind(Weights::layer(l, ""), 0) == 0) { Tensor t = a.second; auto q = part_of.find(a.first); if (q != part_of.end()) t.data = (const uint8_t *) store.at(a.first + "@" + std::to_string(mixes[i].bits[q->second])).data(); qw.t[a.first] = t; }
            Forward g{qw, e.L, {}, false}; g.layer(l, e.x[i]);
        }
        printf("  | %.1f s (forward %.1f, H %.1f, experts %.1f, eval %.1f)\n", omp_get_wtime() - t0, t_f, t_h, t_q, omp_get_wtime() - t1); fflush(stdout); if (table) fflush(table);
        std::map<std::string, Buf16> next; for (auto & s : store) { auto k = s.first; size_t a = k.find(".layers.") + 8; next[k.substr(0, a) + std::to_string(l + 1 == 1 ? 1 : l + 1) + k.substr(k.find('.', a))].swap(s.second); } store.swap(next); part_of.clear();   // reuse the memory
        if (l == 0) store.clear();
    }
    store.clear();
    if (layers < LAYERS) return 0;
    // Output layer
    if (plan.empty()) { f.final_norm(x); Buf H((size_t) D * D, 0.f); gram(x.data(), n, D, nullptr, H); Buf().swap(x); Buf W = to_float(w.bf16("lm_head.weight"), (size_t) VOCAB * D); double e[8] = {}; quantize("head", W, VOCAB, D, BY_ROWS, HEAD, H, 0, fit(W, VOCAB, D, HEAD), {{"lm_head.weight", W.size()}}, e); show("head", HEAD, e, 1); puts(""); }
    if (out) fclose(out);
    for (size_t i = 0; i < mixes.size(); i++) {   // bytes per token: everything once, but 16 of 160 experts
        double total = 0, token = (LAYERS - 1) * EXPERTS * D * 2.0; for (auto & s : size) { const std::string k = s.first.substr(0, s.first.find('@')); const int b = atoi(s.first.c_str() + s.first.find('@') + 1); const bool ex = k.find(".expert") != std::string::npos;
            const Part p = k == "head" ? HEAD : k.find("q_gate") != std::string::npos ? ATTN : k.find("k_v") != std::string::npos ? KV : k.size() > 2 && k.substr(k.size() - 2) == ".o" ? OUT : ex ? (k.find(".in") != std::string::npos ? EXP : DOWN) : k.find("shared") != std::string::npos ? SHARED : DENSE;
            if (!plan.empty() || mixes[i].bits[p] == b) { total += s.second; token += ex ? s.second / 10.0 : s.second; } }
        printf("mix %s: %.3f GB, %.3f GB read per token\n", mixes[i].name.c_str(), total / 1e9, token / 1e9);
    }
    for (auto & e : evals) for (size_t i = 0; i < mixes.size(); i++) for (int exact_head = plan.empty() ? 0 : 1; exact_head < 2; exact_head++) {
        Weights qw = w; if (!exact_head) qw.t["lm_head.weight"].data = (const uint8_t *) store.at("lm_head.weight@" + std::to_string(mixes[i].bits[HEAD])).data();
        Forward g{qw, e.L}, r{w, e.L}; Buf h = e.x[i]; g.final_norm(h); const int first = e.L / 2, m = e.L - 1 - first; Buf z((size_t) m * VOCAB), z0((size_t) m * VOCAB); double kl = 0, kl2 = 0, same = 0, nq = 0, n0 = 0; long cnt = 0;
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
        kl /= cnt; printf("%s, %s (%ld tokens)%s: KL %.4f +- %.4f, same top token %.1f%%, perplexity %.4f against %.4f, ratio %.4f\n", mixes[i].name.c_str(), e.name.substr(e.name.rfind('/') + 1).c_str(), cnt, exact_head ? ", original output layer" : "", kl, std::sqrt((kl2 / cnt - kl * kl) / cnt), 100 * same / cnt, std::exp(nq / cnt), std::exp(n0 / cnt), std::exp((nq - n0) / cnt)); fflush(stdout);
    }
}
