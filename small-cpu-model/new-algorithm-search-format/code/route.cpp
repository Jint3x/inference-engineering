// route HF PACKED TOKENS SEQ N RULES SKIP : like clean, plus rules -5 (choice and shares of experts from the exact model), -6 (only the choice), -7 (experts near the border count partly)
#include "two.h"
static float sign_of(int R, int t) { return R == -4 ? -1.f : R == -2 ? (t & 1 ? -1.f : 1.f) : R == -3 ? (t & 2 ? -1.f : 1.f) : 1.f; }
static void both(const Split & s, int n, const uint16_t * a, const uint16_t * q, int out, int in, float * y, int R, const int * id) {   // exact a, coarse q
    if (R >= 0 || R <= -5) return mul(s, n, q, out, in, y, false); if (R == -1) return mul(s, n, a, out, in, y, false); Buf z((size_t) n * out); mul(s, n, a, out, in, z.data(), false); mul(s, n, q, out, in, y, false);
    #pragma omp parallel for
    for (int t = 0; t < n; t++) { const float g = sign_of(R, id ? id[t] : t); for (size_t i = (size_t) t * out; i < (size_t) (t + 1) * out; i++) y[i] = z[i] + g * (y[i] - z[i]); }
}
static double kept = 0, noise2 = 0, extra = 0; static float SIGMA = getenv("SIGMA") ? atof(getenv("SIGMA")) : 1;
static void again(const Weights & w, int l, const float * x0, const float * x, int n, std::vector<std::vector<int>> & rows, std::vector<std::vector<float>> & wt, int R) {
    const uint16_t * gw = w.bf16(Weights::layer(l, "mlp.gate.weight")); const float * bias = (const float *) w.get(Weights::layer(l, "mlp.gate.e_score_correction_bias")).data; Buf G((size_t) EXPERTS * D), z((size_t) n * EXPERTS), z0((size_t) n * EXPERTS); for (size_t i = 0; i < G.size(); i++) G[i] = bf16_to_float(gw[i]);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, EXPERTS, D, 1, x, D, G.data(), D, 0, z.data(), EXPERTS); cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, EXPERTS, D, 1, x0, D, G.data(), D, 0, z0.data(), EXPERTS); rows.assign(EXPERTS, {}); wt.assign(EXPERTS, {});
    double d2 = 0; for (size_t i = 0; i < z.size(); i++) { z[i] = 1 / (1 + std::exp(-z[i])); z0[i] = 1 / (1 + std::exp(-z0[i])); d2 += (z[i] - z0[i]) * (z[i] - z0[i]); } const double sd = std::sqrt(d2 / z.size()); noise2 += sd / 27;
    for (int t = 0; t < n; t++) { const float * s = &z[(size_t) t * EXPERTS], * s0 = &z0[(size_t) t * EXPERTS]; int id[EXPERTS]; for (int e = 0; e < EXPERTS; e++) id[e] = e; const float * by = R == -6 ? s0 : s; std::partial_sort(id, id + 24, id + EXPERTS, [&](int a, int b) { return by[a] + bias[a] > by[b] + bias[b]; });
        if (R == -6) { float sum = 0; for (int i = 0; i < TOPK; i++) sum += s[id[i]]; for (int i = 0; i < TOPK; i++) rows[id[i]].push_back(t), wt[id[i]].push_back(s[id[i]] / sum * ROUTE_SCALE); continue; }
        const float a = by[id[15]] + bias[id[15]], b = by[id[16]] + bias[id[16]], cut = (a + b) / 2, sg = SIGMA * sd; float g[24], sum = 0; for (int i = 0; i < 24; i++) { g[i] = .5f * std::erfc(-(by[id[i]] + bias[id[i]] - cut) / sg * .7071f); if (g[i] < .1f) g[i] = 0; if (g[i] > .9f) g[i] = 1; sum += g[i] * s[id[i]]; } for (int i = 0; i < 24; i++) if (g[i] > 0) rows[id[i]].push_back(t), wt[id[i]].push_back(g[i] * s[id[i]] / sum * ROUTE_SCALE), extra += 1. / n / 27; } }
struct Ver { int R; Buf x; Buf k, v; };
int main(int, char ** av) {
    Weights w(av[1]); Shelf sh(av[2]); auto tok = read_tokens(av[3]); const int L = atoi(av[4]), n = atoi(av[5]); tok.resize(n); Forward f{w, L, {}, false}; std::vector<Ver> vs(1); vs[0].R = -1; for (char * s = strtok(av[6], ","); s; s = strtok(nullptr, ",")) { vs.emplace_back(); vs.back().R = atoi(s); }
    for (auto & V : vs) f.embed(tok, V.x); Buf y((size_t) n * D), xn((size_t) n * D), qg((size_t) n * 2 * QD), kv((size_t) n * 2 * KD), a((size_t) n * QD); Buf16 bq, bkv, bo, bi, bd; double t0 = omp_get_wtime();
    for (int l = 0; l < LAYERS; l++) { const std::string p = "layer" + std::to_string(l) + "."; sh.get(p + "q_gate", bq); sh.get(p + "k_v", bkv); sh.get(p + "o", bo); Buf16 okv((size_t) 2 * KD * D); memcpy(okv.data(), w.bf16(Weights::layer(l, "self_attn.k_proj.weight")), (size_t) KD * D * 2); memcpy(okv.data() + (size_t) KD * D, w.bf16(Weights::layer(l, "self_attn.v_proj.weight")), (size_t) KD * D * 2);
        for (auto & V : vs) { const bool exact = V.R == -1; rmsnorm(V.x.data(), n, w.bf16(Weights::layer(l, "input_layernorm.weight")), xn.data()); Split s; split(xn.data(), xn.size(), s, false); V.k.resize((size_t) n * KD); V.v.resize((size_t) n * KD);
            both(s, n, w.bf16(Weights::layer(l, "self_attn.q_proj.weight")), bq.data(), 2 * QD, D, qg.data(), V.R, nullptr);
            if (exact) { mul(s, n, w.bf16(Weights::layer(l, "self_attn.k_proj.weight")), KD, D, V.k.data(), false); mul(s, n, w.bf16(Weights::layer(l, "self_attn.v_proj.weight")), KD, D, V.v.data(), false); }
            else { both(s, n, okv.data(), bkv.data(), 2 * KD, D, kv.data(), V.R, nullptr); for (int t = 0; t < n; t++) memcpy(&V.k[(size_t) t * KD], &kv[(size_t) t * 2 * KD], KD * 4), memcpy(&V.v[(size_t) t * KD], &kv[(size_t) t * 2 * KD + KD], KD * 4); }
            const Ver & E = vs[0]; const bool own = V.R <= 0;
            #pragma omp parallel for collapse(2) schedule(dynamic)
            for (int q = 0; q < n / L; q++) for (int h = 0; h < HEADS; h++) { const int g = h / (HEADS / KVH); std::vector<float> Q(L * HD), K[2], Va[2], S[2], O(L * HD);
                for (int m = 0; m < 2; m++) { const Ver & F = m || own ? V : E; K[m].resize(L * HD); Va[m].resize(L * HD); S[m].resize((size_t) L * L); for (int t = 0; t < L; t++) { const size_t r = (size_t) q * L + t; memcpy(&K[m][t * HD], &F.k[r * KD + g * HD], HD * 4); memcpy(&Va[m][t * HD], &F.v[r * KD + g * HD], HD * 4); rope(&K[m][t * HD], t); } }
                for (int t = 0; t < L; t++) { memcpy(&Q[t * HD], &qg[((size_t) q * L + t) * 2 * QD + h * 2 * HD], HD * 4); rope(&Q[t * HD], t); }
                for (int m = 0; m < 2; m++) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, L, L, HD, 1 / std::sqrt((float) HD), Q.data(), HD, K[m].data(), HD, 0, S[m].data(), L);
                for (int t = 0; t < L; t++) { const int cut = V.R > 0 ? t / V.R * V.R : 0; float * z[2] = {&S[0][(size_t) t * L], &S[1][(size_t) t * L]}; float mx = -1e30f; for (int j = 0; j <= t; j++) mx = std::max(mx, z[j >= cut][j]); double sum = 0; for (int j = 0; j <= t; j++) { float & e = z[j >= cut][j]; e = std::exp(e - mx); sum += e; z[j < cut][j] = 0; } for (int j = 0; j <= t; j++) z[j >= cut][j] /= sum; for (int j = t + 1; j < L; j++) z[0][j] = z[1][j] = 0; }
                for (int m = 0; m < 2; m++) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, L, HD, L, 1, S[m].data(), L, Va[m].data(), HD, m, O.data(), HD);
                for (int t = 0; t < L; t++) { const size_t r = (size_t) q * L + t; const float * gg = &qg[r * 2 * QD + h * 2 * HD + HD]; float * o = &a[r * QD + h * HD]; for (int i = 0; i < HD; i++) o[i] = O[t * HD + i] / (1 + std::exp(-gg[i])); } }
            Split so; split(a.data(), a.size(), so, false); both(so, n, w.bf16(Weights::layer(l, "self_attn.o_proj.weight")), bo.data(), D, QD, y.data(), V.R, nullptr);
            #pragma omp parallel for
            for (size_t i = 0; i < V.x.size(); i++) V.x[i] += y[i]; }
        std::vector<Buf> in(vs.size()), out(vs.size()); std::vector<std::vector<std::vector<int>>> rows(vs.size()); std::vector<std::vector<std::vector<float>>> wt(vs.size());
        for (size_t i = 0; i < vs.size(); i++) { in[i].resize((size_t) n * D); out[i].assign((size_t) n * D, 0.f); rmsnorm(vs[i].x.data(), n, w.bf16(Weights::layer(l, "post_attention_layernorm.weight")), in[i].data()); if (l) { f.route(l, in[i].data(), n, rows[i], wt[i]); if (vs[i].R == -5) rows[i] = rows[0], wt[i] = wt[0]; if (vs[i].R <= -6) again(w, l, in[0].data(), in[i].data(), n, rows[i], wt[i], vs[i].R); if (vs[i].R == 0) { long same = 0; for (int e = 0; e < EXPERTS; e++) { std::vector<int> c; std::set_intersection(rows[0][e].begin(), rows[0][e].end(), rows[i][e].begin(), rows[i][e].end(), std::back_inserter(c)); same += c.size(); } kept += (double) same / n / 16 / 27; } } }
        for (int e = -1; e < (l ? EXPERTS : 0); e++) { const std::string k = e >= 0 ? "expert" + std::to_string(e) : l ? "shared" : "dense"; const int H = l ? EH : DENSE_H; sh.get(p + k + ".in", bi); sh.get(p + k + ".down", bd);
            const auto name = [&](const char * x) { return e >= 0 ? Weights::expert(l, e, x) : Weights::layer(l, std::string(l ? "mlp.shared_experts." : "mlp.") + x + ".weight"); };
            for (size_t i = 0; i < vs.size(); i++) { const int R = vs[i].R; const int * id = e >= 0 ? rows[i][e].data() : nullptr; const int m = e >= 0 ? rows[i][e].size() : n; if (!m) continue; Buf b((size_t) m * D), o((size_t) m * D);
                #pragma omp parallel for
                for (int j = 0; j < m; j++) memcpy(&b[(size_t) j * D], &in[i][(size_t) (e >= 0 ? rows[i][e][j] : j) * D], D * 4);
                Split s; split(b.data(), b.size(), s, false); Buf g((size_t) m * H), u((size_t) m * H); both(s, m, w.bf16(name("gate_proj")), bi.data(), H, D, g.data(), R, id); both(s, m, w.bf16(name("up_proj")), bi.data() + (size_t) H * D, H, D, u.data(), R, id);
                #pragma omp parallel for
                for (size_t j = 0; j < g.size(); j++) g[j] = g[j] / (1 + std::exp(-g[j])) * u[j];
                Split sh2; split(g.data(), g.size(), sh2, false); both(sh2, m, w.bf16(name("down_proj")), bd.data(), D, H, o.data(), R, id);
                #pragma omp parallel for
                for (int j = 0; j < m; j++) { float * d = &out[i][(size_t) (e >= 0 ? rows[i][e][j] : j) * D]; const float c = e >= 0 ? wt[i][e][j] : 1; const float * u = &o[(size_t) j * D]; for (int q = 0; q < D; q++) d[q] += c * u[q]; } } }
        for (size_t i = 0; i < vs.size(); i++) {
            #pragma omp parallel for
            for (size_t j = 0; j < vs[i].x.size(); j++) vs[i].x[j] += out[i][j]; }
        fprintf(stderr, "%d ", l); }
    fprintf(stderr, "%.0f s\n", omp_get_wtime() - t0); printf("experts chosen as in the exact model %.1f %%, noise of a score %.4f, experts per word with a soft border %.2f\n", 100 * kept, noise2, extra);
    for (auto & V : vs) f.final_norm(V.x); for (size_t i = 1; i < vs.size(); i++) { char s[64]; const int R = vs[i].R; if (R > 0) snprintf(s, 64, "past exact up to the last multiple of %d", R); else snprintf(s, 64, "%s", R == -5 ? "coarse, choices and shares of the exact model" : R == -6 ? "coarse, choices of the exact model" : R == -7 ? "coarse, soft border" : R == 0 ? "coarse" : R == -2 ? "coarse, error turned around every other word" : R == -3 ? "coarse, turned around every two words" : "coarse, error turned around everywhere"); sum_kl(f, vs[0].x, vs[i].x, L, atoi(av[7]), s); }
}
