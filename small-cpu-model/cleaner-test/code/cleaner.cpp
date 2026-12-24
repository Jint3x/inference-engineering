// cleaner HF PACKED TOKENS SEQ N SKIP STEP OUT VERSION.. : quality of a writer whose memory (keys and values) is repaired by a second, more accurate copy.
//
// All versions read the same words side by side. Version 0 is always the original model, and every other version is compared with it.
//   e, 6, 4, 3          weights: original; experts plainly rounded to 6 bits and the rest to 8; the real 4-bit file; that file with the experts at 3 bits
//                       (error x 2.07, as measured when both were made). Plain 6 bits everywhere is worse than the 4-bit file in the attention.
//   4<6:16:8            a 4-bit writer with a cleaner: another version in the list (here 6) rereads every finished block of 16 words, and its keys and
//                       values replace the writer's own 8 words after the end of the block. Newer words are remembered as the writer itself saw them.
//   4<6:turn            the accurate version reads everything before the current answer once, in bulk, and nothing is repaired while the answer is written.
//                       Needs WRITTEN=FILE: 1 for every word that the model itself wrote. With it, only those words are compared.
// OUT gets one row of floats per compared place: place, then KL, same first word (0 or 1) and loss on the real next word for each version, original first.
#include "two.h"   // from ../../new-algorithm-search-format/code
#include <sys/mman.h>
#include <thread>

static std::vector<int32_t> written, answer;   // written by the model or not; first word of the answer that a word belongs to, or the word itself
struct Version { std::string name; char bits; int source = -1, block = 1, delay = 0; Buf x, k, v;   // block 0: only what stands before the answer
    int repaired(int t) const { return source < 0 ? 0 : !block ? answer[t] : t < delay ? 0 : (t - delay) / block * block; } };   // words before this place come from the cleaner when word t is computed

static Version parse(const std::string & s, const std::vector<Version> & before) {
    Version v; v.name = s; v.bits = s[0]; char from;
    if (s.size() > 1) { const bool whole = s.size() == 8 && s.substr(3) == ":turn" && s[1] == '<'; if (whole) from = s[2], v.block = 0;
        if (!whole && sscanf(s.c_str() + 1, "<%c:%d:%d", &from, &v.block, &v.delay) != 3) { fprintf(stderr, "version %s?\n", s.c_str()); exit(1); }
        for (size_t i = 0; i < before.size(); i++) if (before[i].name == std::string(1, from)) v.source = i;
        if (v.source < 0) { fprintf(stderr, "%s: the cleaner must stand before it\n", s.c_str()); exit(1); } }
    return v;
}

// Plain rounding with one scale per 32 weights, the best of eight scales
static void round_plain(const Buf16 & w, int bits, Buf16 & out) {
    out.resize(w.size()); const float half = 1 << (bits - 1);
    #pragma omp parallel for
    for (size_t at = 0; at < w.size(); at += 32) {
        float x[32], y[32], best[32], top = 1e-20f, least = 1e30f;
        for (int i = 0; i < 32; i++) x[i] = bf16_to_float(w[at + i]), top = std::max(top, std::fabs(x[i]));
        for (int c = 0; c < 8; c++) { const float s = top / half * (1 - .05f * c), r = 1 / s; float e = 0;
            for (int i = 0; i < 32; i++) { y[i] = s * (std::min(std::max(std::floor(x[i] * r), -half), half - 1) + .5f); e += (x[i] - y[i]) * (x[i] - y[i]); }
            if (e < least) least = e, memcpy(best, y, sizeof y); }
        for (int i = 0; i < 32; i++) { uint32_t u; memcpy(&u, &best[i], 4); out[at + i] = (u + 0x7fff + (u >> 16 & 1)) >> 16; } }
}

struct Four { Buf16 e, six, four, three; const uint16_t * of(char b) const { return (b == 'e' ? e : b == '6' ? six : b == '4' ? four : three).data(); } };

struct Store {   // one matrix in all the roundings that the versions need
    const Weights & w; Shelf & shelf; bool six = false, three = false; double error[3] = {}, size = 0;
    void get(const std::string & name, const std::vector<std::string> & originals, bool expert, Four & f) {
        size_t n = 0; for (auto & o : originals) n += w.get(o).bytes / 2; f.e.resize(n); n = 0;
        for (auto & o : originals) { const auto & t = w.get(o); memcpy(f.e.data() + n, t.data, t.bytes); n += t.bytes / 2; }
        shelf.get(name, f.four); if (f.four.size() != n) { fprintf(stderr, "%s has another size\n", name.c_str()); exit(1); }
        if (six) round_plain(f.e, expert ? 6 : 8, f.six);
        if (three) { if (!expert) f.three = f.four; else { f.three.resize(n);
            #pragma omp parallel for
            for (size_t i = 0; i < n; i++) { const float a = bf16_to_float(f.e[i]), b = a + 2.07f * (bf16_to_float(f.four[i]) - a); uint32_t u; memcpy(&u, &b, 4); f.three[i] = (u + 0x7fff + (u >> 16 & 1)) >> 16; } } }
        if (!expert) return;
        double s = 0, a = 0, b = 0;
        #pragma omp parallel for reduction(+ : s, a, b)
        for (size_t i = 0; i < n; i += 16) { const float x = bf16_to_float(f.e[i]), y = bf16_to_float(f.four[i]) - x, z = six ? bf16_to_float(f.six[i]) - x : 0; s += x * x; a += y * y; b += z * z; }
        size += s; error[0] += a; error[1] += b;
    }
    // reads everything of one layer from the disk with many large reads at once
    void fetch(int layer) {
        std::vector<std::pair<uint8_t *, size_t>> parts; const std::string p = "model.layers." + std::to_string(layer) + ".";
        for (auto & [n, t] : w.t) if (n.compare(0, p.size(), p) == 0) for (size_t a = 0; a < t.bytes; a += 1 << 20) parts.push_back({(uint8_t *) t.data + a, std::min<size_t>(1 << 20, t.bytes - a)});
        std::atomic<size_t> next{0}; std::vector<std::thread> th;
        for (int i = 0; i < 24; i++) th.emplace_back([&] { while (true) { const size_t j = next++; if (j >= parts.size()) return; const uintptr_t a = (uintptr_t) parts[j].first & ~4095ul; madvise((void *) a, (uintptr_t) parts[j].first + parts[j].second - a, MADV_POPULATE_READ); } });
        for (auto & t : th) t.join();
    }
};

static std::vector<float> turn_c, turn_s;   // position code, one row of 64 angles per place
static void prepare_turns(int L) { turn_c.resize((size_t) L * HD / 2); turn_s.resize(turn_c.size());
    for (int i = 0; i < HD / 2; i++) { const double f = std::pow(ROPE_THETA, -2.0 * i / HD); for (int t = 0; t < L; t++) turn_c[(size_t) t * HD / 2 + i] = std::cos(t * f), turn_s[(size_t) t * HD / 2 + i] = std::sin(t * f); } }
static void turn(float * v, int t) { const float * c = &turn_c[(size_t) t * HD / 2], * s = &turn_s[(size_t) t * HD / 2]; for (int i = 0; i < HD / 2; i++) { const float a = v[i], b = v[i + HD / 2]; v[i] = a * c[i] - b * s[i]; v[i + HD / 2] = b * c[i] + a * s[i]; } }

// Attention of one version. V.k is already turned to its positions. Every word sees the cleaner's memory up to V.repaired(t) and its own after that.
static void attend(const Version & V, const Version & S, const Buf & qg, int n, int L, Buf & out) {
    constexpr int ROWS = 128;
    #pragma omp parallel for collapse(3) schedule(dynamic)
    for (int q = 0; q < n / L; q++) for (int h = 0; h < HEADS; h++) for (int t0 = 0; t0 < L; t0 += ROWS) {
        const int t1 = std::min(L, t0 + ROWS), m = t1 - t0, lo = V.repaired(t0), hi = V.repaired(t1 - 1), own = t1 - lo; const size_t first = (size_t) q * L; const int g = h / (HEADS / KVH) * HD;
        static thread_local std::vector<float> Q, A, B, O; Q.resize(m * HD); A.resize((size_t) m * std::max(hi, 1)); B.resize((size_t) m * own); O.assign(m * HD, 0.f); const float scale = 1 / std::sqrt((float) HD);
        for (int t = t0; t < t1; t++) { memcpy(&Q[(t - t0) * HD], &qg[(first + t) * 2 * QD + h * 2 * HD], HD * 4); turn(&Q[(t - t0) * HD], t); }
        if (hi) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, hi, HD, scale, Q.data(), HD, &S.k[first * KD + g], KD, 0, A.data(), hi);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, own, HD, scale, Q.data(), HD, &V.k[(first + lo) * KD + g], KD, 0, B.data(), own);
        for (int t = t0; t < t1; t++) { const int cut = V.repaired(t); float * a = &A[(size_t) (t - t0) * hi], * b = &B[(size_t) (t - t0) * own] - lo, top = -1e30f, sum = 0;
            for (int j = 0; j < cut; j++) top = std::max(top, a[j]);
            for (int j = cut; j <= t; j++) top = std::max(top, b[j]);
            for (int j = 0; j < cut; j++) a[j] = std::exp(a[j] - top), sum += a[j];
            for (int j = cut; j <= t; j++) b[j] = std::exp(b[j] - top), sum += b[j];
            const float r = 1 / sum;
            for (int j = 0; j < cut; j++) a[j] *= r;
            for (int j = cut; j <= t; j++) b[j] *= r;
            for (int j = cut; j < hi; j++) a[j] = 0;
            for (int j = lo; j < cut; j++) b[j] = 0;
            for (int j = t + 1; j < t1; j++) b[j] = 0; }
        if (hi) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, HD, hi, 1, A.data(), hi, &S.v[first * KD + g], KD, 0, O.data(), HD);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, HD, own, 1, B.data(), own, &V.v[(first + lo) * KD + g], KD, 1, O.data(), HD);
        for (int t = t0; t < t1; t++) { const float * z = &qg[(first + t) * 2 * QD + h * 2 * HD + HD], * s = &O[(t - t0) * HD]; float * o = &out[(first + t) * QD + h * HD]; for (int i = 0; i < HD; i++) o[i] = s[i] / (1 + std::exp(-z[i])); } }
}

static void add(Buf & x, const Buf & y) {
    #pragma omp parallel for
    for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
}

static void compare(Forward & f, std::vector<Version> & vs, const std::vector<int32_t> & tok, int L, int skip, int step, const char * path) {
    const int n = tok.size(), V = vs.size(), W = 1 + 3 * V, Q = 64; std::vector<int> place; for (int t = 0; t < n; t++) if (t % L >= skip && (t % L - skip) % step == 0 && t % L < L - 1 && (written.empty() || (written[t] && written[t + 1]))) place.push_back(t);
    const int P = place.size(); std::vector<float> row((size_t) P * W);
    for (int p = 0; p < P; p += Q) { const int m = std::min(Q, P - p); std::vector<Buf> z(V); Buf h((size_t) m * D);
        for (int i = 0; i < V; i++) { for (int j = 0; j < m; j++) memcpy(&h[(size_t) j * D], &vs[i].x[(size_t) place[p + j] * D], D * 4); z[i].resize((size_t) m * VOCAB); f.logits(h.data(), m, z[i].data()); }
        #pragma omp parallel for
        for (int j = 0; j < m; j++) { float * r = &row[(size_t) (p + j) * W]; r[0] = place[p + j]; int first = 0; double log0 = 0; const float * u = &z[0][(size_t) j * VOCAB];
            for (int i = 0; i < V; i++) { const float * v = &z[i][(size_t) j * VOCAB]; int top = 0; for (int k = 1; k < VOCAB; k++) if (v[k] > v[top]) top = k; double s = 0; for (int k = 0; k < VOCAB; k++) s += std::exp((double) v[k] - v[top]); const double lg = std::log(s) + v[top];
                if (i == 0) first = top, log0 = lg; double d = 0; if (i) for (int k = 0; k < VOCAB; k++) { const double a = u[k] - log0; d += std::exp(a) * (a - (v[k] - lg)); }
                r[1 + 3 * i] = d; r[2 + 3 * i] = top == first; r[3 + 3 * i] = lg - v[tok[place[p + j] + 1]]; } } }
    FILE * o = fopen(path, "wb"); fwrite(row.data(), 4, row.size(), o); fclose(o);
    for (int i = 0; i < V; i++) { double a = 0, b = 0, s = 0, e = 0; for (int p = 0; p < P; p++) { const float * r = &row[(size_t) p * W]; a += r[1 + 3 * i]; b += (double) r[1 + 3 * i] * r[1 + 3 * i]; s += r[2 + 3 * i]; e += r[3 + 3 * i]; } a /= P;
        printf("%-12s KL %.4f +- %.4f, same first word %.1f %%, loss on the real word %.4f (%d places)\n", vs[i].name.c_str(), a, std::sqrt((b / P - a * a) / P), 100 * s / P, e / P, P); }
}

int main(int c, char ** a) {
    if (c < 10) { fprintf(stderr, "cleaner HF PACKED TOKENS SEQ N SKIP STEP OUT VERSION..\n"); return 1; }
    Weights w(a[1]); Shelf shelf(a[2]); auto tok = read_tokens(a[3]); const int L = atoi(a[4]), n = std::min<int>(atoi(a[5]), tok.size()) / L * L; tok.resize(n);
    if (const char * m = getenv("WRITTEN")) { written = read_tokens(m); if ((int) written.size() < n || n != L) { fprintf(stderr, "WRITTEN needs one conversation of the same length\n"); return 1; } answer.resize(n); for (int t = 0; t < n; t++) answer[t] = !written[t] ? t : t && written[t - 1] ? answer[t - 1] : t; }
    Forward f{w, L, {}, false}; std::vector<Version> vs; vs.push_back(parse("e", vs)); for (int i = 9; i < c; i++) vs.push_back(parse(a[i], vs));
    Store store{w, shelf}; for (auto & v : vs) store.six |= v.bits == '6', store.three |= v.bits == '3'; prepare_turns(L); for (auto & v : vs) f.embed(tok, v.x);
    const auto own = [](int l, const char * s) { return Weights::layer(l, s); }; const double start = omp_get_wtime(); double looking = 0, waiting = 0; std::thread ahead([&] { store.fetch(0); });
    Buf xn((size_t) n * D), y((size_t) n * D), qg((size_t) n * 2 * QD), kv((size_t) n * 2 * KD), at((size_t) n * QD); Four m1, m2;
    for (int l = 0; l < LAYERS; l++) { double t0 = omp_get_wtime(); ahead.join(); waiting += omp_get_wtime() - t0; ahead = std::thread([&, l] { if (l + 1 < LAYERS) store.fetch(l + 1); });
        const std::string p = "layer" + std::to_string(l) + "."; Four qm, km, om; t0 = omp_get_wtime();
        store.get(p + "q_gate", {own(l, "self_attn.q_proj.weight")}, false, qm); store.get(p + "k_v", {own(l, "self_attn.k_proj.weight"), own(l, "self_attn.v_proj.weight")}, false, km); store.get(p + "o", {own(l, "self_attn.o_proj.weight")}, false, om);
        for (auto & V : vs) { rmsnorm(V.x.data(), n, w.bf16(own(l, "input_layernorm.weight")), xn.data()); Split s; split(xn.data(), xn.size(), s, false); V.k.resize((size_t) n * KD); V.v.resize((size_t) n * KD);
            mul(s, n, qm.of(V.bits), 2 * QD, D, qg.data(), false); mul(s, n, km.of(V.bits), 2 * KD, D, kv.data(), false);
            #pragma omp parallel for
            for (int t = 0; t < n; t++) { memcpy(&V.k[(size_t) t * KD], &kv[(size_t) t * 2 * KD], KD * 4); memcpy(&V.v[(size_t) t * KD], &kv[(size_t) t * 2 * KD + KD], KD * 4); for (int g = 0; g < KVH; g++) turn(&V.k[(size_t) t * KD + g * HD], t % L); }
            attend(V, V.source < 0 ? V : vs[V.source], qg, n, L, at); split(at.data(), at.size(), s, false); mul(s, n, om.of(V.bits), D, QD, y.data(), false); add(V.x, y); }
        looking += omp_get_wtime() - t0;
        std::vector<Buf> in(vs.size()), out(vs.size()); std::vector<std::vector<std::vector<int>>> rows(vs.size()); std::vector<std::vector<std::vector<float>>> share(vs.size());
        for (size_t i = 0; i < vs.size(); i++) { in[i].resize((size_t) n * D); out[i].assign((size_t) n * D, 0.f); rmsnorm(vs[i].x.data(), n, w.bf16(own(l, "post_attention_layernorm.weight")), in[i].data()); if (l) f.route(l, in[i].data(), n, rows[i], share[i]); }
        for (int e = -1; e < (l ? EXPERTS : 0); e++) { const int H = l ? EH : DENSE_H; const std::string k = p + (e >= 0 ? "expert" + std::to_string(e) : l ? "shared" : "dense");
            const auto name = [&](const char * x) { return e >= 0 ? Weights::expert(l, e, x) : own(l, (std::string(l ? "mlp.shared_experts." : "mlp.") + x + ".weight").c_str()); };
            store.get(k + ".in", {name("gate_proj"), name("up_proj")}, e >= 0, m1); store.get(k + ".down", {name("down_proj")}, e >= 0, m2);
            for (size_t i = 0; i < vs.size(); i++) { const int m = e >= 0 ? rows[i][e].size() : n; if (!m) continue; Buf b((size_t) m * D), o((size_t) m * D), gu((size_t) m * 2 * H), z((size_t) m * H); const auto place = [&](int j) { return (size_t) (e >= 0 ? rows[i][e][j] : j) * D; };
                #pragma omp parallel for
                for (int j = 0; j < m; j++) memcpy(&b[(size_t) j * D], &in[i][place(j)], D * 4);
                Split s; split(b.data(), b.size(), s, false); mul(s, m, m1.of(vs[i].bits), 2 * H, D, gu.data(), false);
                #pragma omp parallel for
                for (int j = 0; j < m; j++) { const float * g = &gu[(size_t) j * 2 * H], * u = g + H; float * d = &z[(size_t) j * H]; for (int q = 0; q < H; q++) d[q] = g[q] / (1 + std::exp(-g[q])) * u[q]; }
                split(z.data(), z.size(), s, false); mul(s, m, m2.of(vs[i].bits), D, H, o.data(), false);
                #pragma omp parallel for
                for (int j = 0; j < m; j++) { float * d = &out[i][place(j)]; const float r = e >= 0 ? share[i][e][j] : 1; const float * u = &o[(size_t) j * D]; for (int q = 0; q < D; q++) d[q] += r * u[q]; } } }
        for (size_t i = 0; i < vs.size(); i++) add(vs[i].x, out[i]);
        fprintf(stderr, "layer %d %.0f s (attention %.0f, waiting for the disk %.0f)\n", l, omp_get_wtime() - start, looking, waiting); }
    ahead.join(); printf("expert weights: error of 4 bits %.1f dB, of 6 bits %.1f dB; %.0f s\n", 10 * std::log10(store.error[0] / store.size), 10 * std::log10(store.error[1] / store.size + 1e-30), omp_get_wtime() - start);
    for (auto & v : vs) f.final_norm(v.x); compare(f, vs, tok, L, atoi(a[6]), atoi(a[7]), a[8]);
}
