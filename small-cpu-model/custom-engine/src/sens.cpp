// How much does the loss grow if one part of a group of layers gets fewer bits? Swaps matrices of a second file into the
// running engine and measures the KL distance to the original model.
// sens BASE.mcq[,..] SWAP.mcq WEIGHTS_DIR NAME SEQ CHUNKS OUT.txt [USE]     NAME.bin: tokens, NAME.hidden: final states of the original model; USE: tokens of each sequence to use
// Groups and not single layers: any change, however small, flips a few expert choices, and that alone costs about as much
// KL as one part of one layer. Only at the size of whole groups do the losses add up.
#include "reader.h"
#include <map>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
struct Shelf {   // reads single matrices from packed files
    std::map<std::string, std::pair<FILE *, long>> at;
    explicit Shelf(const std::string & paths) { size_t a = 0; while (a <= paths.size()) { const size_t b = std::min(paths.find(',', a), paths.size()); FILE * f = fopen(paths.substr(a, b - a).c_str(), "rb"); if (!f) { perror("open"); exit(1); } fseeko(f, 0, SEEK_END); const long end = ftello(f); fseeko(f, 0, SEEK_SET);
            QMat q; std::string n; while (true) { const long p = ftello(f); if (p >= end || !q.read_header(f, n)) break; if (ftello(f) + (long) q.pending > end) break; at[n.substr(0, n.find('@'))] = {f, p}; q.skip_data(f); } a = b + 1; } }
    QMat get(const std::string & n) { auto i = at.find(n); if (i == at.end()) { fprintf(stderr, "no %s\n", n.c_str()); exit(1); } QMat q; std::string s; fseeko(i->second.first, i->second.second, SEEK_SET); q.read_header(i->second.first, s); if (!q.read_data(i->second.first)) exit(1); return q; }
};
int main(int c, char ** v) {
    if (c < 8) return 1; Engine e(v[1], v[3], 4, 1024); Shelf a(v[1]), b(v[2]); auto all_tok = read_tokens((std::string(v[4]) + ".bin").c_str()); const int L0 = atoi(v[5]), S = atoi(v[6]), L = c > 8 ? atoi(v[8]) : L0; std::vector<int32_t> tok; for (int s = 0; s < S; s++) tok.insert(tok.end(), all_tok.begin() + s * L0, all_tok.begin() + s * L0 + L); FILE * out = fopen(v[7], "a");
    constexpr int TOP = 256, SKIP = 64; const int N = L * S; std::vector<float> state((size_t) (LAYERS + 1) * N * D), hid((size_t) N * D);
    Reader r(e); if (!r.ready()) return puts("needs AMX"); if (L > Reader::MOST) return 1;   // BF16 inputs: with int8 inputs, any change redraws the rounding noise of all later layers, which hides small effects
    auto run = [&](int l0, bool save) {   // all chunks from layer l0 on
        for (int s = 0; s < S; s++) { r.M = L; r.blocks = (L + 15) / 16; r.pos = 0; const size_t at = (size_t) s * L * D, all = (size_t) L * D * 4;
            if (save) for (int m = 0; m < L; m++) { const uint16_t * w = e.embed.data() + (size_t) tok[s * L + m] * D; for (int k = 0; k < D; k++) r.x[(size_t) m * D + k] = bf16_to_float(w[k]); } else memcpy(r.x, &state[(size_t) l0 * N * D + at], all);
            for (int l = l0; l < LAYERS; l++) { if (save) memcpy(&state[(size_t) l * N * D + at], r.x, all); e.pool.run([&](int t) { r.attention(t, l); r.ffn(t, l); }); }
            e.pool.run([&](int t) { for (int m = L * t / e.T; m < L * (t + 1) / e.T; m++) Engine::norm(r.x + (size_t) m * D, e.final_norm, r.xn + (size_t) m * D); }); memcpy(&hid[at], r.xn, all); } };
    { FILE * f = fopen((std::string(v[4]) + ".hidden").c_str(), "rb"); if (!f) return 1; for (int s = 0; s < S; s++) { fseeko(f, (size_t) s * L0 * D * 4, SEEK_SET); if (fread(&hid[(size_t) s * L * D], 4, (size_t) L * D, f) != (size_t) L * D) return 1; } fclose(f); } double t0 = now();
    std::vector<int> pos; for (int s = 0; s < S; s++) for (int i = SKIP; i < L; i += 2) pos.push_back(s * L + i); const int P = pos.size(); std::vector<int> id((size_t) P * TOP); std::vector<float> lp((size_t) P * TOP), tail(P); constexpr int Q = 16; std::vector<float> z((size_t) Q * VOCAB);
    for (int p = 0; p < P; p += Q) { const int n = std::min(Q, P - p); std::atomic<int> at{0}; e.pool.run([&](int t) { for (int k = VOCAB * (long) t / 4; k < VOCAB * (long) (t + 1) / 4; k++) for (int j = 0; j < n; j++) z[(size_t) j * VOCAB + k] = Engine::dot_bf16(e.exact + (size_t) k * D, &hid[(size_t) pos[p + j] * D]); e.pool.barrier();
            for (int j; (j = at.fetch_add(1)) < n;) { const float * y = &z[(size_t) j * VOCAB]; std::vector<int> o(VOCAB); for (int k = 0; k < VOCAB; k++) o[k] = k; std::partial_sort(o.begin(), o.begin() + TOP, o.end(), [&](int a, int b) { return y[a] > y[b]; }); double all = 0, top = 0; for (int k = 0; k < VOCAB; k++) { const double x = std::exp((double) y[k] - y[o[0]]); all += x; } for (int k = 0; k < TOP; k++) top += std::exp((double) y[o[k]] - y[o[0]]);
                for (int k = 0; k < TOP; k++) { id[(size_t) (p + j) * TOP + k] = o[k]; lp[(size_t) (p + j) * TOP + k] = y[o[k]] - y[o[0]] - std::log(all); } tail[p + j] = 1 - top / all; } }); }
    double mean_tail = 0; for (float x : tail) mean_tail += x / P; printf("%d positions, %.2f%% of the chance outside the best %d words, %.1f s\n", P, 100 * mean_tail, TOP, now() - t0); fflush(stdout);
    std::vector<double> kl(P); auto distance = [&](double & se) { e.pool.run([&](int t) { for (int p = P * t / 4; p < P * (t + 1) / 4; p++) { const float * h = &hid[(size_t) pos[p] * D]; float y[TOP]; double sum = 0, base = 0, m = -1e30; for (int k = 0; k < TOP; k++) { y[k] = Engine::dot_bf16(e.exact + (size_t) id[(size_t) p * TOP + k] * D, h); m = std::max(m, (double) y[k]); } double pm = 0; for (int k = 0; k < TOP; k++) { sum += std::exp(y[k] - m); pm += std::exp((double) lp[(size_t) p * TOP + k]); }
                double k0 = 0; for (int k = 0; k < TOP; k++) { const double q = std::exp((double) lp[(size_t) p * TOP + k]) / pm; k0 += q * (lp[(size_t) p * TOP + k] - std::log(pm) - (y[k] - m - std::log(sum))); } (void) base; kl[p] = k0 * pm; } });
        double a = 0, b = 0; for (double x : kl) a += x, b += x * x; a /= P; se = std::sqrt((b / P - a * a) / P); return a; };
    double se; t0 = now(); run(0, true); const double base = distance(se); std::vector<double> kl0 = kl; printf("base: KL %.5f +- %.5f  (%.1f s)\n", base, se, now() - t0); fprintf(out, "base all %.6f %.6f\n", base, se); const size_t mark = e.used; t0 = now();
    const int cut[] = {0, 1, 7, 14, 21, 28}; const char * what[] = {"q_gate", "k_v", "o", "shared", "expert.in", "expert.down"};
    auto swap = [&](int l, int part) { const std::string n = "layer" + std::to_string(l) + "."; Layer & y = e.layers[l]; auto one = [&](const std::string & k) { return e.keep(b.get(n + k)); };
        if (part == 0) y.q_gate = one("q_gate"); else if (part == 1) y.kv = one("k_v"); else if (part == 2) y.out = one("o"); else if (part == 3) { const std::string m = n + (l ? "shared" : "dense"); y.shared = e.keep_mlp(b.get(m + ".in"), b.get(m + ".down")); }
        else if (l) for (int k = 0; k < EXPERTS; k++) { const std::string x = n + "expert" + std::to_string(k); y.experts[k] = e.keep_mlp((part == 4 ? b : a).get(x + ".in"), (part == 5 ? b : a).get(x + ".down")); } };
    for (int g = 4; g >= 0; g--) for (int part = 0; part < (g ? 6 : 4); part++) {
        const auto keep = e.layers; e.used = mark; for (int l = cut[g]; l < cut[g + 1]; l++) swap(l, part);
        run(cut[g], false); const double k = distance(se); double d2 = 0; for (int p = 0; p < P; p++) d2 += (kl[p] - kl0[p]) * (kl[p] - kl0[p]); se = std::sqrt((d2 / P - (k - base) * (k - base)) / P); fprintf(out, "%d-%d %s %.6f %.6f\n", cut[g], cut[g + 1] - 1, what[part], k - base, se); fflush(out); printf("layers %d-%d %s: KL %+.5f +- %.5f  (%.0f s)\n", cut[g], cut[g + 1] - 1, what[part], k - base, se, now() - t0); fflush(stdout); e.layers = keep;
    }
}
