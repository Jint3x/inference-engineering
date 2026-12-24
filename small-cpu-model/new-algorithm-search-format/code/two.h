// Runs several versions of the model side by side over the same words. Each version has its own weights for its own pass, and a rule
// from which version it takes the keys and values of earlier words.
#pragma once
#include "../eng/forward.h"
#include "../eng/qformat.h"
#include <map>
struct Shelf {   // single matrices from packed files, turned into BF16
    std::map<std::string, std::pair<FILE *, long>> at;
    explicit Shelf(const std::string & paths) { size_t a = 0; while (a <= paths.size()) { const size_t b = std::min(paths.find(',', a), paths.size()); FILE * f = fopen(paths.substr(a, b - a).c_str(), "rb"); if (!f) { perror("open"); exit(1); } fseeko(f, 0, SEEK_END); const long end = ftello(f); fseeko(f, 0, SEEK_SET);
            QMat q; std::string n; while (true) { const long p = ftello(f); if (p >= end || !q.read_header(f, n)) break; if (ftello(f) + (long) q.pending > end) break; at[n.substr(0, n.find('@'))] = {f, p}; q.skip_data(f); } a = b + 1; } }
    void get(const std::string & n, Buf16 & w) { auto i = at.find(n); if (i == at.end()) { fprintf(stderr, "no %s\n", n.c_str()); exit(1); } QMat q; std::string s; fseeko(i->second.first, i->second.second, SEEK_SET); q.read_header(i->second.first, s); if (!q.read_data(i->second.first)) exit(1); w.resize((size_t) q.rows * q.cols);
        #pragma omp parallel for
        for (int k = 0; k < q.blocks(); k++) { const uint8_t * p = q.data.data() + q.block_offset(k), * c = p + q.scale_bytes(); const int m = q.order == BY_ROWS ? q.groups() : q.strips(); uint8_t win[G][R16];
            for (int j = 0; j < m; j++) { const int st = q.order == BY_ROWS ? k : j, gr = q.order == BY_ROWS ? j : k, b = q.bits[gr]; unpack_group(c, b, win); c += 64 * b; for (int r = 0; r < 16; r++) { const float f = q.base * scale_value(p[j * 16 + r]); for (int x = 0; x < G; x++) { const float y = f * q.levels[b].c[win[x][r]]; uint32_t u; memcpy(&u, &y, 4); w[(size_t) (st * 16 + r) * q.cols + gr * G + x] = (u + 0x7fff + (u >> 16 & 1)) >> 16; } } } } }
};
inline void sum_kl(const Forward & f, const Buf & ref, const Buf & h, int L, int skip, const char * label, FILE * per = nullptr) {
    const int n = h.size() / D; std::vector<int> pos; for (int t = 0; t < n; t++) if (t % L >= skip && (t % L) % 3 == 0) pos.push_back(t); const int P = pos.size(), Q = 64; std::vector<double> kl(P); std::vector<int> same(P);
    for (int p = 0; p < P; p += Q) { const int m = std::min(Q, P - p); Buf a((size_t) m * D), b((size_t) m * D), x((size_t) m * VOCAB), y((size_t) m * VOCAB); for (int i = 0; i < m; i++) { memcpy(&a[(size_t) i * D], &ref[(size_t) pos[p + i] * D], D * 4); memcpy(&b[(size_t) i * D], &h[(size_t) pos[p + i] * D], D * 4); }
        const_cast<Forward &>(f).logits(a.data(), m, x.data()); const_cast<Forward &>(f).logits(b.data(), m, y.data());
        #pragma omp parallel for
        for (int i = 0; i < m; i++) { const float * u = &x[(size_t) i * VOCAB], * v = &y[(size_t) i * VOCAB]; int iu = 0, iv = 0; for (int k = 1; k < VOCAB; k++) { if (u[k] > u[iu]) iu = k; if (v[k] > v[iv]) iv = k; } double su = 0, sv = 0; for (int k = 0; k < VOCAB; k++) su += std::exp((double) u[k] - u[iu]), sv += std::exp((double) v[k] - v[iv]);
            double d = 0; for (int k = 0; k < VOCAB; k++) { const double lu = (double) u[k] - u[iu] - std::log(su); d += std::exp(lu) * (lu - ((double) v[k] - v[iv] - std::log(sv))); } kl[p + i] = d; same[p + i] = iu == iv; } }
    double a = 0, b = 0, s = 0; for (int p = 0; p < P; p++) a += kl[p], b += kl[p] * kl[p], s += same[p]; a /= P; printf("%-44s KL %.4f +- %.4f, same first word %.1f %% (%d places)\n", label, a, std::sqrt((b / P - a * a) / P), 100 * s / P, P); fflush(stdout); if (per) fwrite(kl.data(), 8, P, per);
}
