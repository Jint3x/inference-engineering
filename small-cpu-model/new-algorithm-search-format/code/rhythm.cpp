// rhythm READY TRACE WORDS ROUNDS : the expert part of real passes (recorded choices), orders and fetching taking turns on the same choices
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
struct Way { const char * name; int order, most; bool paced; };   // order: 0 as today, 1 every thread a quarter of every expert, 2 the same alternating
int main(int c, char ** v) {
    Engine e(v[1], "-", 4, 4096); const int M = atoi(v[3]), R = atoi(v[4]); std::vector<uint8_t> tr((size_t) 4096 * 27 * 16); { FILE * f = fopen(v[2], "rb"); if (fread(tr.data(), 1, tr.size(), f) != tr.size()) return 1; }
    std::vector<XQ<D>> q(8); for (int m = 0; m < 8; m++) { for (int i = 0; i < D; i++) q[m].q[i] = (i * 7 + m * 13) % 100 - 50; for (int g = 0; g < D / G; g++) q[m].scale[g] = .01f, q[m].off[g] = 0; }
    const double cost[9] = {0, 3.51, 4.86, 5.84, 6.93, 8.3, 9.4, 10.7, 12.0};
    std::vector<Way> ways = {{"as today", 0, 256, false}, {"quarters", 1, 256, false}, {"quarters, 4096 ahead", 1, 4096, true}, {"alternating, 4096 ahead", 2, 4096, true}, {"alternating, 8192 ahead", 2, 8192, true}, {"alternating, 12000 ahead", 2, 12000, true}};
    std::vector<std::vector<double>> ms(ways.size() + 1); std::atomic<long> sink{0}; struct Task { int e, n; }; uint32_t seed = c > 5 ? atoi(v[5]) : 1;
    for (int r = 0; r < R; r++) { const int at = (seed = seed * 1103515245 + 12345) / 65536 % (4096 - M); std::vector<std::vector<Task>> all(28); for (int l = 1; l < 28; l++) { int n[EXPERTS] = {}; for (int m = 0; m < M; m++) for (int i = 0; i < 16; i++) n[tr[((size_t) (at + m) * 27 + l - 1) * 16 + i]]++; for (int k = 0; k < EXPERTS; k++) if (n[k]) all[l].push_back({k, n[k]}); }
        for (size_t w = 0; w <= ways.size(); w++) { const size_t which = (w + r) % (ways.size() + 1); const double a = now();
            if (which == ways.size()) { e.pool.run([&](int t) { __m512i z = _mm512_setzero_si512(); for (int l = 1; l < 28; l++) { for (auto & k : all[l]) { const Mlp & E = e.layers[l].experts[k.e]; const uint8_t * b = E.slices + E.slice * 4 * t; for (size_t i = 0; i < E.slice * 4; i += 64) { _mm_prefetch((const char *) b + i + 4096, _MM_HINT_T1); z = _mm512_xor_si512(z, _mm512_load_si512(b + i)); } } e.pool.barrier(); } sink += _mm512_reduce_add_epi64(z); }); ms[which].push_back(1e3 * (now() - a)); continue; }
            const Way & y = ways[which]; std::vector<std::vector<Task>> go = all; std::vector<double> mean(28); for (int l = 1; l < 28; l++) { double s = 0; for (auto & k : all[l]) s += cost[k.n]; mean[l] = s / all[l].size(); }
            if (y.order == 2) for (int l = 1; l < 28; l++) { auto left = all[l]; std::sort(left.begin(), left.end(), [](auto & a, auto & b) { return a.n < b.n; }); go[l].clear(); double store = 0; while (!left.empty()) { const bool heavy = store <= 0; const Task k = heavy ? left.back() : left.front(); if (heavy) left.pop_back(); else left.erase(left.begin()); store += cost[k.n] - mean[l]; go[l].push_back(k); } }
            e.pool.run([&](int t) { alignas(64) static thread_local float out[8][D]; const XQ<D> * px[8]; float * py[8], g[8]; for (int i = 0; i < 8; i++) px[i] = &q[i], py[i] = out[i], g[i] = 1; tape.clear(); tape.most = y.most;
                for (int l = 1; l < 28; l++) { auto & T = go[l]; if (t == 0) e.share_f.give(0, 4, T.size() * 8), e.share_f.give(1, 4, T.size() * 8), e.share_f.give(2, 4, T.size() * 8), e.share_f.give(3, 4, T.size() * 8); e.pool.barrier(); const uint32_t first = tape.tail; const int total = T.size() * 8;
                    if (y.order == 0) { for (int i = total * t / 4, z = total * (t + 1) / 4; i < z;) { const int k = i / 8, j = std::min(z, (k + 1) * 8); const Mlp & E = e.layers[l].experts[T[k].e]; tape.push(E.slices + E.slice * (i % 8 * 2), E.slice * (j - i) * 2); i = j; } tape.here(first); tape.pace = 0;
                        for (int i, i1; e.take(e.share_f, t, 1, i, i1);) { const Task & k = T[i / 8]; for (int s = i % 8 * 2; s < i % 8 * 2 + 2; s++) e.slice(e.layers[l].experts[k.e], s, px, g, k.n, py); } }
                    else { for (auto & k : T) { const Mlp & E = e.layers[l].experts[k.e]; tape.push(E.slices + E.slice * 4 * t, E.slice * 4); } tape.here(first); for (auto & k : T) { tape.pace = y.paced ? (int) (256 * cost[k.n] / mean[l]) : 0; for (int s = 4 * t; s < 4 * t + 4; s++) e.slice(e.layers[l].experts[k.e], s, px, g, k.n, py); } }
                    e.pool.barrier(); } sink += (long) out[0][3]; tape.pace = 0; });
            ms[which].push_back(1e3 * (now() - a)); } }
    auto med = [](std::vector<double> x, double f) { std::sort(x.begin(), x.end()); return x[(size_t) (x.size() * f)]; };
    for (size_t w = 0; w <= ways.size(); w++) { std::vector<double> ra; for (size_t i = 0; i < ms[w].size(); i++) ra.push_back(ms[w][i] / ms[0][i]); printf("%-26s %6.1f ms, best tenth %.1f, against today %.3f\n", w < ways.size() ? ways[w].name : "plain read", med(ms[w], .5), med(ms[w], .1), med(ra, .5)); }
}
