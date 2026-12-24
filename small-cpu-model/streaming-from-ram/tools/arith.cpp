// arith MODEL WEIGHTS SECONDS: a pass with its real weights against the same pass where every layer uses one layer's weights and every expert is the same one, so all weights are in the caches
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 4096); Reader r(e); auto text = read_tokens("../mt/c1.tok"); r.forward(text.data(), 1024, 0); std::vector<float> z((size_t) 16 * VOCAB); auto now = [] { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; };
    struct D { const uint8_t * kv, * q, * o, * s; std::vector<const uint8_t *> x; }; std::vector<D> real; for (auto & L : e.layers) { D d{L.kv.data, L.q_gate.data, L.out.data, L.shared.slices, {}}; for (auto & x : L.experts) d.x.push_back(x.slices); real.push_back(d); }
    auto alias = [&](int how) { int l = 0; for (auto & L : e.layers) { const D & d = real[how & 1 && l > 1 && L.kv.bits == e.layers[1].kv.bits ? 1 : l]; L.kv.data = d.kv; L.q_gate.data = d.q; L.out.data = d.o; if (l > 1 && how & 1) L.shared.slices = real[1].s; else L.shared.slices = real[l].s; for (size_t i = 0; i < L.experts.size(); i++) L.experts[i].slices = how & 2 && l > 0 ? real[1].x[0] : real[l].x[i]; l++; } };
    const char * name[] = {"real weights", "dense parts in cache", "experts in cache", "all in cache"}; const int W[] = {1, 2, 4, 8}; std::vector<double> t[4][4], u[4][4]; const double end = now() + atof(v[3]);
    for (int q = 0; now() < end; q++) for (int w = 0; w < 4; w++) for (int j = 0; j < 4; j++) { const int k = (j + q) % 4; alias(k); e.used_experts = 0; const double a = now(); e.forward(&text[1024 + (q % 200) * 40 + 8 * w], W[w], 1024); t[k][w].push_back(now() - a); u[k][w].push_back(e.used_experts); }
    auto med = [](std::vector<double> x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
    for (int k = 0; k < 4; k++) { printf("%-22s", name[k]); for (int w = 0; w < 4; w++) printf("  %d words %6.2f ms (%4.0f experts)", W[w], 1e3 * med(t[k][w]), med(u[k][w])); printf("  %zu rounds\n", t[k][0].size()); }
}
