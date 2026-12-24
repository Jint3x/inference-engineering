// doubt MODEL SMALL NAME SEQ OUT POLICY...: loss when some words are read with only the upper bits of every weight (layers 0 to 26). The coarse weights are the same codes with a
// coarser level table. Policy "DEPTH:LIMIT[:REDO]": words whose doubt is below LIMIT x mean use DEPTH bits, and are read again with 4 if the coarse result's top word is below REDO.
#include "engine.h"
#include "reader.h"
#include <chrono>
#include <map>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Luts { std::vector<std::pair<__m512i *, std::array<__m512i, 5>>> all; void use(int d) { for (auto & x : all) *x.first = x.second[d]; } } luts;
static void add(Mat & m) {
    if (m.bits != PAIRS && m.bits != DUO) return; alignas(64) uint8_t t[64], o[64]; _mm512_store_si512(t, m.lut); long n[16] = {}; for (size_t i = 0; i < 65536; i++) n[m.data ? m.data[4096 + i] & 15 : 0]++;
    std::array<__m512i, 5> a; a[4] = m.lut; for (int d = 1; d < 4; d++) { const int k = 16 >> d; for (int c = 0; c < 16; c += k) { double s = 0, w = 0; for (int i = c; i < c + k; i++) { const double g = m.data ? n[i] + 1 : 1; s += g * t[i]; w += g; } for (int i = c; i < c + k; i++) for (int r = 0; r < 64; r += 16) o[r + i] = std::lrint(s / w); } a[d] = _mm512_load_si512(o); } luts.all.push_back({&m.lut, a});
}
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Reader fast(e); const std::string name = v[3]; const int L = atoi(v[4]); auto tok = read_tokens((name + ".bin").c_str()); std::vector<int32_t> mask; if (FILE * f = fopen((name + ".mask").c_str(), "rb")) { fclose(f); mask = read_tokens((name + ".mask").c_str()); } std::vector<float> ref(tok.size() * D); { FILE * f = fopen((name + ".hidden").c_str(), "rb"); if (fread(ref.data(), 4, ref.size(), f) != ref.size()) return 1; fclose(f); }
    for (int l = 0; l < 27; l++) { Layer & y = e.layers[l]; add(y.kv); add(y.q_gate); add(y.out); auto mlp = [](Mlp & m) { m.gate_up.data = m.down.data = m.slices; add(m.gate_up); add(m.down); m.gate_up.data = m.down.data = nullptr; }; mlp(y.shared); for (auto & x : y.experts) mlp(x); } printf("%zu level tables\n", luts.all.size());
    { std::vector<double> mean(D); static std::vector<float> sq(VOCAB); }
    float * z0 = (float *) big_alloc((size_t) VOCAB * 4), * z = (float *) big_alloc((size_t) VOCAB * 4), * hn = (float *) big_alloc((size_t) VOCAB * 4); e.pool.run([&](int t) { for (int k = VOCAB * (long) t / 4; k < VOCAB * (long) (t + 1) / 4; k++) { double s = 0; for (int i = 0; i < D; i++) { const float x = bf16_to_float(e.exact[(size_t) k * D + i]); s += x * x; } hn[k] = s; } });
    auto scores = [&](const float * h, float * o) { e.pool.run([&](int t) { for (int k = VOCAB * (long) t / 4; k < VOCAB * (long) (t + 1) / 4; k++) o[k] = Engine::dot_bf16(e.exact + (size_t) k * D, h); }); };
    auto soft = [&](float * o) { float m = *std::max_element(o, o + VOCAB); double s = 0; for (int k = 0; k < VOCAB; k++) { o[k] = std::exp(o[k] - m); s += o[k]; } for (int k = 0; k < VOCAB; k++) o[k] /= s; };
    // spread of the output rows under a distribution; the trace of their covariance, from the most likely words
    auto spread = [&](const float * p) { std::vector<double> m(D); double s = 0; for (int k = 0; k < VOCAB; k++) { if (p[k] < 1e-4) continue; s += p[k] * hn[k]; for (int i = 0; i < D; i++) m[i] += p[k] * bf16_to_float(e.exact[(size_t) k * D + i]); } double q = 0; for (double x : m) q += x * x; return std::max(0.0, s - q); };
    std::vector<int> places; const int ch = tok.size() / L; for (int s = 0; s < ch; s++) for (int i = mask.empty() ? L / 2 : 0; i < L - 1; i++) if (mask.empty() || mask[(size_t) s * L + i + 1]) places.push_back(s * L + i);
    const int most = getenv("MOST") ? atoi(getenv("MOST")) : 1 << 30; std::vector<double> doubt(tok.size()); double mean = 0; for (int p : places) { scores(&ref[(size_t) p * D], z0); soft(z0); doubt[p] = spread(z0); mean += doubt[p] / places.size(); }
    FILE * out = fopen(v[5], "w"); fprintf(out, "policy place doubt depth kl top_ref top_ours same\n");
    for (int q = 6; q < c; q++) { int depth = 4; float limit = 0, redo = 0; sscanf(v[q], "%d:%f:%f", &depth, &limit, &redo); double kl = 0, kl2 = 0, same = 0, bits = 0; long n = 0, again = 0; const double t0 = now(); std::vector<char> ours(tok.size()); for (int p : places) ours[p] = 1;
        for (int s = 0; s < ch; s++) for (int i = 0; i < L && n < most;) { const int p = s * L + i; if (!ours[p]) { int j = i; while (j < L && !ours[s * L + j] && j - i < 1024) j++; luts.use(4); if (j - i >= 32) fast.forward(&tok[p], j - i, i); else e.forward(&tok[p], j - i, i); i = j; continue; }
            int d = doubt[p] < limit * mean ? depth : 4; luts.use(d); e.forward(&tok[p], 1, i); scores(e.hidden, z); soft(z); bits += d; if (d < 4 && *std::max_element(z, z + VOCAB) < redo) { luts.use(4); e.forward(&tok[p], 1, i); scores(e.hidden, z); soft(z); bits += 4; again++; }
            scores(&ref[(size_t) p * D], z0); soft(z0); double x = 0; for (int k = 0; k < VOCAB; k++) if (z0[k] > 1e-12) x += z0[k] * std::log(z0[k] / std::max(z[k], 1e-30f)); const int a = std::max_element(z0, z0 + VOCAB) - z0, b = std::max_element(z, z + VOCAB) - z; kl += x; kl2 += x * x; same += a == b; n++; fprintf(out, "%s %d %.5f %d %.6f %.5f %.5f %d\n", v[q], p, doubt[p] / mean, d, x, z0[a], z[b], a == b); i++; }
        const double k = kl / n; printf("%-14s KL %.4f +- %.4f, same first word %.1f %%, bits per weight %.2f, read again %.1f %% (%ld words, %.0f s)\n", v[q], k, std::sqrt((kl2 / n - k * k) / n), 100 * same / n, bits / n, 100. * again / n, n, now() - t0); fflush(stdout); }
}
