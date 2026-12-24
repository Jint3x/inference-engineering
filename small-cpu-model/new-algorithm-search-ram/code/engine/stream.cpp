// stream MODEL SMALL: four threads work through cold expert pieces with the tape, n words per piece, for several ways of fetching ahead. us per 209 KB piece.
#include "engine.h"
#include <chrono>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 4096); static XQ<D> xs[16]; for (int m = 0; m < 16; m++) { alignas(64) float a[D]; for (int i = 0; i < D; i++) a[i] = std::sin(i * 0.37 + m); quantize<D>(a, xs[m]); }
    struct Set { const char * n; std::function<void()> f; }; std::vector<Set> sets = SETS; const int S = sets.size(); int at = 0; const int NS[] = {1, 2, 4, 8}; std::vector<std::vector<std::vector<double>>> res(S, std::vector<std::vector<double>>(4)); const char * mix = "1111112112311142181121131"; // like a pass with 8 words
    std::vector<std::vector<double>> rm(S);
    for (int r = 0; r < 13; r++) for (int q = 0; q < 5; q++) for (int s = 0; s < S; s++) { sets[s].f(); const int l = 1 + at % 26; at += 5; const double a = now(); static std::atomic<int> done; done = 0; e.pool.run([&](int t) { alignas(64) static thread_local float out[16][D]; const XQ<D> * px[16]; float w[16], * py[16]; for (int m = 0; m < 16; m++) px[m] = &xs[m], w[m] = 0.2f, py[m] = out[m];
            tape.clear(); for (int i = 0; i < 24; i++) { const Mlp & X = e.layers[l].experts[t * 40 + i]; tape.push(X.slices, X.slice * X.n); } tape.here(0);
            for (int i = 0; i < 24; i++) { const Mlp & X = e.layers[l].experts[t * 40 + i]; const int n = q < 4 ? NS[q] : mix[i] - '0'; for (int s = 0; s < X.n; s++) e.slice(X, s, px, w, n, py); } });
        const double d = (now() - a) / (24 * 8) * 1e6; if (q < 4) res[s][q].push_back(d); else rm[s].push_back(d); }
    for (int s = 0; s < S; s++) { printf("%-26s", sets[s].n); for (int q = 0; q < 4; q++) { auto & x = res[s][q]; std::sort(x.begin(), x.end()); printf(" %d: %5.1f", NS[q], x[x.size() / 2]); } auto & x = rm[s]; std::sort(x.begin(), x.end()); printf("  mixed: %5.1f\n", x[x.size() / 2]); }
}
