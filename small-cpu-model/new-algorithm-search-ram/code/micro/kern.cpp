// Time of one 107 KB expert slice for n words when it already lies in the L2, and when it comes from RAM. Four cores at once.
#include "../ce/eng/engine.h"
#include <chrono>
#include <mutex>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int, char ** v) {
    TAPE = 0; Engine e(v[1], v[2], 4, 4096); const Mlp & m0 = e.layers[1].experts[0]; printf("slice %zu bytes, %d slices per expert\n", m0.slice, m0.n);
    static XQ<D> xs[16]; for (int m = 0; m < 16; m++) { alignas(64) float a[D]; for (int i = 0; i < D; i++) a[i] = std::sin(i * 0.37 + m); quantize<D>(a, xs[m]); }
    double hot[17] = {}, cold[17] = {}; std::atomic<int> l{1};
    e.pool.run([&](int t) { alignas(64) static thread_local float out[16][D]; const XQ<D> * px[16]; float w[16], * py[16]; for (int m = 0; m < 16; m++) px[m] = &xs[m], w[m] = 0.2f, py[m] = out[m];
        for (int n : {1, 2, 3, 4, 5, 6, 8, 12, 16}) { double th = 1e9, tc = 0; const Mlp & E = e.layers[1].experts[t]; for (int r = 0; r < 30; r++) { double a = now(); for (int s = 0; s < 6; s++) e.slice(E, s, px, w, n, py); th = std::min(th, (now() - a) / 6); } e.pool.barrier();
            static std::atomic<int> at{0}; if (t == 0) at = n * 37; e.pool.barrier(); double a = now(); int k = 0; for (int i = 0; i < 160 / 4; i++) { const Mlp & X = e.layers[2 + n % 24].experts[t * 40 + i]; for (int s = 0; s < X.n; s++, k++) e.slice(X, s, px, w, n, py); } tc = (now() - a) / k; e.pool.barrier(); static std::mutex mu; std::lock_guard<std::mutex> g(mu); hot[n] += th / 4; cold[n] += tc / 4; } });
    for (int n : {1, 2, 3, 4, 5, 6, 8, 12, 16}) printf("%2d words: in L2 %5.2f us, from RAM %5.2f us\n", n, hot[n] * 1e6, cold[n] * 1e6);
}
