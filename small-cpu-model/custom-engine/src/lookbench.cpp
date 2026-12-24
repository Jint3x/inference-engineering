// lookbench N: time that looking back at N words takes in one pass (28 layers), for 1 to 16 words at once
#include "engine.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int, char ** v) {
    if (!amx_bf16_ready()) return 1; const int N = atoi(v[1]), T = 4; Pool pool(T); Store st; st.allocate(LAYERS, (N + 255) / 128 * 128, big_alloc); { float k[HD], v[HD]; for (int i = 0; i < HD; i++) k[i] = v[i] = std::sin(i * 1.7f); for (int l = 0; l < LAYERS; l++) for (int h = 0; h < KVH; h++) for (int p = 0; p < N; p++) st.put(l, h, p, k, v); }
    std::vector<Partial *> part; for (int t = 0; t < T; t++) part.push_back((Partial *) big_alloc(16 * sizeof(Partial))); float * q = (float *) big_alloc(16 * 2 * QD * 4); for (int i = 0; i < 16 * 2 * QD; i++) q[i] = (i * 7919 % 1000 - 500) / 5000.f;
    auto pass = [&](int M, int layers) { pool.run([&](int t) { const float * qq[16]; int nn[16]; Partial * P[16]; for (int l = 0; l < layers; l++) { for (int h = 0; h < KVH; h++) { for (int m = 0; m < M; m++) { qq[m] = q + (size_t) m * 2 * QD + h * 16 * 2 * HD; nn[m] = N; P[m] = &part[t][m]; } st.look(l % LAYERS, h, M, qq, 2 * HD, nn, Store::bound(N, t, T), Store::bound(N, t + 1, T), P); } pool.barrier(); } }); };
    for (int M : {1, 2, 4, 8, 16}) { std::vector<double> a, b; for (int r = 0; r < 15; r++) { double x = now(); pass(M, 28); a.push_back(1e3 * (now() - x)); x = now(); pool.run([&](int t) { const float * qq[16]; int nn[16]; Partial * P[16]; for (int l = 0; l < 28; l++) { for (int h = 0; h < KVH; h++) { for (int m = 0; m < M; m++) { qq[m] = q; nn[m] = 512; P[m] = &part[t][m]; } for (int c = 0; c < N / 4; c += 256) st.look(0, 0, M, qq, 2 * HD, nn, 0, 256, P); } pool.barrier(); } }); b.push_back(1e3 * (now() - x)); }
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end()); printf("%2d words: %.2f ms from memory, %.2f ms if everything is in the cache\n", M, a[7], b[7]); }
}
