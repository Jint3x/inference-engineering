// arithmetic alone: one slice of an expert (107 KB) over and over from the core's own cache, for 1 to 12 words; and one slice after the other from RAM
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 1024); const Mlp & E = e.layers[5].experts[7]; printf("slice %zu bytes, bits %d %d, q_gate block %zu bits %d, kv %zu, out %zu bits %d\n", E.slice, E.gate_up.bits, E.down.bits, e.layers[5].q_gate.block, e.layers[5].q_gate.bits, e.layers[5].kv.block, e.layers[5].out.block, e.layers[5].out.bits);
    for (int r = 0; r < 2; r++) for (int M : {1, 2, 3, 4, 5, 6, 8, 12}) { double in[4], ram[4];
        e.pool.run([&](int t) { static thread_local XQ<D> * q = (XQ<D> *) big_alloc(sizeof(XQ<D>) * 16); static thread_local float * o = (float *) big_alloc(16 * D * 4); const XQ<D> * px[16]; float * py[16]; for (int m = 0; m < M; m++) { for (int i = 0; i < D; i++) q[m].q[i] = (i * 37 + m * 11) % 101 - 50; for (int g = 0; g < D / G; g++) q[m].scale[g] = 0.01f, q[m].off[g] = 5; px[m] = &q[m]; py[m] = o + (size_t) m * D; } float w[16]; for (auto & x : w) x = 0.1f;
            tape.clear(); for (int k = 0; k < 20; k++) e.slice(e.layers[5].experts[7 + t], 0, px, w, M, py); e.pool.barrier(); double a = now(); for (int k = 0; k < 1000; k++) e.slice(e.layers[5].experts[7 + t], 0, px, w, M, py); in[t] = (now() - a) / 1000;
            e.pool.barrier(); a = now(); int n = 0; for (int l = 1; l < 27; l++) for (int x = 40 * t; x < 40 * t + 6; x++) { if (!tape.off) { tape.clear(); const uint32_t id = tape.push(e.layers[l].experts[x].slices, E.slice * 16); tape.here(id); } for (int s = 0; s < 16; s++, n++) e.slice(e.layers[l].experts[x], s, px, w, M, py); } ram[t] = (now() - a) / n; });
        printf("%2d words: from the own cache %.2f us, from RAM %.2f us per slice (%.1f GB/s per core)\n", M, 1e6 * (in[0] + in[1] + in[2] + in[3]) / 4, 1e6 * (ram[0] + ram[1] + ram[2] + ram[3]) / 4, E.slice / (ram[0] + ram[1] + ram[2] + ram[3]) * 4 / 1e9); fflush(stdout); }
}
