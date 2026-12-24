// Does fetching disturb computing? hot: the slice is in the own cache and nothing is fetched. beside: the same, while unrelated cold lines are fetched
// at the normal rate. real: the slices come from RAM. Several settings of the tape take turns.
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 1024); struct Set { int most, near, off; }; const Set sets[] = {{256, 2048, 0}, {24, 1024, 0}, {40, 1024, 0}, {40, 512, 0}, {64, 1024, 0}, {96, 1024, 0}, {0, 1024, 1}, {0, 2048, 1}, {0, 3072, 1}, {0, 0, 2}}; constexpr int NS = 10; std::atomic<uint32_t> turn{0};
    for (int M : {2, 4, 5, 6, 8}) { std::vector<double> res[2 + NS];
        for (int r = 0; r < 9; r++) for (int k = 0; k < 2 + NS; k++) { double tm[4]; TAPE = 1; TAPE_MOST = k < 2 ? 256 : sets[k - 2].most; TAPE_NEAR = k < 2 ? 2048 : sets[k - 2].near; const uint32_t at = turn++; const int off = k < 2 ? 0 : sets[k - 2].off; if (off == 1) PF_ROWS = PF_COLS = TAPE_NEAR; else PF_ROWS = PF_COLS = 2048;
            e.pool.run([&](int t) { static thread_local XQ<D> * q = (XQ<D> *) big_alloc(sizeof(XQ<D>) * 16); static thread_local float * o = (float *) big_alloc(16 * D * 4); const XQ<D> * px[16]; float * py[16]; for (int m = 0; m < M; m++) { for (int i = 0; i < D; i++) q[m].q[i] = (i * 37 + m * 11) % 101 - 50; for (int g = 0; g < D / G; g++) q[m].scale[g] = 0.01f, q[m].off[g] = 5; px[m] = &q[m]; py[m] = o + (size_t) m * D; } float w[16]; for (auto & x : w) x = 0.1f;
                const auto cold = [&](int i) -> const Mlp & { const uint32_t z = (at * 8 + i) % (26 * 40); return e.layers[1 + z / 40].experts[40 * t + z % 40]; };   // 1,040 experts per thread in turns: 1.7 GB each
                const Mlp & hot = e.layers[5].experts[7 + t]; tape.off = true; if (k < 2) for (int i = 0; i < 12; i++) e.slice(hot, 0, px, w, M, py);
                tape.clear(); uint32_t id = 0; if (k) for (int i = 0; i < 8; i++) { const uint32_t z = tape.push(cold(i).slices, cold(i).slice * 16); if (!i) id = z; } if (k && !off) tape.here(id); else tape.off = true;
                e.pool.barrier(); const double a = now(); if (off == 2) { __m512i z = _mm512_setzero_si512(); for (int i = 0; i < 8; i++) { const Mlp & E = cold(i); for (size_t b = 0; b < E.slice * 16; b += 64) { _mm_prefetch((const char *) E.slices + b + 2048, _MM_HINT_T0); z = _mm512_add_epi64(z, _mm512_load_si512(E.slices + b)); } } px[0] = _mm512_reduce_add_epi64(z) == 1 ? nullptr : px[0]; } else for (int i = 0; i < 8; i++) for (int s = 0; s < 16; s++) e.slice(k < 2 ? hot : cold(i), k < 2 ? 0 : s, px, w, M, py); tm[t] = (now() - a) / 128; });
            res[k].push_back(1e6 * (tm[0] + tm[1] + tm[2] + tm[3]) / 4); }
        for (auto & x : res) std::sort(x.begin(), x.end()); printf("%d words: hot %.1f, beside cold fetching %.1f | real:", M, res[0][4], res[1][4]); for (int k = 2; k < 2 + NS; k++) printf(" %s%d/%d %.1f |", sets[k - 2].off == 1 ? "off " : sets[k - 2].off == 2 ? "read only " : "", sets[k - 2].most, sets[k - 2].near, res[k][4]); puts(""); fflush(stdout); }
}
