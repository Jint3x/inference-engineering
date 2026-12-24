// exact MODEL WEIGHTS: checksums of the final states for passes of 1 to 40 words, fixed shares of the threads. Two versions of the engine must print the same.
#include "reader.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static uint64_t sum(const float * p, size_t n) { uint64_t h = 0; for (size_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, p + i, 4); h = (h ^ u) * 1099511628211ull; } return h; }
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 1024); e.help = false; std::vector<int32_t> t(700); for (size_t i = 0; i < t.size(); i++) t[i] = 1000 + i * 7919 % 60000;
    for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 12, 40}) { uint64_t h = 0; for (int k = 0; k < 4; k++) { e.forward(&t[k * M], M, k * M); h = h * 31 + sum(e.hidden, (size_t) M * D); } printf("%d words %016lx\n", M, h); }
    Reader r(e); for (int n : {5, 33, 100, 700}) { r.forward(t.data(), n, 0); printf("reader %d words %016lx\n", n, sum(r.xn, (size_t) n * D)); }
}
