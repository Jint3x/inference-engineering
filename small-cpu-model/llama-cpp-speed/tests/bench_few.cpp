// ms to multiply 1 GB of Q4_K weights with 1 to 8 rows, 4 threads: from memory (scattered expert-sized pieces) and from the L2 cache
#include "ggml/src/ggml-cpu/arch/x86/repack.cpp"
#include <cstdio>
namespace old_streams {}
#include "/tmp/old_streams.h"
#include <omp.h>
#include <sys/mman.h>
#include "ggml-cpu.h"
#include "quants.h"
static char * mem; static size_t N = 1ull << 30;
using F = streams::KIND;
template <class T> static double run(T && f, int nr, int n, int rows, int chain, bool cached, double secs) {
    const int64_t nb = n / F::COLS; const size_t size = sizeof(F::block) * nb * rows / 8; const size_t count = N / size - chain;
    double t0 = omp_get_wtime(), t1 = 0; size_t total = 0;
    #pragma omp parallel num_threads(4) reduction(+:total) reduction(max:t1)
    {
        std::vector<float> out((size_t) rows * nr), in(n, 0.5f); float * o[128]; const void * p[128];
        const auto type = F::COLS == 32 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q4_K; const size_t rs = (ggml_cpu_prepared_row_size(type, n) + 63) & ~63ul;
        std::vector<char> m(rs * nr + 64);
        for (int r = 0; r < nr; r++) { p[r] = (char *) (((size_t) m.data() + 63) & ~63ul) + r * rs; ggml_cpu_prepare_row(type, in.data(), (void *) p[r], n); o[r] = out.data() + r * rows; }
        uint64_t r = omp_get_thread_num() * 977 + 1 + (uint64_t) (t0 * 1e6); const size_t own = omp_get_thread_num() * 64;
        while (omp_get_wtime() - t0 < secs) {
            r = r * 6364136223846793005ull + 1442695040888963407ull;
            for (int c = 0; c < chain; c++) { f(n, o, mem + (cached ? own : (r >> 33) % count + c) * size, p, nr, rows); total += size; }
        }
        t1 = omp_get_wtime();
    }
    return (t1 - t0) * 1e3 / (total / 1e9);
}
int main() { ggml_cpu_init();
    mem = (char *) mmap(0, N + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); mem = (char *) (((size_t) mem + (2 << 20) - 1) & ~(size_t) ((2 << 20) - 1)); madvise(mem, N, MADV_HUGEPAGE);
    #pragma omp parallel for
    for (size_t i = 0; i < N; i += 2 << 20) memset(mem + i, 0x31, 2 << 20);
    auto old = [](int n, float ** o, const char * b, const void ** p, int nr, int nc) { old_streams::multiply_rows<old_streams::KIND>(n, o, b, p, nr, nc); };
    auto now = [](int n, float ** o, const char * b, const void ** p, int nr, int nc) { streams::multiply_rows<F>(n, o, b, p, nr, nc); };
    const int R = 3; std::vector<int> nrs = ROWS; std::vector<double> b(1000);
    for (int r = 0; r < R; r++) { int at = 0; for (int nr : nrs) for (int cached = 0; cached < 2; cached++) {
        const int rows = cached ? 64 : 512, chain = cached ? 1 : 2; const double secs = cached ? .015 : .05;
        b[at++] += run(old, nr, 2048, rows, chain, cached, secs) / R; b[at++] += run(now, nr, 2048, rows, chain, cached, secs) / R; } }
    printf("ms per GB, from memory | from cache: old, new\n"); int at = 0;
    for (int nr : nrs) { printf("%d rows:", nr); for (int c = 0; c < 2; c++) { for (int i = 0; i < 2; i++) printf(" %5.1f", b[at++]); printf(" |"); } printf("\n"); }
}
