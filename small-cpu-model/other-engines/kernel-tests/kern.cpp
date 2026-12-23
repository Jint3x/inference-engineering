// Speed of one matrix multiplication by size: kern TYPE THREADS [tokens...]
// Small matrices stay in cache and show the calculation limit, large ones show the memory limit.
#include "ggml.h"
#include "iqk_mul_mat.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <omp.h>
#include <sys/mman.h>
int main(int argc, char ** argv) {
    std::string want = argv[1]; const int threads = atoi(argv[2]);
    std::vector<int> tokens; for (int i = 3; i < argc; ++i) tokens.push_back(atoi(argv[i]));
    if (tokens.empty()) tokens = {1, 2, 4};
    ggml_type type = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) if (ggml_type_name((ggml_type) t) && want == ggml_type_name((ggml_type) t)) type = (ggml_type) t;
    if (type == GGML_TYPE_COUNT) { printf("no such type\n"); return 1; }
    const auto traits = ggml_internal_get_type_traits(type);
    const auto dot = traits.vec_dot_type;
    const int width = 2048;
    omp_set_num_threads(threads);
    printf("%s x %s, %d threads, GB of weights per second\n", want.c_str(), ggml_type_name(dot), threads);
    for (int rows : {256, 1024, 4096, 32768, 262144}) {
        const size_t line = ggml_row_size(type, width), bytes = line * rows;
        char * data = (char *) mmap(nullptr, bytes + (4 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        data = (char *) (((uintptr_t) data + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(data, bytes, MADV_HUGEPAGE);
        std::vector<float> chunk(width * 256); for (auto & v : chunk) v = (rand() % 2001 - 1000) * 1e-4f;
        std::vector<char> q(line * 256); ggml_quantize_chunk(type, chunk.data(), q.data(), 0, 256, width, nullptr, nullptr);
        for (int r = 0; r < rows; r += 256) memcpy(data + line * r, q.data(), q.size());
        printf("%7d rows %8.2f MB ", rows, bytes / 1e6);
        for (int y : tokens) {
            std::vector<char> x(ggml_row_size(dot, width) * y + 64); std::vector<float> out((size_t) rows * y);
            ggml_internal_get_type_traits(dot).from_float ? (void) 0 : (void) printf("no from_float ");
            for (int j = 0; j < y; ++j) ggml_internal_get_type_traits(dot).from_float(chunk.data() + width * j, x.data() + ggml_row_size(dot, width) * j, width);
            const int repeat = std::max<int>(2, (int) (3e9 / y / bytes));
            double seconds = 0;
            for (int round = 0; round < 2; ++round) {
                auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel
                for (int i = 0; i < repeat; ++i) {
                    if (!iqk_mul_mat(rows, y, width, type, data, line, dot, x.data(), ggml_row_size(dot, width), out.data(), rows, omp_get_thread_num(), threads)) { printf("refused\n"); exit(1); }
#pragma omp barrier
                }
                seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            printf("  %d tokens %6.1f", y, bytes * (double) repeat / seconds / 1e9);
        }
        printf("\n"); munmap(data, bytes);
    }
}
