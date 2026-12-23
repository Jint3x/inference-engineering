// Weights read per second when a 2 GB buffer is worked through in pieces, as a model does: pieces TYPE THREADS [tokens...]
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
    if (tokens.empty()) tokens = {1, 4};
    ggml_type type = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) if (ggml_type_name((ggml_type) t) && want == ggml_type_name((ggml_type) t)) type = (ggml_type) t;
    const auto dot = ggml_internal_get_type_traits(type).vec_dot_type;
    const int width = 2048, total = 1 << 21; // 2 M rows of 1088 bytes
    omp_set_num_threads(threads);
    const size_t line = ggml_row_size(type, width), bytes = line * total;
    char * data = (char *) mmap(nullptr, bytes + (4 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    data = (char *) (((uintptr_t) data + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(data, bytes, MADV_HUGEPAGE);
    std::vector<float> chunk(width * 256); for (auto & v : chunk) v = (rand() % 2001 - 1000) * 1e-4f;
    std::vector<char> q(line * 256); ggml_quantize_chunk(type, chunk.data(), q.data(), 0, 256, width, nullptr, nullptr);
#pragma omp parallel for
    for (int r = 0; r < total; r += 256) memcpy(data + line * r, q.data(), q.size());
    for (int rows : {512, 4096, 131072, total}) {
        printf("%-11s pieces of %7d rows %8.2f MB ", want.c_str(), rows, line * rows / 1e6);
        for (int y : tokens) {
            std::vector<char> x(ggml_row_size(dot, width) * y + 64); std::vector<float> out((size_t) rows * y);
            for (int j = 0; j < y; ++j) ggml_internal_get_type_traits(dot).from_float(chunk.data() + width * j, x.data() + ggml_row_size(dot, width) * j, width);
            double seconds = 1e9;
            for (int round = 0; round < 3; ++round) {
                auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel
                for (int r = 0; r < total; r += rows) {
                    iqk_mul_mat(rows, y, width, type, data + line * r, line, dot, x.data(), ggml_row_size(dot, width), out.data(), rows, omp_get_thread_num(), threads);
                    if (rows != 512) {
#pragma omp barrier
                    }
                }
                seconds = std::min(seconds, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            printf("  %d tokens %6.1f", y, bytes / seconds / 1e9);
        }
        printf("\n");
    }
}
