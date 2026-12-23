// Speed and correctness of the matrix-unit attention on a cache that is not in L3: attn [tokens of context] [queries]
#include "iqk_flash_attn_amx.cpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <sys/mman.h>
#include <omp.h>
static float bf(uint16_t x) { uint32_t u = uint32_t(x) << 16; float f; memcpy(&f, &u, 4); return f; }
int main(int argc, char ** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 10752, nq = argc > 2 ? atoi(argv[2]) : 1, layers = 28, cells = 16384, D = 128, H = 32, G = 2;
    const size_t row = 2*D*G, size = row*cells;
    auto big = (char *) aligned_alloc(1 << 21, 2*size*layers); madvise(big, 2*size*layers, MADV_HUGEPAGE);
    #pragma omp parallel for
    for (size_t i = 0; i < size*layers; ++i) { float f = float((i*2654435761u >> 7) % 2001)/1000.f - 1.f; uint32_t u; memcpy(&u, &f, 4); ((uint16_t *) big)[i] = u >> 16; }
    std::vector<float> q(size_t(D)*H*nq), out(q.size()), ref(q.size()); for (size_t i = 0; i < q.size(); ++i) q[i] = float((i*40503u) % 997)/200.f - 2.5f;
    std::vector<uint16_t> mask(size_t(cells)*nq, 0xfc00); for (int j = 0; j < nq; ++j) for (int i = 0; i < n - nq + j; ++i) mask[size_t(j)*cells + i] = 0;
    auto set = [](ggml_tensor & t, ggml_type type, size_t es, std::vector<int64_t> ne, std::vector<size_t> nb, void * data) {
        memset(&t, 0, sizeof t); t.type = type; for (int i = 0; i < 4; ++i) { t.ne[i] = i < (int) ne.size() ? ne[i] : 1; } t.nb[0] = es; for (int i = 1; i < 4; ++i) t.nb[i] = i - 1 < (int) nb.size() ? nb[i-1] : t.nb[i-1]*t.ne[i-1]; t.data = data; };
    std::vector<ggml_tensor> k(layers), v(layers), dst(layers); ggml_tensor tq, tm;
    set(tq, GGML_TYPE_F32, 4, {D, nq, H}, {}, q.data()); set(tm, GGML_TYPE_F16, 2, {n, nq}, {size_t(cells)*2}, mask.data());
    for (int l = 0; l < layers; ++l) {
        set(k[l], GGML_TYPE_BF16, 2, {D, n, G}, {row, 2*D}, big + 2*l*size); set(v[l], GGML_TYPE_BF16, 2, {D, n, G}, {row, 2*D}, big + (2*l + 1)*size);
        set(dst[l], GGML_TYPE_F32, 4, {D, H, nq}, {}, out.data()); float scale = 1/sqrtf(D); memcpy(dst[l].op_params, &scale, 4);
        dst[l].src[0] = &tq; dst[l].src[1] = &k[l]; dst[l].src[2] = &v[l]; dst[l].src[3] = &tm;
    }
    const int nth = 4; auto work = aligned_alloc(4096, (iqk_flash_attn_amx_work_size(&dst[0], nth) + 4096)/4096*4096);
    double best = 1e9, all = 0; const int rounds = 12;
    for (int r = 0; r < rounds; ++r) {
        auto t = std::chrono::steady_clock::now();
        #pragma omp parallel num_threads(4)
        for (int l = 0; l < layers; ++l) { iqk_flash_attn_amx(&dst[l], work, [](void *) {
            #pragma omp barrier
            }, nullptr, omp_get_thread_num(), 4);
            #pragma omp barrier
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); best = std::min(best, ms); all += ms;
    }
    // reference for the last layer
    double err = 0, norm = 0; const int l = layers - 1;
    #pragma omp parallel for reduction(+:err,norm) collapse(2)
    for (int j = 0; j < nq; ++j) for (int h = 0; h < H; ++h) {
        std::vector<double> s(n), o(D); double top = -1e30, sum = 0; auto K = (uint16_t *) ((char *) k[l].data + (h/16)*2*D), V = (uint16_t *) ((char *) v[l].data + (h/16)*2*D);
        for (int i = 0; i < n - nq + j; ++i) { double x = 0; for (int d = 0; d < D; ++d) x += double(q[(size_t(h)*nq + j)*D + d])*bf(K[size_t(i)*row/2 + d]); s[i] = x/sqrt(D); top = std::max(top, s[i]); }
        for (int i = 0; i < n - nq + j; ++i) { double w = exp(s[i] - top); sum += w; for (int d = 0; d < D; ++d) o[d] += w*bf(V[size_t(i)*row/2 + d]); }
        for (int d = 0; d < D; ++d) { double e = o[d]/sum - out[(size_t(j)*H + h)*D + d]; err += e*e; norm += o[d]/sum*o[d]/sum; }
    }
    { FILE * f = fopen("/proc/self/smaps_rollup", "r"); char l[200]; while (fgets(l, 200, f)) if (!strncmp(l, "AnonHuge", 8)) { int kb = atoi(l + 15); printf("%4d MB in large pages, ", kb/1024); } fclose(f); }
    double gb = 2.0*n*row*layers/1e9;
    printf("%d tokens, %d queries: best %.2f ms, mean %.2f ms, %.1f GB/s at best, relative error %.5f\n", n, nq, best, all/rounds, gb/best*1000, sqrt(err/norm));
}
