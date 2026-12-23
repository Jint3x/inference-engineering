// Compares the grouped-query attention with llama.cpp's reference code on random data.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::vector<float> run(bool ref, int tokens, int kv, int heads, int kv_heads, int holes, unsigned seed, double * ms) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist;
    ggml_init_params ip = { (size_t) 1 << 30, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const int d = 128;
    auto fill16 = [&](ggml_tensor * t, float s) { auto * p = (ggml_fp16_t *) t->data; for (int64_t i = 0; i < ggml_nelements(t); i++) p[i] = ggml_fp32_to_fp16(dist(rng) * s); };
    // like the KV cache: heads of one token next to each other
    ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, kv_heads, kv); fill16(k, 1.0f);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, kv_heads, kv); fill16(v, 1.0f);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, tokens, heads);
    for (int64_t i = 0; i < ggml_nelements(q); i++) ((float *) q->data)[i] = dist(rng) * 3.0f;
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, tokens);
    for (int t = 0; t < tokens; t++) for (int i = 0; i < kv; i++) {
        bool hide = holes == 2 ? i > 4 + t : i > kv - tokens + t || (holes && (i * 7919u + t) % 5 == 0) || (holes && i < 130);
        ((ggml_fp16_t *) m->data)[t * kv + i] = ggml_fp32_to_fp16(hide ? -INFINITY : 0.0f);
    }
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), m, 1.0f / sqrtf(d), 0.0f, 0.0f);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 4);
    ggml_backend_cpu_set_use_ref(be, ref);
    double best = 1e9;
    for (int r = 0; r < (ref ? 1 : 5); r++) { int64_t t0 = ggml_time_us(); ggml_backend_graph_compute(be, gf); best = std::min(best, (ggml_time_us() - t0) / 1e3); }
    *ms = best;
    std::vector<float> res((float *) out->data, (float *) out->data + ggml_nelements(out));
    ggml_backend_free(be); ggml_free(ctx);
    return res;
}

int main() {
    ggml_time_init();
    int bad = 0;
    const int cases[][5] = { {1,256,32,2,0},{1,256,32,2,2},{3,256,32,2,2},{40,512,32,2,2},{1,1000,32,2,1},{1,8192,32,2,0},{2,777,32,2,1},{5,640,32,2,0},{16,512,32,2,1},{17,900,32,2,0},{64,300,32,2,1},{3,512,16,2,0},{7,512,40,2,1},{130,2048,32,2,0} };
    for (auto & c : cases) {
        double tr, tn;
        auto a = run(true, c[0], c[1], c[2], c[3], c[4], 1, &tr), b = run(false, c[0], c[1], c[2], c[3], c[4], 1, &tn);
        double err = 0, norm = 0;
        for (size_t i = 0; i < a.size(); i++) { err += (a[i]-b[i])*(a[i]-b[i]); norm += a[i]*a[i]; }
        const double rel = sqrt(err / norm);
        const bool ok = rel < 1.5e-3; bad += !ok;    // this is computed with 12-bit integers
        printf("tokens %3d kv %5d heads %d/%d holes %d: relative error %.1e %s  reference %.2f ms, new %.2f ms\n", c[0], c[1], c[2], c[3], c[4], rel, ok ? "ok" : "BAD", tr, tn);
    }
    return bad;
}
