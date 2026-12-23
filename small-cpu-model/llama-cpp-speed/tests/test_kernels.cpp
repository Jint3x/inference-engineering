// Compares the AVX-512 kernels for Q4_0, Q4_K and Q6_K with llama.cpp's plain C versions, including extreme values.
#include "ggml/src/ggml-cpu/arch/x86/repack.cpp"
#include <cstdio>
#include <random>
#include "ggml-cpu.h"
#include "quants.h"
#include "ggml-quants.h"
static std::mt19937 rng(1);
static int bad = 0;
static void random_bytes(void * p, size_t n, bool extreme) { for (size_t i = 0; i < n; i++) ((uint8_t *) p)[i] = extreme ? (rng() % 2 ? 0xff : 0) : rng(); }
static ggml_half half(float s) { return GGML_CPU_FP32_TO_FP16(((int) (rng() % 2001) - 1000) / 1000.f * s); }
static void fill(block_q4_0x8 & b, bool e)  { for (auto & d : b.d) d = half(.2f); random_bytes(b.qs, sizeof b.qs, e); }
static void fill(block_q4_Kx8 & b, bool e)  { for (auto & d : b.d) d = half(.01f); for (auto & d : b.dmin) d = half(.01f); random_bytes(b.scales, sizeof b.scales, e); random_bytes(b.qs, sizeof b.qs, e); }
static void fill(block_q6_Kx8 & b, bool e)  { for (auto & d : b.d) d = half(.01f); random_bytes(b.scales, sizeof b.scales, e); random_bytes(b.ql, sizeof b.ql, e); random_bytes(b.qh, sizeof b.qh, e); }
template <class B, class A, class A4, class Q, class QM, class G, class GG, class N, class NG>
static void test(const char * name, int cols, Q quant, QM quant4, G gemv_ref, GG gemm_ref, N gemv_new, NG gemm_new) {
    int cases = 0, failed = 0; double worst = 0;
    for (int n : {cols, 512, 2048, 4096}) for (int nc : {8, 24, 64, 200, 512}) for (int nr : {1, 2, 3, 4, 5, 6, 7, 8, 13, 15, 17, 19, 24}) for (int e : {0, 1}) {
        const int nb = n / cols;
        std::vector<B> w(nb * nc / 8); for (auto & b : w) fill(b, e);
        std::vector<float> x(nr * nc), y(nr * nc), z(nr * nc), input((size_t) n * nr);
        for (auto & v : input) v = e ? (rng() % 2 ? 1.f : -1.f) : ((int) (rng() % 2001) - 1000) / 500.f;
        std::vector<A> a((size_t) nb * nr);
        for (int r = 0; r < nr; r++) { quant(input.data() + r * n, &a[r * nb], n); gemv_ref(n, &x[r * nc], nc, w.data(), &a[r * nb], 1, nc); }
        gemv_new(n, y.data(), nc, w.data(), a.data(), nr, nc);
        auto check = [&](const std::vector<float> & ref, const std::vector<float> & got, const char * what) {
            double err = 0, mag = 0;
            for (size_t i = 0; i < ref.size(); i++) { err = std::max(err, (double) std::fabs(ref[i] - got[i])); mag = std::max(mag, (double) std::fabs(ref[i])); }
            cases++; worst = std::max(worst, err / mag);
            if (!(mag > 0 && err <= 1e-5 * mag)) { failed++; if (failed < 6) printf("%s %s n=%d nc=%d nr=%d extreme=%d error %.3g of %.3g\n", name, what, n, nc, nr, e, err, mag); }
        };
        check(x, y, "gemv");
        if (nr < 16) {      // the same bits as one row at a time
            for (int r = 0; r < nr; r++) { gemv_new(n, &z[r * nc], nc, w.data(), &a[r * nb], 1, nc); }
            cases++; if (memcmp(y.data(), z.data(), sizeof(float) * nr * nc)) { if (failed++ < 6) printf("%s n=%d nc=%d nr=%d: other bits than one row at a time\n", name, n, nc, nr); }
        }
        if (nr % 4 == 0) {
            std::vector<A4> a4(nb * nr / 4);
            for (int i = 0; i < nr / 4; i++) quant4(input.data() + 4 * i * n, &a4[i * nb], n);
            gemm_ref(n, x.data(), nc, w.data(), a4.data(), nr, nc);
            gemm_new(n, z.data(), nc, w.data(), a4.data(), nr, nc);
            check(x, z, "gemm");
        }
    }
    printf("%s: %d of %d cases agree, largest relative error %.1e\n", name, cases - failed, cases, worst); bad += failed;
}
int main() {
    ggml_cpu_init();
    for (int k = 0; k < 20000; k++) {      // the fast quantization against the plain one, with ties, zeros and small numbers
        float x[512]; for (auto & v : x) v = k % 4 == 0 ? (int) (rng() % 7) - 3 : k % 4 == 1 ? ((int) (rng() % 20001) - 10000) * 1e-7f : k % 4 == 2 ? ((int) (rng() % 509) - 254) * .5f : (rng() % 2 ? 0.f : 1e3f * ((int) (rng() % 2001) - 1000));
        if (k % 50 == 0) std::fill(x, x + 256, 0.f);
        block_q8_K plain[2]; memset(plain, 0, sizeof plain); quantize_row_q8_K_ref(x, plain, 512);
        std::vector<char> a(ggml_cpu_prepared_row_size(GGML_TYPE_Q4_K, 512)), b(a.size()); streams::prepare_row(plain, a.data(), 2); streams::quantize_and_prepare_q8_K(x, b.data(), 2);
        if (memcmp(a.data(), b.data(), a.size())) { if (bad++ < 3) printf("quantization differs in case %d\n", k); }
    }
    printf("fast Q8_K quantization: %d of 20000 cases differ\n", bad);
    test<block_q4_0x8, block_q8_0, block_q8_0x4>("Q4_0", 32, quantize_row_q8_0, ggml_quantize_mat_q8_0_4x8, ggml_gemv_q4_0_8x8_q8_0_generic, ggml_gemm_q4_0_8x8_q8_0_generic, ggml_gemv_q4_0_8x8_q8_0, ggml_gemm_q4_0_8x8_q8_0);
    test<block_q4_Kx8, block_q8_K, block_q8_Kx4>("Q4_K", 256, quantize_row_q8_K, ggml_quantize_mat_q8_K_4x8, ggml_gemv_q4_K_8x8_q8_K_generic, ggml_gemm_q4_K_8x8_q8_K_generic, ggml_gemv_q4_K_8x8_q8_K, ggml_gemm_q4_K_8x8_q8_K);
    test<block_q6_Kx8, block_q8_K, block_q8_Kx4>("Q6_K", 256, quantize_row_q8_K, ggml_quantize_mat_q8_K_4x8, ggml_gemv_q6_K_8x8_q8_K_generic, ggml_gemm_q6_K_8x8_q8_K_generic, ggml_gemv_q6_K_8x8_q8_K, ggml_gemm_q6_K_8x8_q8_K);
    return bad != 0;
}
