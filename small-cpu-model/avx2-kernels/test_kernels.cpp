// Checks that the AVX2 kernels in the patch give the same bits as llama.cpp's own ones.
#include "ggml/src/ggml-cpu/arch/x86/repack.cpp"
#include <cstdio>
#include <random>
#include "ggml-cpu.h"
#include "quants.h"
int main() {
    ggml_cpu_init();  // fills the table that half floats are read from
    std::mt19937 rng(1);
    int bad = 0, cases = 0;
    for (int n : {32, 64, 2048, 7680}) for (int nc : {8, 64, 256}) for (int nr : {1, 4, 8}) for (int extreme : {0, 1}) {
        const int nb = n / 32;
        std::vector<block_q4_0x8> w(nb * nc / 8);
        for (auto & b : w) {
            for (auto & d : b.d) d = GGML_CPU_FP32_TO_FP16(((int) (rng() % 2001) - 1000) / 5000.f);
            for (auto & q : b.qs) q = extreme ? (int8_t) (rng() % 2 ? 0x88 : 0x77) : (int8_t) rng();
        }
        auto fill = [&](int8_t & q) { q = extreme ? (rng() % 2 ? 127 : -127) : (int8_t) ((int) (rng() % 255) - 127); };
        std::vector<block_q8_0> a1(nb);
        std::vector<block_q8_0x4> a4(nb * (nr / 4 + 1));
        for (auto & b : a1) { b.d = GGML_CPU_FP32_TO_FP16((rng() % 1000) / 9000.f); for (auto & q : b.qs) fill(q); }
        for (auto & b : a4) { for (auto & d : b.d) d = GGML_CPU_FP32_TO_FP16((rng() % 1000) / 9000.f); for (auto & q : b.qs) fill(q); }
        __m256i lut = _mm256_broadcastsi128_si256(_mm_set_epi8(-1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3, 2, 1, 0));
        std::vector<float> x(nr * nc), y(nr * nc);
        if (nr == 1) {
            gemv_q4_b32_8x8_q8_0_lut_avx<block_q4_0x8>(n, x.data(), nc, w.data(), a1.data(), nr, nc, lut);
            ggml_gemv_q4_0_8x8_q8_0(n, y.data(), nc, w.data(), a1.data(), nr, nc);
        } else {
            gemm_q4_b32_8x8_q8_0_lut_avx<block_q4_0x8>(n, x.data(), nc, w.data(), a4.data(), nr, nc, lut);
            ggml_gemm_q4_0_8x8_q8_0(n, y.data(), nc, w.data(), a4.data(), nr, nc);
        }
        double err = 0, mag = 0;
        for (size_t i = 0; i < x.size(); i++) { err = std::max(err, (double) std::fabs(x[i] - y[i])); mag = std::max(mag, (double) std::fabs(x[i])); }
        const bool same = mag > 0 && memcmp(x.data(), y.data(), x.size() * 4) == 0;
        cases++;
        if (!same) { bad++; printf("n=%d nc=%d nr=%d extreme=%d max error %.3g of %.3g\n", n, nc, nr, extreme, err, mag); }
    }
    printf("Q4_0: %d of %d cases identical\n", cases - bad, cases);

    // The Q6_K kernels add in a different order than the plain C ones, so allow float rounding.
    int bad_q6 = 0, cases_q6 = 0;
    for (int n : {256, 2048, 7680}) for (int nc : {8, 64}) for (int nr : {1, 4, 8}) for (int extreme : {0, 1}) {
        const int nb = n / 256;
        std::vector<block_q6_Kx8> w(nb * nc / 8);
        for (auto & b : w) {
            for (auto & d : b.d) d = GGML_CPU_FP32_TO_FP16((rng() % 1000) / 90000.f);
            for (auto & v : b.scales) v = extreme ? (rng() % 2 ? 127 : -128) : (int8_t) rng();
            for (auto & q : b.ql) q = extreme ? (rng() % 2 ? 0xff : 0) : rng();
            for (auto & q : b.qh) q = extreme ? (rng() % 2 ? 0xff : 0) : rng();
        }
        std::vector<float> x(nr * nc), y(nr * nc), input(n * nr);
        for (auto & v : input) v = extreme ? (rng() % 2 ? 1.f : -1.f) : ((int) (rng() % 2001) - 1000) / 500.f;
        if (nr == 1) {
            std::vector<block_q8_K> a(nb);
            quantize_row_q8_K(input.data(), a.data(), n);
            ggml_gemv_q6_K_8x8_q8_K_generic(n, x.data(), nc, w.data(), a.data(), nr, nc);
            ggml_gemv_q6_K_8x8_q8_K(n, y.data(), nc, w.data(), a.data(), nr, nc);
        } else {
            std::vector<block_q8_Kx4> a(nb * nr / 4);
            for (int i = 0; i < nr / 4; i++) ggml_quantize_mat_q8_K_4x8(input.data() + 4 * i * n, a.data() + i * nb, n);
            ggml_gemm_q6_K_8x8_q8_K_generic(n, x.data(), nc, w.data(), a.data(), nr, nc);
            ggml_gemm_q6_K_8x8_q8_K(n, y.data(), nc, w.data(), a.data(), nr, nc);
        }
        double err = 0, mag = 0;
        for (size_t i = 0; i < x.size(); i++) { err = std::max(err, (double) std::fabs(x[i] - y[i])); mag = std::max(mag, (double) std::fabs(x[i])); }
        cases_q6++;
        if (!(mag > 0 && err <= 2e-6 * mag)) { bad_q6++; printf("Q6_K n=%d nc=%d nr=%d extreme=%d max error %.3g of %.3g\n", n, nc, nr, extreme, err, mag); }
    }
    printf("Q6_K: %d of %d cases equal to float rounding\n", cases_q6 - bad_q6, cases_q6);
    return bad + bad_q6 != 0;
}
