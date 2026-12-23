// Variants of the 4.25-bit kernel for few tokens, on weights that are not in cache.
// Weights: groups of 16 rows, 64 blocks of 32 columns: 16 scale bytes + 256 bytes of 4-bit values per block, after 16 floats.
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#include <sys/mman.h>
struct Block { uint8_t scales[16]; uint8_t qs[256]; };
struct Act { float d, sum; int8_t qs[256]; int16_t bsums[16]; };
static const int WIDTH = 2048, NB = WIDTH / 32; static const size_t GROUP = 64 + NB * sizeof(Block);
static inline __m512i dot(const __m512i * q, const int8_t * y) {
    auto a = _mm512_setzero_si512(), b = a;
    for (int i = 0; i < 8; i += 2) { a = _mm512_dpbusd_epi32(a, q[i], _mm512_set1_epi32(((const int32_t *) y)[i])); b = _mm512_dpbusd_epi32(b, q[i + 1], _mm512_set1_epi32(((const int32_t *) y)[i + 1])); }
    return _mm512_add_epi32(a, b);
}
template <int Y> struct State { __m512 acc[Y]; __m512i sum[Y]; };
static float BF[8][64];   // sums of 32 activations, as floats
static const __m512i M4 = _mm512_set1_epi8(15), TABLE = _mm512_set4_epi32(0x7e6f5e4d, 0x3c2d1f12, 0x06070809, 0x0a0b0c0d);
template <int Y> static inline __attribute__((always_inline)) void block(const Block & w, const Act * const * y, int ibl, int k, State<Y> & s) {
    __m512i q[8];
    for (int j = 0; j < 4; ++j) { auto bits = _mm512_loadu_si512(w.qs + 64 * j); q[j] = _mm512_shuffle_epi8(TABLE, _mm512_and_si512(bits, M4)); q[j + 4] = _mm512_shuffle_epi8(TABLE, _mm512_and_si512(_mm512_srli_epi16(bits, 4), M4)); }
    auto sas = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) w.scales));
    auto shi = _mm512_slli_epi32(_mm512_and_si512(sas, _mm512_set1_epi32(1)), 1);
    auto mins = _mm512_add_epi16(_mm512_set1_epi16(-64), _mm512_or_si512(shi, _mm512_slli_epi32(shi, 16)));
    auto scales = _mm512_sub_epi32(_mm512_and_si512(sas, _mm512_set1_epi32(254)), _mm512_set1_epi32(127));
#pragma GCC unroll 8
    for (int iy = 0; iy < Y; ++iy) {
        const Act & a = y[iy][ibl]; auto isum = dot(q, a.qs + 32 * k);
        isum = _mm512_dpwssd_epi32(isum, mins, _mm512_set1_epi16(a.bsums[2 * k] + a.bsums[2 * k + 1]));
        s.sum[iy] = _mm512_add_epi32(s.sum[iy], _mm512_mullo_epi32(isum, scales));
    }
}
template <int Y> static inline __attribute__((always_inline)) void blockf(const Block & w, const Act * const * y, int ibl, int k, State<Y> & s) {
    __m512i q[8];
    for (int j = 0; j < 4; ++j) { auto bits = _mm512_loadu_si512(w.qs + 64 * j); q[j] = _mm512_shuffle_epi8(TABLE, _mm512_and_si512(bits, M4)); q[j + 4] = _mm512_shuffle_epi8(TABLE, _mm512_and_si512(_mm512_srli_epi16(bits, 4), M4)); }
    auto sas = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) w.scales));
    auto shi = _mm512_slli_epi32(_mm512_and_si512(sas, _mm512_set1_epi32(1)), 1);
    auto minf = _mm512_cvtepi32_ps(_mm512_sub_epi32(shi, _mm512_set1_epi32(64)));
    auto scales = _mm512_sub_epi32(_mm512_and_si512(sas, _mm512_set1_epi32(254)), _mm512_set1_epi32(127));
    auto scalef = _mm512_cvtepi32_ps(scales);
#pragma GCC unroll 8
    for (int iy = 0; iy < Y; ++iy) {
        const Act & a = y[iy][ibl]; auto isum = dot(q, a.qs + 32 * k);
        auto x = _mm512_fmadd_ps(minf, _mm512_set1_ps(BF[iy][8 * ibl + k]), _mm512_cvtepi32_ps(isum));
        s.sum[iy] = _mm512_castps_si512(_mm512_fmadd_ps(x, scalef, _mm512_castsi512_ps(s.sum[iy])));
    }
}
// S groups are worked on in turn, each a separate place in memory; HINT 0 = L1, 1 = L2; AHEAD bytes of read-ahead per place
template <int Y, int S, int HINT, bool F = false> static void kernel(const char * w, int groups, const Act * const * y, float * const * out, size_t ahead) {
    for (int g = 0; g < groups; g += S) {
        State<Y> s[S];
        for (int i = 0; i < S; ++i) for (int iy = 0; iy < Y; ++iy) { s[i].acc[iy] = _mm512_setzero_ps(); }
        for (int ibl = 0; ibl < NB / 8; ++ibl) {
            for (int i = 0; i < S; ++i) for (int iy = 0; iy < Y; ++iy) s[i].sum[iy] = _mm512_setzero_si512();
            for (int k = 0; k < 8; ++k)
#pragma GCC unroll 8
                for (int i = 0; i < S; ++i) {
                    const char * base = w + (g + i) * GROUP + 64; size_t at = (8 * ibl + k) * sizeof(Block);
                    if (ahead) {
                        size_t to = at + ahead; if (S > 1 && to >= GROUP - 64) to += (S - 1) * GROUP;
                        for (int l = 0; l < (int) sizeof(Block); l += 64) _mm_prefetch(base + to + l, HINT ? _MM_HINT_T1 : _MM_HINT_T0);
                    }
                    if constexpr (F) blockf<Y>(*(const Block *) (base + at), y, ibl, k, s[i]); else block<Y>(*(const Block *) (base + at), y, ibl, k, s[i]);
                }
            for (int i = 0; i < S; ++i) { auto d = _mm512_loadu_ps(w + (g + i) * GROUP);
                for (int iy = 0; iy < Y; ++iy) s[i].acc[iy] = _mm512_fmadd_ps(_mm512_mul_ps(d, _mm512_set1_ps(y[iy][ibl].d)), F ? _mm512_castsi512_ps(s[i].sum[iy]) : _mm512_cvtepi32_ps(s[i].sum[iy]), s[i].acc[iy]); }
        }
        for (int i = 0; i < S; ++i) for (int iy = 0; iy < Y; ++iy) _mm512_storeu_ps(out[iy] + 16 * (g + i), s[i].acc[iy]);
    }
}
typedef void (*Kernel)(const char *, int, const Act * const *, float * const *, size_t);
int main(int argc, char ** argv) {
    const int threads = 4; omp_set_num_threads(threads);
    const int groups = 1 << 17; const size_t bytes = GROUP * groups; // 2.3 GB
    char * data = (char *) mmap(nullptr, bytes + (4 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    data = (char *) (((uintptr_t) data + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(data, bytes, MADV_HUGEPAGE);
#pragma omp parallel for
    for (size_t i = 0; i < bytes; i += 4096) memset(data + i, 0x37, std::min<size_t>(4096, bytes - i));
    std::vector<Act> acts(8 * WIDTH / 256); for (auto & a : acts) { a.d = 0.01f; for (auto & q : a.qs) q = rand() % 255 - 127; for (int i = 0; i < 16; ++i) { int t = 0; for (int j = 0; j < 16; ++j) t += a.qs[16 * i + j]; a.bsums[i] = t; } }
    const Act * y[8]; for (int i = 0; i < 8; ++i) { y[i] = acts.data() + i * WIDTH / 256; for (int k = 0; k < 64; ++k) BF[i][k] = y[i][k / 8].bsums[2 * (k % 8)] + y[i][k / 8].bsums[2 * (k % 8) + 1]; }
    struct Row { const char * name; Kernel k; int tokens; };
    Row rows[] = { { "1 token  4 places   ", kernel<1,4,0>, 1 }, { "1 token  4 places  f", kernel<1,4,0,true>, 1 }, { "2 tokens 4 places   ", kernel<2,4,0>, 2 }, { "2 tokens 4 places  f", kernel<2,4,0,true>, 2 },
                   { "4 tokens 4 places   ", kernel<4,4,0>, 4 }, { "4 tokens 4 places  f", kernel<4,4,0,true>, 4 }, { "6 tokens 1 place    ", kernel<6,1,0>, 6 }, { "6 tokens 4 places   ", kernel<6,4,0>, 6 }, { "6 tokens 4 places  f", kernel<6,4,0,true>, 6 },
                   { "8 tokens 1 place    ", kernel<8,1,0>, 8 }, { "8 tokens 4 places   ", kernel<8,4,0>, 8 }, { "8 tokens 4 places  f", kernel<8,4,0,true>, 8 }, { "8 tokens 1 place   f", kernel<8,1,0,true>, 8 } };
    { std::vector<float> o(16 * 128); float * p[8], * q[8]; for (int i = 0; i < 8; ++i) { p[i] = &o[128 * i]; q[i] = &o[1024 + 128 * i]; } kernel<8,4,0>(data, 4, y, p, 0); kernel<8,4,0,true>(data, 4, y, q, 0); double d = 0; for (int i = 0; i < 8; ++i) for (int j = 0; j < 64; ++j) d = std::max(d, double(std::abs(p[i][j] - q[i][j]) / (std::abs(p[i][j]) + 1e-9f))); printf("largest relative difference %.2g\n", d); }
    size_t aheads[] = { 0, 4096 };
    printf("GB of weights per second, %d threads          read-ahead:", threads); for (auto a : aheads) printf("%8zu", a); printf("   in cache\n");
    for (auto & r : rows) {
        printf("%s                                    ", r.name);
        for (size_t a : aheads) {
            double best = 0;
            for (int round = 0; round < 2; ++round) {
                auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel
                { std::vector<float> o(8 * 128); float * out[8]; for (int i = 0; i < 8; ++i) out[i] = &o[128 * i];
#pragma omp for schedule(static)
                  for (int g = 0; g < groups; g += 8) r.k(data + g * GROUP, 8, y, out, a); }
                best = std::max(best, bytes / 1e9 / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            printf("%8.1f", best);
        }
        auto t0 = std::chrono::steady_clock::now(); const int rep = 4000;
#pragma omp parallel
        { std::vector<float> o(8 * 128); float * out[8]; for (int i = 0; i < 8; ++i) out[i] = &o[128 * i]; for (int i = 0; i < rep; ++i) r.k(data + omp_get_thread_num() * 64 * GROUP, 8, y, out, 0); }
        printf("%8.1f\n", threads * rep * 8.0 * GROUP / 1e9 / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
}
