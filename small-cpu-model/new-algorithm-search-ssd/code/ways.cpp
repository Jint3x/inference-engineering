// ways: how fast can cores pull cold lines, by the way of asking. Every mode reads its own fresh stretch of 256 MB per core, modes take turns.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <functional>
#include <immintrin.h>
#include <thread>
#include <vector>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
typedef const char * P; static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static char * big(size_t n) { char * p = (char *) mmap(nullptr, n + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (char *) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(p, n, MADV_HUGEPAGE); return p; }
static void pin(int t) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(t, &s); sched_setaffinity(0, sizeof s, &s); }
static std::atomic<uint64_t> sink;
template <int H> static inline void pf(P p) { _mm_prefetch(p, (_mm_hint) H); }
template <int H, int DIST> static void ahead(P p, size_t n, char *) { __m512i s = _mm512_setzero_si512(); for (size_t i = 0; i < n; i += 64) { pf<H>(p + i + DIST); s = _mm512_add_epi64(s, _mm512_load_si512(p + i)); } sink += _mm512_reduce_add_epi64(s); }
static void plain(P p, size_t n, char *) { __m512i s = _mm512_setzero_si512(); for (size_t i = 0; i < n; i += 64) s = _mm512_add_epi64(s, _mm512_load_si512(p + i)); sink += _mm512_reduce_add_epi64(s); }
template <int FAR> static void two(P p, size_t n, char *) { __m512i s = _mm512_setzero_si512(); for (size_t i = 0; i < n; i += 64) { pf<_MM_HINT_T2>(p + i + FAR); pf<_MM_HINT_T0>(p + i + 1024); s = _mm512_add_epi64(s, _mm512_load_si512(p + i)); } sink += _mm512_reduce_add_epi64(s); }
template <int H> static void only(P p, size_t n, char *) { for (size_t i = 0; i < n; i += 64) pf<H>(p + i); _mm_mfence(); }   // ask and never look
template <int K> static void streams(P p, size_t n, char *) { __m512i s = _mm512_setzero_si512(); const size_t part = n / K; for (size_t i = 0; i < part; i += 64) for (int k = 0; k < K; k++) { pf<_MM_HINT_T0>(p + k * part + i + 1024); s = _mm512_add_epi64(s, _mm512_load_si512(p + k * part + i)); } sink += _mm512_reduce_add_epi64(s); }
template <int K> static void streams_plain(P p, size_t n, char *) { __m512i s = _mm512_setzero_si512(); const size_t part = n / K; for (size_t i = 0; i < part; i += 64) for (int k = 0; k < K; k++) s = _mm512_add_epi64(s, _mm512_load_si512(p + k * part + i)); sink += _mm512_reduce_add_epi64(s); }
static void movsb(P p, size_t n, char * b) { for (size_t i = 0; i < n; i += 65536) { const void * from = p + i; void * to = b; size_t c = 65536; asm volatile("rep movsb" : "+S"(from), "+D"(to), "+c"(c) : : "memory"); } }
static void touch_page(P p, size_t n, char *) { __m512i s = _mm512_setzero_si512(); for (size_t i = 0; i < n; i += 64) { if (!(i & 4095)) { pf<_MM_HINT_T0>(p + i + 8192); pf<_MM_HINT_T0>(p + i + 8192 + 64); pf<_MM_HINT_T0>(p + i + 8192 + 128); } s = _mm512_add_epi64(s, _mm512_load_si512(p + i)); } sink += _mm512_reduce_add_epi64(s); }
__attribute__((target("amx-tile,amx-int8"))) static void tiles(P p, size_t n, char *) { static thread_local bool on = false; if (!on) { on = true; struct { uint8_t pal, start, none[14]; uint16_t w[16]; uint8_t h[16]; } c = {}; c.pal = 1; for (int i = 0; i < 8; i++) c.w[i] = 64, c.h[i] = 16; _tile_loadconfig(&c); } for (size_t i = 0; i < n; i += 8192) { for (int k = 0; k < 8; k++) for (int j = 0; j < 16; j++) if (!(j & 3)) pf<_MM_HINT_T1>(p + i + 8192 * 2 + k * 1024 + j * 64); _tile_loadd(0, p + i, 64); _tile_loadd(1, p + i + 1024, 64); _tile_loadd(2, p + i + 2048, 64); _tile_loadd(3, p + i + 3072, 64); _tile_loadd(4, p + i + 4096, 64); _tile_loadd(5, p + i + 5120, 64); _tile_loadd(6, p + i + 6144, 64); _tile_loadd(7, p + i + 7168, 64); } }
int main(int c, char ** v) {
    syscall(SYS_arch_prctl, 0x1023, 18); const int rounds = c > 1 ? atoi(v[1]) : 4; const size_t part = 64 << 20; struct Mode { const char * name; void (* f)(P, size_t, char *); };
    std::vector<Mode> m = {{"plain loads", plain}, {"T0 1 KB ahead", ahead<_MM_HINT_T0, 1024>}, {"T0 2 KB ahead", ahead<_MM_HINT_T0, 2048>}, {"T1 4 KB ahead", ahead<_MM_HINT_T1, 4096>}, {"T1 16 KB ahead", ahead<_MM_HINT_T1, 16384>}, {"T2 16 KB ahead", ahead<_MM_HINT_T2, 16384>}, {"NTA 1 KB ahead", ahead<_MM_HINT_NTA, 1024>}, {"NTA 2 KB ahead", ahead<_MM_HINT_NTA, 2048>}, {"T2 64 KB + T0 1 KB", two<65536>}, {"T2 512 KB + T0 1 KB", two<524288>},
        {"ask only, T0", only<_MM_HINT_T0>}, {"ask only, T1", only<_MM_HINT_T1>}, {"ask only, T2", only<_MM_HINT_T2>}, {"ask only, NTA", only<_MM_HINT_NTA>}, {"2 streams", streams<2>}, {"4 streams", streams<4>}, {"8 streams", streams<8>}, {"4 streams, plain", streams_plain<4>}, {"8 streams, plain", streams_plain<8>}, {"16 streams, plain", streams_plain<16>}, {"rep movsb to 64 KB", movsb}, {"3 lines of a page 8 KB ahead", touch_page}, {"tiles", tiles}};
    const size_t R = (size_t) 3 << 30; char * ram = big(4 * R / 2 + (1 << 20)); const size_t mine = R / 2; { std::vector<std::thread> th; for (int t = 0; t < 4; t++) th.emplace_back([&, t] { pin(t); memset(ram + mine * t, t + 1, mine); }); for (auto & x : th) x.join(); }
    for (int T : {1, 4}) { std::vector<std::vector<double>> g(m.size()); size_t at = 0; for (int r = 0; r < rounds; r++) for (size_t k = 0; k < m.size(); k++) { std::atomic<int> ready{0}; std::vector<std::thread> th; std::vector<double> d(T); const size_t o = at; at = (at + part) % (mine - part);
            for (int t = 0; t < T; t++) th.emplace_back([&, t] { pin(t); static thread_local char buf[65536 + 64]; memset(buf, 1, sizeof buf); ready++; while (ready < T) _mm_pause(); const double a = now(); m[k].f(ram + mine * t + (o & ~(size_t) 4095), part, (char *) (((uintptr_t) buf + 63) & ~(uintptr_t) 63)); d[t] = now() - a; }); for (auto & x : th) x.join(); g[k].push_back(part * T / *std::max_element(d.begin(), d.end()) / 1e9); }
        printf("%d core%s\n", T, T > 1 ? "s" : ""); for (size_t k = 0; k < m.size(); k++) { std::sort(g[k].begin(), g[k].end()); printf("  %-30s %5.1f GB/s (%.1f to %.1f)\n", m[k].name, g[k][g[k].size() / 2], g[k][0], g[k].back()); } fflush(stdout); }
}
