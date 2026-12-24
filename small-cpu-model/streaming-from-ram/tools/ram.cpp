// ram [SECONDS_PER_VARIANT_ROUND ROUNDS]: how fast weights can be read from memory. All variants in turns inside one program, cold data only.
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <atomic>
#include <thread>
#include <vector>
#include <string>
#include <functional>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <random>
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
static char * room(size_t n, bool huge) { char * p = (char *) mmap(nullptr, n + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (char *) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(p, n, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE); std::vector<std::thread> t; for (int k = 0; k < 4; k++) t.emplace_back([=] { memset(p + n / 4 * k, k + 1, n / 4); }); for (auto & x : t) x.join(); return p; }
struct V { std::string name; int threads, streams, t1, t0; size_t block; int kind; };   // kind 0 forwards, 1 backwards, 2 lines of each 4 KB page in mixed order, 3 AMX tiles, 4 pages of 4 KB, 5 non-temporal hint, 6 all threads through the same blocks (4 parts of each block)
static size_t N = (size_t) 6 << 30; static char * big, * small; static volatile uint64_t sink;
struct __attribute__((packed)) TC { uint8_t palette, start, r[14]; uint16_t colsb[16]; uint8_t rows[16]; };
template <int S> static __m512i read(const char * p, size_t len, int t1, int t0, int kind) {   // S streams, each through its own part of the block
    __m512i a = _mm512_setzero_si512(); const size_t part = len / S;
    if (kind == 3) { for (size_t i = 0; i < len; i += 4096) { for (int j = 0; j < 4096; j += 64) { if (t1) _mm_prefetch(p + i + j + t1, _MM_HINT_T1); if (t0) _mm_prefetch(p + i + j + t0, _MM_HINT_T0); } _tile_loadd(0, p + i, 64); _tile_loadd(1, p + i + 1024, 64); _tile_loadd(2, p + i + 2048, 64); _tile_loadd(3, p + i + 3072, 64); } return a; }
    if (kind == 1) { for (size_t i = len; i > 0; i -= 64) { if (t1) _mm_prefetch(p + i - 64 - t1, _MM_HINT_T1); if (t0) _mm_prefetch(p + i - 64 - t0, _MM_HINT_T0); a = _mm512_xor_si512(a, _mm512_load_si512(p + i - 64)); } return a; }
    if (kind == 2) { for (size_t i = 0; i < len; i += 4096) for (int k = 0; k < 64; k++) { const size_t j = i + (k * 29 % 64) * 64; if (t1) _mm_prefetch(p + j + t1, _MM_HINT_T1); if (t0) _mm_prefetch(p + j + t0, _MM_HINT_T0); a = _mm512_xor_si512(a, _mm512_load_si512(p + j)); } return a; }
    if (kind == 5) { for (size_t i = 0; i < len; i += 64) { _mm_prefetch(p + i + t0, _MM_HINT_NTA); a = _mm512_xor_si512(a, _mm512_load_si512(p + i)); } return a; }
    for (size_t i = 0; i < part; i += 64) for (int s = 0; s < S; s++) { const char * q = p + s * part + i; if (t1) _mm_prefetch(q + t1, _MM_HINT_T1); if (t0) _mm_prefetch(q + t0, _MM_HINT_T0); a = _mm512_xor_si512(a, _mm512_load_si512(q)); }
    return a;
}
static double run(const V & v, double secs, uint64_t seed) {
    std::atomic<int> ready{0}; std::atomic<bool> go{false}, stop{false}; std::vector<uint64_t> bytes(v.threads); std::vector<std::thread> th; const char * base = v.kind == 4 ? small : big; const size_t n = v.kind == 4 ? N / 4 : N;
    for (int t = 0; t < v.threads; t++) th.emplace_back([&, t] {
        cpu_set_t c; CPU_ZERO(&c); CPU_SET(t, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); if (v.kind == 3) { TC k{}; k.palette = 1; for (int i = 0; i < 8; i++) k.colsb[i] = 64, k.rows[i] = 16; _tile_loadconfig(&k); }
        std::mt19937_64 rnd(seed * 977 + (v.kind == 6 ? 0 : t)); uint64_t b = 0; __m512i a = _mm512_setzero_si512(); ready++; while (!go) _mm_pause(); const size_t blocks = n / v.block;
        while (!stop) { const char * p = base + rnd() % blocks * v.block; size_t len = v.block; if (v.kind == 6) len /= v.threads, p += len * t; const int k = v.kind == 4 || v.kind == 6 ? 0 : v.kind;
            a = _mm512_xor_si512(a, v.streams == 1 ? read<1>(p, len, v.t1, v.t0, k) : v.streams == 2 ? read<2>(p, len, v.t1, v.t0, k) : v.streams == 4 ? read<4>(p, len, v.t1, v.t0, k) : v.streams == 8 ? read<8>(p, len, v.t1, v.t0, k) : read<16>(p, len, v.t1, v.t0, k)); b += len; }
        bytes[t] = b; sink += _mm512_reduce_add_epi64(a); if (v.kind == 3) _tile_release(); });
    while (ready < v.threads) _mm_pause(); const double a = now(); go = true; usleep(secs * 1e6); stop = true; for (auto & x : th) x.join(); const double d = now() - a; uint64_t s = 0; for (auto b : bytes) s += b; return s / d / 1e9;
}
int main(int c, char ** a) {
    const double secs = c > 1 ? atof(a[1]) : 0.06; const int rounds = c > 2 ? atoi(a[2]) : 9; syscall(SYS_arch_prctl, 0x1023, 18);
    big = room(N, true); small = room(N / 4, false); const size_t E = 1 << 20; const int K = 1024;
    std::vector<V> v = {
        {"1 thread, plain", 1, 1, 0, 0, E, 0}, {"1 thread, far + near fetch", 1, 1, 12 * K, K, E, 0}, {"1 thread, 4 streams + fetch", 1, 4, 4 * K, K, E, 0}, {"2 threads, far + near", 2, 1, 12 * K, K, E, 0}, {"3 threads, far + near", 3, 1, 12 * K, K, E, 0},
        {"plain", 4, 1, 0, 0, E, 0}, {"near 2K", 4, 1, 0, 2 * K, E, 0}, {"far 12K + near 1K", 4, 1, 12 * K, K, E, 0}, {"far 32K + near 1K", 4, 1, 32 * K, K, E, 0}, {"far 64K + near 2K", 4, 1, 64 * K, 2 * K, E, 0},
        {"2 streams plain", 4, 2, 0, 0, E, 0}, {"4 streams plain", 4, 4, 0, 0, E, 0}, {"8 streams plain", 4, 8, 0, 0, E, 0}, {"16 streams plain", 4, 16, 0, 0, E, 0}, {"2 streams far 8K + 1K", 4, 2, 8 * K, K, E, 0}, {"4 streams far 4K + 1K", 4, 4, 4 * K, K, E, 0}, {"8 streams far 2K + 512", 4, 8, 2 * K, 512, E, 0},
        {"backwards far + near", 4, 1, 12 * K, K, E, 1}, {"mixed lines in a page + far", 4, 1, 12 * K, K, E, 2}, {"tiles plain", 4, 1, 0, 0, E, 3}, {"tiles far + near", 4, 1, 12 * K, 2 * K, E, 3}, {"non-temporal 2K", 4, 1, 0, 2 * K, E, 5},
        {"4 KB pages, far + near", 4, 1, 12 * K, K, E, 4}, {"blocks of 64 KB, far + near", 4, 1, 12 * K, K, 64 * K, 0}, {"blocks of 16 MB, far + near", 4, 1, 12 * K, K, 16 * E, 0}, {"one block shared by 4", 4, 1, 12 * K, K, E, 6}, {"one 64 KB block shared by 4", 4, 1, 4 * K, K, 64 * K, 6}};
    std::vector<std::vector<double>> r(v.size()); std::mt19937 g(1); std::vector<int> o(v.size()); for (size_t i = 0; i < o.size(); i++) o[i] = i;
    for (int k = 0; k < rounds; k++) { std::shuffle(o.begin(), o.end(), g); for (int i : o) r[i].push_back(run(v[i], secs, 1000 * k + i)); }
    const size_t ref = 7; for (size_t i = 0; i < v.size(); i++) { std::vector<double> q, s = r[i]; for (int k = 0; k < rounds; k++) q.push_back(r[i][k] / r[ref][k]); std::sort(q.begin(), q.end()); std::sort(s.begin(), s.end()); printf("%-32s %6.1f GB/s (%5.1f to %5.1f)   %.2f of far+near\n", v[i].name.c_str(), s[rounds / 2], s.front(), s.back(), q[rounds / 2]); }
    // latency: pointer chase over 2 GB, alone and with 3 cores reading
    const size_t L = (size_t) 2 << 30, n = L / 64; std::mt19937_64 q(5); std::vector<uint32_t> p(n); for (size_t i = 0; i < n; i++) p[i] = i; for (size_t i = n - 1; i > 0; i--) std::swap(p[i], p[q() % i]); for (size_t i = 0; i < n; i++) *(uint32_t *) (big + (size_t) i * 64) = p[i];
    for (int load : {0, 1, 3}) { std::atomic<bool> stop{false}; std::atomic<uint64_t> by{0}; std::vector<std::thread> t; for (int k = 0; k < load; k++) t.emplace_back([&, k] { cpu_set_t c; CPU_ZERO(&c); CPU_SET(k + 1, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); std::mt19937_64 z(k); __m512i a = _mm512_setzero_si512(); while (!stop) { a = _mm512_xor_si512(a, read<1>(big + L + z() % ((N - L) / E) * E, E, 12 * K, K, 0)); by += E; } sink += _mm512_reduce_add_epi64(a); });
        cpu_set_t c; CPU_ZERO(&c); CPU_SET(0, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); uint32_t x = q() % n; const double s = now(); by = 0; const int M = 1500000; for (int i = 0; i < M; i++) x = *(uint32_t *) (big + (size_t) x * 64); const double d = now() - s; sink += x; stop = true; for (auto & y : t) y.join(); printf("latency with %d other cores reading: %.0f ns (they read %.1f GB/s)\n", load, 1e9 * d / M, by / d / 1e9); }
}
