// both FILE: RAM reading speed of 4 threads alone, SSD reading alone, both at once; and where the SSD's bytes land (time to read them right after)
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <vector>
#include <algorithm>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sys/resource.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static char * big(size_t n) { char * p = (char *) mmap(nullptr, n + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (char *) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(p, n, MADV_HUGEPAGE); return p; }
static void pin(int t) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(t, &s); sched_setaffinity(0, sizeof s, &s); }
static uint64_t scan(const char * p, size_t n) { __m512i s = _mm512_setzero_si512(); for (size_t i = 0; i < n; i += 64) { _mm_prefetch(p + i + 2048, _MM_HINT_T0); s = _mm512_add_epi64(s, _mm512_load_si512(p + i)); } return _mm512_reduce_add_epi64(s); }
int main(int c, char ** v) {
    const size_t R = 4ull << 30; char * ram = big(R); { std::vector<std::thread> th; for (int t = 0; t < 4; t++) th.emplace_back([&, t] { memset(ram + R / 4 * t, t + 1, R / 4); }); for (auto & x : th) x.join(); }
    const int f = open(v[1], O_RDONLY | O_DIRECT); struct stat st; fstat(f, &st); const size_t B = 1 << 20; std::atomic<uint64_t> sink{0};
    auto run = [&](int readers, int cpus, double secs, size_t ring, double & g_ram, double & g_ssd) {
        std::atomic<uint64_t> a{0}, b{0}, at{(uint64_t) (now() * 1000) % 1000 * B}; std::vector<std::thread> th; const double e = now() + secs; char * buf = big(ring); memset(buf, 1, ring); std::atomic<uint64_t> slot{0};
        for (int t = 0; t < cpus; t++) th.emplace_back([&, t] { pin(t); uint64_t k = 0, s = 0; const size_t P = 4 << 20, n = R / 4 / P; while (now() < e) { s += scan(ram + R / 4 * t + (k++ % n) * P, P); a += P; } sink += s; });
        for (int t = 0; t < readers; t++) th.emplace_back([&] { while (now() < e) { const uint64_t o = at.fetch_add(B) % (st.st_size / B * B), s = slot.fetch_add(1) % (ring / B); if (pread(f, buf + s * B, B, o) != (ssize_t) B) { perror("read"); exit(1); } b += B; } });
        const double t0 = now(); for (auto & x : th) x.join(); const double d = now() - t0; g_ram = a / d / 1e9; g_ssd = b / d / 1e9; munmap(buf, ring);
    };
    for (int r = 0; r < 4; r++) { double x, y, p, q, m, n, i, j; run(0, 4, 1.5, 32 << 20, x, y); run(16, 0, 1.5, 32 << 20, p, q); run(16, 4, 1.5, 32 << 20, m, n); run(16, 4, 1.5, 1024 << 20, i, j);
        printf("RAM alone %.1f | SSD alone %.2f | together, 32 MB ring: RAM %.1f + SSD %.2f = %.1f | 1 GB ring: %.1f + %.2f = %.1f GB/s\n", x, q, m, n, m + n, i, j, i + j); fflush(stdout); }
    // where do the bytes land? read 1 MB from the SSD, then time the first read by a core, next to a cold and a cached buffer
    pin(0); std::vector<double> d1, d2, d3; char * buf = big(64 << 20); memset(buf, 1, 64 << 20);
    for (int r = 0; r < 200; r++) { char * p = buf + (r % 32) * B; if (pread(f, p, B, (size_t) (r * 37 % 900) * B) != (ssize_t) B) return 1; double t = now(); sink += scan(p, B); d1.push_back(now() - t); const char * z = ram + (size_t) (r * 13 % 4000) * B; t = now(); sink += scan(z, B); d2.push_back(now() - t); t = now(); sink += scan(z, B); d3.push_back(now() - t); }
    for (auto * d : {&d1, &d2, &d3}) std::sort(d->begin(), d->end()); printf("reading 1 MB with one core: just arrived from the SSD %.1f GB/s, from RAM %.1f, just read (L2) %.1f\n", B / d1[100] / 1e9, B / d2[100] / 1e9, B / d3[100] / 1e9);
}
