// cold FILE CELL...   cell = START_MB:LEN_MB:STEP_KB:READ_KB:DEPTH  reads READ_KB of every STEP_KB with DEPTH threads, then the whole range with 16 x 1 MB
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <algorithm>
#include <mutex>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char ** v) {
    const int f = open(v[1], O_RDONLY | O_DIRECT); if (f < 0) { perror(v[1]); return 1; }
    auto go = [&](size_t from, size_t len, size_t step, size_t B, int q) { std::atomic<size_t> at{0}; std::vector<float> L; std::mutex m; std::vector<std::thread> th; const double a = now();
        for (int t = 0; t < q; t++) th.emplace_back([&] { std::vector<float> l; char * b = (char *) mmap(nullptr, 4 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), * p = (char *) (((uintptr_t) b + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); if (B > 65536) madvise(p, 2 << 20, MADV_HUGEPAGE); for (size_t o; (o = at.fetch_add(step)) + B <= len;) { const double x = now(); if (pread(f, p, B, from + o) < 0) perror("read"); l.push_back(now() - x); } munmap(b, 4 << 20); std::lock_guard g(m); L.insert(L.end(), l.begin(), l.end()); });
        for (auto & x : th) x.join(); const double d = now() - a; std::sort(L.begin(), L.end()); int slow = 0; for (float x : L) slow += x > 5e-3;
        printf("%5zu KB of every %5zu KB, %3d at once: %6.3f s for %4zu MB = %5.2f GB/s | read ms: half %.2f, 90%% %.1f, worst %.0f, over 5 ms: %d of %zu\n", B >> 10, step >> 10, q, d, len >> 20, len / d / 1e9, L[L.size() / 2] * 1e3, L[L.size() * 9 / 10] * 1e3, L.back() * 1e3, slow, L.size()); fflush(stdout); };
    for (int i = 2; i < c; i++) { size_t s, l, st, b; int q; if (sscanf(v[i], "%zu:%zu:%zu:%zu:%d", &s, &l, &st, &b, &q) != 5) return 1; go(s << 20, l << 20, st << 10, b << 10, q); if (st != b || b != 1024) go(s << 20, l << 20, 1 << 20, 1 << 20, 16); }
}
