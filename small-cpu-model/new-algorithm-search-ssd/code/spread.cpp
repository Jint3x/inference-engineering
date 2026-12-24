// spread FILE SECONDS CELL...  cell = NAME:START_MB:STREAMS:MB_PER_STREAM:APART_MB:READ_KB:DEPTH_PER_STREAM   cold reading with streams that are APART_MB apart
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <algorithm>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int c, char ** v) {
    const int f = open(v[1], O_RDONLY | O_DIRECT); if (f < 0) { perror(v[1]); return 1; } const double stop = now() + atof(v[2]);
    for (int i = 3; i < c && now() < stop; i++) { char n[32]; size_t s, mb, ap, kb; int K, Q; if (sscanf(v[i], "%31[^:]:%zu:%d:%zu:%zu:%zu:%d", n, &s, &K, &mb, &ap, &kb, &Q) != 7) return 1;
        std::vector<std::atomic<size_t>> at(K); for (auto & a : at) a = 0; std::vector<std::thread> th; std::atomic<size_t> got{0}; const size_t B = kb << 10; const double a = now();
        for (int k = 0; k < K; k++) for (int q = 0; q < Q; q++) th.emplace_back([&, k] { char * b = (char *) mmap(nullptr, 4 << 20, 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), * p = (char *) (((uintptr_t) b + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(p, 2 << 20, MADV_HUGEPAGE); for (size_t o; (o = at[k].fetch_add(B)) + B <= mb << 20;) { const ssize_t r = pread(f, p, B, ((s + ap * k) << 20) + o); if (r != (ssize_t) B) { fprintf(stderr, "short read at %zu MB\n", s + ap * k); break; } got += r; } munmap(b, 4 << 20); });
        for (auto & x : th) x.join(); const double d = now() - a; printf("%-14s %3d streams, %3zu MB apart, %4zu KB reads, %d deep: %5.0f MB in %6.3f s = %6.3f GB/s\n", n, K, ap, kb, Q, got / 1048576., d, got / d / 1e9); fflush(stdout); }
}
