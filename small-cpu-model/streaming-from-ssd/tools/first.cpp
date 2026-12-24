// first FILE THREADS BLOCK_KB FROM_MB MB: reads a stretch once, in order, with THREADS readers
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
int main(int, char ** v) { const int f = open(v[1], O_RDONLY | O_DIRECT), T = atoi(v[2]); const long B = atol(v[3]) << 10, from = atol(v[4]) << 20, n = (atol(v[5]) << 20) / B; std::atomic<long> k{0}, got{0}; auto a = std::chrono::steady_clock::now(); std::vector<std::thread> t;
    for (int i = 0; i < T; i++) t.emplace_back([&] { char * p = (char *) aligned_alloc(4096, B); for (long j; (j = k++) < n;) got += pread(f, p, B, from + j * B); }); for (auto & x : t) x.join();
    const double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); printf("%s from %s MB, %d readers of %s KB: %.0f MB in %.1f s, %.0f MB/s\n", v[1], v[4], T, v[3], got / 1e6, d, got / 1e6 / d); }
