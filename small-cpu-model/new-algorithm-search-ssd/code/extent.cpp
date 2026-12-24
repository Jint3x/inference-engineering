// extent FILE THREADS WAIT_MS: touches 4 KB at a fresh place, waits, then probes one place d KB away. Shows how much one touch brings.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int, char ** v) {
    const int f = open(v[1], O_RDONLY | O_DIRECT); struct stat st; fstat(f, &st); const int T = atoi(v[2]), W = atoi(v[3]); const long ds[] = {128, 256, 512, 1024, 2048, 4096, 8192, -128, -256, -512, -1024, -2048, -4096}; const int nd = 13; const size_t gap = 24u << 20;
    std::atomic<int> next{0}; const int n = (st.st_size - (32 << 20)) / gap; std::map<long, std::vector<double>> got; std::vector<double> first; std::mutex m; std::vector<std::thread> th; const double stop = now() + 50;
    for (int t = 0; t < T; t++) th.emplace_back([&] { char * b = (char *) aligned_alloc(4096, 4096); for (int i; (i = next++) < n && now() < stop;) { const size_t x = (12u << 20) + i * gap; double a = now(); if (pread(f, b, 4096, x) < 0) perror("read"); const double l = now() - a; std::this_thread::sleep_for(std::chrono::milliseconds(W)); const long d = ds[i % nd]; a = now(); if (pread(f, b, 4096, (long) x + d * 1024) < 0) perror("read"); const double p = now() - a; std::lock_guard g(m); first.push_back(l * 1e3); got[d].push_back(p * 1e3); } });
    for (auto & x : th) x.join(); std::sort(first.begin(), first.end()); printf("first touch, ms: 10%% %.1f, half %.1f, 90%% %.1f (n %zu)\n", first[first.size() / 10], first[first.size() / 2], first[first.size() * 9 / 10], first.size());
    for (auto & [d, l] : got) { int warm = 0; std::sort(l.begin(), l.end()); for (double x : l) warm += x < 1.5; printf("%6ld KB away: warm %d of %zu, ms:", d, warm, l.size()); for (double x : l) printf(" %.1f", x); puts(""); }
}
