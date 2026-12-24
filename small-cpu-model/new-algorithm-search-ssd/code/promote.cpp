// promote TRACE IMAGE SHARE% MODE FROM WORDS: plays recorded expert choices against a real file with a cache of SHARE% of the experts in RAM (least recently used goes).
// MODE none: only read. MODE promote: after a miss, the expert's unchanged bytes are written back in place while no read is waiting.
// Computing is played by waiting 25 ms per word. Prints the time spent waiting for the disk.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t S = 104448 * 16, PART = S / 4; constexpr int L = 27, E = 160, K = 16;   // an expert is 408 pages
int main(int, char ** v) {
    const double share = atof(v[3]) / 100; const bool promote = !strcmp(v[4], "promote"); const int from = atoi(v[5]), n = atoi(v[6]); FILE * tf = fopen(v[1], "rb"); std::vector<uint8_t> tr((size_t) 4096 * L * K); if (fread(tr.data(), 1, tr.size(), tf) != tr.size()) return 1; fclose(tf);
    const int f = open(v[2], O_RDWR | O_DIRECT); if (f < 0) { perror(v[2]); return 1; } const int slots = L * E * share; const size_t bytes = slots * S; char * ram = (char *) mmap(nullptr, bytes + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); ram = (char *) (((uintptr_t) ram + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(ram, bytes, MADV_HUGEPAGE); memset(ram, 0, bytes);
    std::vector<int> where(L * E, -1), who(slots, -1); std::vector<long> last(slots, -1); std::vector<char> fast(L * E, 0), queued(L * E, 0); std::vector<std::atomic<int>> busy(slots); for (auto & b : busy) b = 0; long clock = 0;
    struct Job { int x, slot, part; }; std::mutex m; std::condition_variable cv, done; std::deque<Job> jobs; std::deque<std::pair<int, int>> back; int open_reads = 0; bool stop = false; std::atomic<long> written{0};
    std::vector<std::thread> th; for (int t = 0; t < 16; t++) th.emplace_back([&] { while (true) { std::unique_lock g(m); cv.wait(g, [&] { return stop || !jobs.empty(); }); if (jobs.empty()) return; const Job j = jobs.front(); jobs.pop_front(); g.unlock(); if (pread(f, ram + j.slot * S + j.part * PART, PART, j.x * S + j.part * PART) != (ssize_t) PART) { perror("read"); exit(1); } g.lock(); if (--open_reads == 0) done.notify_all(); } });
    std::thread wr([&] { while (true) { std::pair<int, int> w; { std::unique_lock g(m); if (stop) return; if (open_reads || back.empty()) { g.unlock(); std::this_thread::sleep_for(std::chrono::microseconds(100)); continue; } w = back.front(); back.pop_front(); if (where[w.first] != w.second) { queued[w.first] = 0; continue; } busy[w.second] = 1; }
        for (int p = 0; p < 4; p++) { while (true) { { std::lock_guard g(m); if (!open_reads || stop) break; } std::this_thread::sleep_for(std::chrono::microseconds(50)); } if (pwrite(f, ram + w.second * S + p * PART, PART, w.first * S + p * PART) != (ssize_t) PART) { perror("write"); exit(1); } } busy[w.second] = 0; fast[w.first] = 1; written++; } });
    double wait = 0, sum = 0; long miss = 0, again = 0, all_miss = 0; std::vector<char> seen(L * E, 0); const double begin = now();
    for (int i = 0; i < n; i++) { for (int l = 0; l < L; l++) { const uint8_t * c = &tr[((size_t) (from + i) * L + l) * K]; std::vector<int> need; for (int k = 0; k < K; k++) { const int x = l * E + c[k]; if (where[x] >= 0) last[where[x]] = ++clock; else need.push_back(x); }
            if (!need.empty()) { const double a = now(); { std::unique_lock g(m); for (int x : need) { int s = -1; for (int q = 0; q < slots; q++) if (!busy[q] && (s < 0 || last[q] < last[s])) s = q; if (who[s] >= 0) where[who[s]] = -1; who[s] = x; where[x] = s; last[s] = ++clock; miss++; again += seen[x]; seen[x] = 1; for (int p = 0; p < 4; p++) jobs.push_back({x, s, p}), open_reads++; } cv.notify_all(); done.wait(g, [&] { return open_reads == 0; }); if (promote) for (int x : need) if (!fast[x] && !queued[x]) queued[x] = 1, back.push_back({x, where[x]}); } wait += now() - a; }
            const double e = now() + 0.025 / L; while (now() < e) std::this_thread::yield(); }
        if ((i + 1) % 128 == 0) { printf("words %4d to %4d: %5.1f missing experts per word (%3.0f %% seen before), waiting for the disk %6.1f ms per word, %5.2f GB/s while waiting; written back so far %ld\n", i - 127, i, miss / 128., 100. * again / std::max(1l, miss), wait / 128 * 1e3, miss * S / wait / 1e9, written.load()); fflush(stdout); sum += wait; all_miss += miss; wait = miss = again = 0; } }
    printf("%s, %s %% in RAM: %.1f ms per word waiting, %.1f missing experts per word, %.1f s in all\n", v[4], v[3], sum / n * 1e3, (double) all_miss / n, now() - begin); { std::lock_guard g(m); stop = true; } cv.notify_all(); for (auto & t : th) t.join(); wr.join();
}
