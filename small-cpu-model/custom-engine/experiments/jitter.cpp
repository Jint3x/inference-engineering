// Are the cores taken away for moments? Times a tiny fixed loop over and over on all 4 cores and reports the gaps.
#include <cstdio>
#include <sched.h>
#include <thread>
#include <time.h>
#include <vector>
#include <algorithm>
#include <x86intrin.h>
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int c, char ** v) { const double sec = c > 1 ? atof(v[1]) : 3; const int T = c > 2 ? atoi(v[2]) : 4; std::vector<std::vector<double>> g(T); std::vector<double> lost(T), t0(T); std::vector<std::thread> th; for (int i = 0; i < T; i++) th.emplace_back([&, i] { cpu_set_t s; CPU_ZERO(&s); CPU_SET(i, &s); sched_setaffinity(0, sizeof s, &s); const double a = now(); double p = a; while (p - a < sec) { const double q = now(); if (q - p > 50e-6) { g[i].push_back(q - p); lost[i] += q - p; } p = q; } }); for (auto & x : th) x.join();
    for (int i = 0; i < T; i++) { std::sort(g[i].begin(), g[i].end()); printf("core %d: %zu gaps, %.1f%% of the time lost, middle gap %.2f ms, longest %.2f ms\n", i, g[i].size(), 100 * lost[i] / sec, g[i].empty() ? 0 : 1e3 * g[i][g[i].size() / 2], g[i].empty() ? 0 : 1e3 * g[i].back()); } }
