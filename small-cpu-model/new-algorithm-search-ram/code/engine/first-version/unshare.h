#pragma once
// Two of our threads can end up on one physical core after a pause. Each then gets half of the core's queue to the RAM. unshare() measures
// all threads at the same time with 25 us of arithmetic; if two are slow, the slowest one sleeps for a moment, so that the host places it again.
#include <unistd.h>
struct Unshare {
    double best = 0, speed[64] = {}; long tests = 0, shared = 0, naps = 0, solved = 0; bool bad = false;
    static double clock() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static double burst(double us) {
        __m512 a[12]; for (auto & x : a) x = _mm512_set1_ps(0.5f); const __m512 m = _mm512_set1_ps(0.999f), c = _mm512_set1_ps(0.001f); long n = 0; const double t = clock(); double b;
        do { for (int i = 0; i < 200; i++) for (auto & x : a) { x = _mm512_fmadd_ps(x, m, c); asm volatile("" : "+v"(x)); } n += 2400; } while ((b = clock()) - t < us * 1e-6); return n / (b - t) / 1e9; }
    template <class P> int slow(P & pool) {   // how many threads are slow, twice in a row
        int k = pool.n; for (int r = 0; r < 2; r++) { pool.run([&](int t) { pool.barrier(); speed[t] = burst(25); }); for (int t = 0; t < pool.n; t++) best = std::max(best, speed[t]); int now_slow = 0; for (int t = 0; t < pool.n; t++) now_slow += speed[t] < 0.72 * best; k = std::min(k, now_slow); if (k < 2) break; } tests++; return k; }
    int turn = 0; bool both = false;   // both: the two slowest take turns
    template <class P> void nap(P & pool, int us) { int who = 0, second = -1; for (int t = 1; t < pool.n; t++) if (speed[t] < speed[who]) who = t; for (int t = 0; t < pool.n; t++) if (t != who && (second < 0 || speed[t] < speed[second])) second = t; if (both && (turn++ & 1)) who = second; naps++; pool.run([&](int t) { if (t == who) usleep(us); }); }
    template <class P> bool operator()(P & pool, int tries, bool mend, int us = 30) { int k = slow(pool); bad = k >= 2; shared += bad; const bool was = bad; if (mend) for (int i = 0; i < tries && bad; i++) { nap(pool, us); bad = slow(pool) >= 2; } solved += was && !bad; return was; }
};
