#pragma once
// Gets two of our threads off one physical core.
// On a rented machine our processors are virtual, and after a pause the host sometimes puts two of them on one physical core. Both then get
// half of that core's queue to the RAM, a pass takes 30 % longer, and it can stay like that for seconds, because busy threads give the host no reason to move them.
// From inside we can't see or choose the place. But all threads can do the same short arithmetic at the same moment: two slow ones mean a shared
// core. To be sure that a neighbour is not the cause, each one runs once more while our others are quiet: only if it gets fast then, two of
// ours share a core. The two slowest then take turns to sleep for 300 us while the others keep spinning, so that the host has to place that one again while it sees
// which cores are busy. After each nap everything is measured again. On some machines this never helps:
// after five failures in a row it rests for a minute. NO_UNSHARE=1 turns it off.
#include "engine.h"
#include <unistd.h>
struct Unshare {
    bool on = !getenv("NO_UNSHARE"), bad = false; long tests = 0, found = 0, naps = 0, solved = 0;

    // Before an answer: many tries, because it starts after a pause
    void start(Pool & pool) { if (resting()) return; const bool now_bad = test(pool); found += now_bad; bad = now_bad; mend(pool, 12); wait = 1; since = 0; }
    // After every pass: again when still shared, with longer and longer pauses, and a look every 16 passes
    void pass(Pool & pool) { if (resting() || ++since < (bad ? wait : 16)) return; since = 0; const bool was = bad; bad = test(pool); found += bad && !was; mend(pool, 4); wait = bad ? std::min(2 * wait, 64) : 1; }

    bool test(Pool & pool) {   // two or more threads slow, twice in a row, and fast when our others are quiet
        tests++; for (int r = 0; r < 2; r++) { pool.run([&](int t) { pool.barrier(); speed[t] = burst(25e-6); }); for (int t = 0; t < pool.n; t++) best = std::max(best, speed[t]); if (count(pool.n, [&](int t) { return slow(t); }) < 2) return false; }
        pool.run([&](int t) { for (int k = 0; k < pool.n; k++) { pool.barrier(); if (k == t) alone[t] = burst(25e-6); } }); return count(pool.n, [&](int t) { return slow(t) && alone[t] > 1.35 * speed[t]; }) >= 2; }

private:
    double best = 0, speed[64] = {}, alone[64] = {}; int wait = 1, since = 0; unsigned turn = 0; int fails = 0; double rest_until = 0;
    bool resting() const { return !on || now() < rest_until; }
    bool slow(int t) const { return speed[t] < 0.72 * best; }
    template <class F> static int count(int n, F f) { int k = 0; for (int t = 0; t < n; t++) k += f(t); return k; }
    static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
    static double burst(double seconds) {   // multiply-adds per second, all in registers
        __m512 a[12]; for (auto & x : a) x = _mm512_set1_ps(0.5f); const __m512 m = _mm512_set1_ps(0.999f), c = _mm512_set1_ps(0.001f); long n = 0; const double t = now(); double b;
        do { for (int i = 0; i < 200; i++) for (auto & x : a) { x = _mm512_fmadd_ps(x, m, c); asm volatile("" : "+v"(x)); } n++; } while ((b = now()) - t < seconds); return n / (b - t); }
    void mend(Pool & pool, int tries) {
        const bool was = bad; for (; bad && tries > 0; tries--) { int a = 0, b = -1; for (int t = 1; t < pool.n; t++) if (speed[t] < speed[a]) a = t; for (int t = 0; t < pool.n; t++) if (t != a && (b < 0 || speed[t] < speed[b])) b = t;
            const int who = turn++ & 1 ? b : a; naps++; pool.run([&](int t) { if (t == who) usleep(300); }); bad = test(pool); }
        solved += was && !bad; if (was) fails = bad ? fails + 1 : 0; if (fails == 5) { fails = 0; bad = false; rest_until = now() + 60; } }
};
