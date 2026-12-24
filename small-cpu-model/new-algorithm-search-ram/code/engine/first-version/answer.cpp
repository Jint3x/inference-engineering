// answer MODEL SMALL TOKENS EPISODES PASSES SLEEP_MS WORDS: the program waits like between two requests, then writes one answer. With and without unshare() in turns.
#include "engine.h"
#include "reader.h"
#include "unshare.h"
#include <chrono>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { return Unshare::clock(); }
static std::vector<int32_t> toks(const char * n) { FILE * f = fopen(n, "rb"); fseek(f, 0, SEEK_END); std::vector<int32_t> t(ftell(f) / 4); rewind(f); if (fread(t.data(), 4, t.size(), f) != t.size()) exit(1); fclose(f); return t; }
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 4096); auto tok = toks(v[3]); const int E = atoi(v[4]), P = atoi(v[5]), M = atoi(v[7]); const int ms = atoi(v[6]); Unshare u; for (int i = 0; i < 300; i += 100) e.forward(&tok[i], 100, i); for (int i = 0; i < 5; i++) e.pool.run([&](int t) { u.speed[t] = Unshare::burst(1000); if (t == 0) u.best = std::max(u.best, u.speed[0]); });
    // Only waits that end with a shared core are followed by an answer (and every 40th other one, for comparison), so that a minute holds enough cases.
    struct R { std::vector<double> bad, good, first, over; int still = 0; } r[2]; const double end = now() + E; long waits = 0, shared = 0, k[2] = {}; u.both = true; int at0 = 0;
    while (now() < end) { usleep(ms * 1000); waits++; const double t0 = now(); const bool was = u(e.pool, 0, false); shared += was; if (!was && waits % 40) continue; const int mode = k[was]++ & 1; R & q = r[mode]; if (was && mode) u(e.pool, 12, true, 300); const double t1 = now(); q.still += was && u.bad; double t2 = t1; at0 += 7;
        for (int p = 0; p < P; p++) { const int at = 300 + (at0 + p * 5) % 400; e.forward(&tok[at], M, at); if (mode && was && u.bad) u(e.pool, 4, true, 300); if (p == 0) t2 = now(); } const double t3 = now(); (was ? q.bad : q.good).push_back(1e3 * (t3 - t0)); if (was) q.first.push_back(1e3 * (t2 - t0)), q.over.push_back(1e3 * (t1 - t0)); }
    auto mean = [](std::vector<double> & x) { double s = 0; for (double a : x) s += a; return x.empty() ? 0 : s / x.size(); }; auto se = [&](std::vector<double> & x) { const double m = mean(x); double s = 0; for (double a : x) s += (a - m) * (a - m); return x.size() < 2 ? 0 : std::sqrt(s / (x.size() - 1) / x.size()); };
    printf("%ld waits of %d ms, %ld ended with a shared core (%.1f %%)\n", waits, ms, shared, 100. * shared / waits);
    for (int m = 0; m < 2; m++) printf("%-8s answer of %d passes: started apart %.1f ms (%zu), started shared %.1f +- %.1f ms (%zu), of that first pass %.1f, tests and naps %.2f, not apart after the tries %d\n", m ? "repair" : "nothing", P, mean(r[m].good), r[m].good.size(), mean(r[m].bad), se(r[m].bad), r[m].bad.size(), mean(r[m].first), mean(r[m].over), r[m].still);
}
