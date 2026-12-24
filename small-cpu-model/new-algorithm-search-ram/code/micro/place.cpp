// place SECONDS PAUSE_MS: looks for shared physical cores with a 40 us arithmetic test, and tries what makes the host move a processor.
// Episode: all threads sleep PAUSE_MS, wake, test. If shared: keep spinning and test again after 5 and 50 ms, then one of the slow ones sleeps for X us (X in turns), test again, up to 12 tries.
#include "common.h"
static inline double burst(double us) {   // billions of 512-bit multiplications per second, two ports full
    __m512 a[12]; for (auto & x : a) x = _mm512_set1_ps(0.5f); const __m512 m = _mm512_set1_ps(0.999f), c = _mm512_set1_ps(0.001f); long n = 0; const double t = now(); double b; do { for (int i = 0; i < 200; i++) for (auto & x : a) { x = _mm512_fmadd_ps(x, m, c); asm volatile("" : "+v"(x)); } n += 2400; } while ((b = now()) - t < us * 1e-6); return n / (b - t) / 1e9; }
static std::atomic<int> phase{0}, left{4}; static void bar() { const int p = phase.load(); if (left.fetch_sub(1) == 1) { left = 4; phase = p + 1; } else while (phase.load() == p) _mm_pause(); }
static double speed[4];
static int test(int c) { bar(); speed[c] = burst(40); bar(); int k = 0; for (int i = 0; i < 4; i++) k += speed[i] < 0.72 * speed[0] || false; double mx = 0; for (double s : speed) mx = std::max(mx, s); static double best = 0; if (c == 0) best = std::max(best, mx); bar(); k = 0; for (double s : speed) k += s < 0.72 * best; bar(); return k; }   // number of slow processors
int main(int argc, char ** v) {
    const double secs = atof(v[1]); const int pause = atoi(v[2]); const int X[] = {20, 100, 500, 2000}; static long tries[4], good[4], better[4]; static long ep, shared, still5, still50, slept_until[13]; const double end = now() + secs;
    par(4, [&](int c) { for (int e = 0; ; e++) { bar(); static bool stop; if (c == 0) stop = now() > end; bar(); if (stop) return; usleep(pause * 1000); int k = test(c); k = std::min(k, test(c)); if (c == 0) { ep++; shared += k >= 2; } if (k < 2) continue;
        double t = now(); while (now() - t < 0.005) _mm_pause(); int k5 = test(c); t = now(); while (now() - t < 0.045) _mm_pause(); int k50 = test(c); if (c == 0) { still5 += k5 >= 2; still50 += k50 >= 2; } k = k50;
        for (int i = 0; i < 12 && k >= 2; i++) { const int x = (e + i) % 4; int who = 0; for (int j = 0; j < 4; j++) if (speed[j] < speed[who]) who = j; bar(); if (c == who) usleep(X[x]); const int n = std::min(test(c), test(c)); if (c == 0) { tries[x]++; good[x] += n < 2; better[x] += n < k; if (n < 2) slept_until[i + 1]++; } k = n; } } });
    printf("%ld wake-ups, %ld shared; of these still shared after 5 ms %ld, after 50 ms %ld of spinning\n", ep, shared, still5, still50); for (int i = 0; i < 4; i++) printf("one sleeps %4d us: %ld tries, better %ld, all apart %ld\n", X[i], tries[i], better[i], good[i]); printf("all apart after n tries:"); for (int i = 1; i < 13; i++) printf(" %ld", slept_until[i]); printf("\n");
}
