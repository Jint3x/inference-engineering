// How many bits per weight are needed for the noise of plain 4 bits, if the depth follows the activation?
#include "engine.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static const double DR[8] = {1, .3634, .1175, .03454, .009497, .002499, .000642, .00016};   // noise of the best fixed-rate quantizers of a normal value
// fewest average bits so that sum a*DR[b] <= sum a*DR[4]; unit: values that share one depth; returns bits. groups get the mean importance
static double need(const float * v, int n, int unit, int lo, int hi, bool sorted = false) {
    std::vector<double> a(n / unit, 0); double all = 0; for (int i = 0; i < n; i++) { a[i / unit] += (double) v[i] * v[i]; all += (double) v[i] * v[i]; } if (all <= 0) return 0;
    const double target = all * DR[4]; double x0 = -40, x1 = 40, bits = 0;
    for (int it = 0; it < 40; it++) { const double lam = std::exp2((x0 + x1) / 2) * all / n; double d = 0; bits = 0; for (double q : a) { int bb = lo; double best = 1e300; for (int b = lo; b <= hi; b++) { const double c = q * DR[b] + lam * b * unit; if (c < best) best = c, bb = b; } d += q * DR[bb]; bits += bb; } if (d > target) x1 = (x0 + x1) / 2; else x0 = (x0 + x1) / 2; }
    return bits / a.size();
}
int main(int c, char ** v) {
    Engine e(v[1], v[2], 1, 4096); auto t = read_tokens(v[3]); const int from = atoi(v[4]), n = atoi(v[5]); const int F[] = {1, 2, 4, 8, 16};
    double sx[5] = {}, su[5] = {}, sd[5] = {}, sx15[5] = {}, sd15[5] = {}, su15[5] = {}; long nx = 0, ne = 0; std::vector<float> S(EH), P(EH), Z; std::vector<float> all; int have = 0; std::vector<double> xs(D);
    double neg = 0; long negn = 0; bool on = false;
    e.hook = [&](const Mlp & m, int s, const float * sil, const float * h, float w) { if (!on || m.n != EH / G) return; for (int i = 0; i < 32; i++) S[s * 32 + i] = sil[i], P[s * 32 + i] = h[i], neg += sil[i] <= 0, negn++; if (++have == EH / G) { have = 0; for (int k = 0; k < 5; k++) su[k] += need(S.data(), EH, F[k], 0, 7), sd[k] += need(P.data(), EH, F[k], 0, 7), su15[k] += need(S.data(), EH, F[k], 1, 6), sd15[k] += need(P.data(), EH, F[k], 1, 6);  ne++; } };
    for (int i = 0; i < from; i += 128) e.forward(&t[i], std::min(128, from - i), i);
    for (int i = 0; i < n; i++) { on = true; e.forward(&t[from + i], 1, from + i); on = false; for (int k = 0; k < 5; k++) sx[k] += need(e.hidden, D, F[k], 0, 7), sx15[k] += need(e.hidden, D, F[k], 1, 6); nx++; }
    printf("experts seen %ld, gate below zero %.2f\n", ne, neg / negn);
    for (int k = 0; k < 5; k++) printf("unit %2d: last state (as input) %.2f [1..6: %.2f]   up rows by silu(g) %.2f [%.2f]   down columns by product %.2f [%.2f]\n", F[k], sx[k] / nx, sx15[k] / nx, su[k] / ne, su15[k] / ne, sd[k] / ne, sd15[k] / ne);
}
