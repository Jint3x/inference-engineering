// phases MODEL SMALL TOKENS START ROUNDS: where the time of a pass goes, by phase, mean of the 4 threads, in ms
#include "engine.h"
#include <chrono>
#include <numeric>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int, char ** v) { if (getenv("TAPE")) sscanf(getenv("TAPE"), "%d,%d,%d,%d", &TAPE, &TAPE_MOST, &TAPE_NEAR, &TAPE_IDLE);
    Engine e(v[1], v[2], 4, 8192); auto tok = read_tokens(v[3]); const int start = atoi(v[4]), R = atoi(v[5]); for (int i = 0; i < start + 500; i += 64) e.forward(&tok[i], 64, i); const uint64_t c0 = __rdtsc(); const double t0 = now(); while (now() - t0 < 0.05); const double f = (__rdtsc() - c0) / 0.05 / 1e3; int at = start;
    const char * name[] = {"waiting", "inputs", "kv", "query", "store kv", "look back", "merge", "out", "reduce", "router", "choose+lists+plan", "shared", "experts"};
    struct Set { const char * n; std::function<void()> f; }; std::vector<Set> sets = SETS;
    for (int M : {1, 2, 4, 8}) { const int S = sets.size(); std::vector<std::vector<double>> all(S), pt(S, std::vector<double>(17)), ph_(S, std::vector<double>(16)); std::vector<std::vector<long>> pn(S, std::vector<long>(17));
        for (int r = 0; r < R; r++) for (int s = 0; s < S; s++) { memset(PH, 0, sizeof PH); memset(PN, 0, sizeof PN); memset(PT, 0, sizeof PT); sets[s].f(); at = start + (at - start + 37) % 400; const double a = now(); e.forward(&tok[at], M, at); all[s].push_back(now() - a); for (int k = 0; k < 16; k++) for (int t = 0; t < 4; t++) ph_[s][k] += PH[t][k] / 4; for (int k = 0; k < 17; k++) pt[s][k] += PT[k], pn[s][k] += PN[k]; }
        for (int s = 0; s < S; s++) { std::vector<double> q; for (int r = 0; r < R; r++) q.push_back(all[s][r] / all[0][r]); std::sort(q.begin(), q.end()); std::sort(all[s].begin(), all[s].end()); printf("%d words, %-22s: pass %5.1f ms (ratio %.3f);", M, sets[s].n, all[s][R / 2] * 1e3, q[R / 2]); for (int k : {0, 3, 5, 7, 11, 12}) printf(" %s %.1f", name[k], ph_[s][k] / R / f); printf(" | us per piece:"); for (int n = 1; n < 17; n++) if (pn[s][n] > 200) printf(" %d: %.1f", n, pt[s][n] / pn[s][n] / f * 1e3); printf("\n"); } fflush(stdout); }
}
