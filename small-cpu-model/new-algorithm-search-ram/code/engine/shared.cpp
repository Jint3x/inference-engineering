// shared MODEL SMALL DRAFT SECONDS WORDS WAIT_MS PROMPTS DRAFT.safetensors: real answers after a wait, with the repair on and off in turns. Only waits that end on a shared core
// (with ALL=1: every wait)
// are followed by an answer, and every 40th other one for comparison, so that a minute holds enough cases.
#include "generate.h"
#include <map>
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { return Generator::now(); }
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Draft d(e, v[3], v[8]); Generator g(e, &d); const bool all = getenv("ALL"); const double secs = atof(v[4]); const int words = atoi(v[5]), ms = atoi(v[6]); FILE * f = fopen(v[7], "rb"); fseek(f, 0, SEEK_END); std::vector<int32_t> file(ftell(f) / 4); rewind(f); if (!f || fread(file.data(), 4, file.size(), f) != file.size()) return 1;
    std::vector<std::vector<int32_t>> ps; { const int32_t * p = file.data() + 1; for (int q = 0; q < file[0]; q++) { const int n = *p++; if (n < 400) ps.emplace_back(p, p + n); p += n; } } printf("%zu short prompts\n", ps.size());
    struct R { std::vector<double> read, write; double n = 0, passes = 0; } r[2][2]; Unshare look; look.on = true; std::vector<double> each[2]; long waits = 0, shared = 0, k[2] = {}; auto answer = [&](int i) { g.have.clear(); g.read(ps[i % ps.size()]); Sampler s; g.write(words, s, [&](int32_t) { return true; }); }; answer(0); for (int i = 0; i < 20; i++) look.test(e.pool);
    const double end = now() + secs; while (now() < end) { usleep(ms * 1000); waits++; const bool was = look.test(e.pool); shared += was; if (!all && !was && waits % 40) continue; const long c = all ? k[0]++ : k[was]++; g.apart.on = c & 1; g.apart.bad = false; answer(c / 2); R & q = r[was][c & 1]; q.read.push_back(g.stats.read_s); q.write.push_back(g.stats.answer_s); q.n += g.stats.answer; q.passes += g.stats.passes; each[c & 1].push_back(g.stats.read_s + g.stats.answer_s); }
    printf("%ld waits of %d ms, %ld ended on a shared core (%.1f %%)\n", waits, ms, shared, 100. * shared / waits); for (int s = 0; s < 2; s++) for (int m = 0; m < 2; m++) { R & q = r[s][m]; if (q.read.empty()) continue; double a = 0, b = 0; for (double x : q.read) a += x; for (double x : q.write) b += x; const double n = q.read.size(), w = b / n; double sd = 0; for (double x : q.write) sd += (x - w) * (x - w);
        printf("%s, %s: %3.0f answers, reading %.0f ms, writing %.0f +- %.0f ms, %.1f tokens/s, %.1f ms per pass\n", s ? "started shared" : "started apart ", m ? "repair " : "nothing", n, 1e3 * a / n, 1e3 * w, 1e3 * std::sqrt(sd / std::max(1., n - 1) / n), q.n / b, 1e3 * b / q.passes); }
    for (int m = 0; m < 2; m++) { double a = 0; for (double x : each[m]) a += x; const double n = each[m].size(), w = a / n; double sd = 0; for (double x : each[m]) sd += (x - w) * (x - w); printf("all answers, %s: %.0f, reading and writing %.0f +- %.0f ms\n", m ? "repair " : "nothing", n, 1e3 * w, 1e3 * std::sqrt(sd / (n - 1) / n)); }
    { const size_t n = std::min(each[0].size(), each[1].size()); double a = 0, b = 0; for (size_t i = 0; i < n; i++) a += each[0][i] - each[1][i]; a /= n; for (size_t i = 0; i < n; i++) b += std::pow(each[0][i] - each[1][i] - a, 2); printf("same prompt, nothing minus repair: %.0f +- %.0f ms (%zu pairs)\n", 1e3 * a, 1e3 * std::sqrt(b / (n - 1) / n), n); }
    printf("tests %ld, found %ld, naps %ld, solved %ld\n", g.apart.tests, g.apart.found, g.apart.naps, g.apart.solved);
}
