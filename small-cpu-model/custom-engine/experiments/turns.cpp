// turns MODEL WEIGHTS TOKENS ROUNDS [START]: the same passes with different settings, one after the other in one program.
// Prints the median time and the median ratio to the first setting in the same round.
#include "../src/reader.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
struct Setting { const char * name; int tape, ways, most, near, idle; };
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 8192); auto tok = read_tokens(v[3]); const int rounds = atoi(v[4]), start = c > 5 ? atoi(v[5]) : 0; Reader rd(e); for (int i = 0; i < start; i += Reader::MOST) rd.forward(&tok[i], std::min<int>(Reader::MOST, start - i), i);
    const std::vector<Setting> S = {{"no tape", 0, 4, 256, 2048, 2048}, {"tape", 1, 1, 256, 2048, 2048}, {"tape 512, 8192", 1, 1, 512, 2048, 8192}, {"no tape again", 0, 4, 256, 2048, 2048}}; std::vector<float> z((size_t) 24 * VOCAB); e.margin = 10;
    for (int M : {1, 2, 5}) { std::vector<std::vector<double>> ms(S.size()), ra(S.size()); int at = start;
        for (int r = 0; r < rounds; r++) { at = start + (at - start + 37) % 400; std::vector<double> x(S.size());
            for (size_t k = 0; k < S.size(); k++) { const size_t i = (k + r) % S.size(); TAPE = S[i].tape; TAPE_MOST = S[i].most; TAPE_NEAR = S[i].near; TAPE_IDLE = S[i].idle; WAYS_ROWS = WAYS_COLS = S[i].ways;  const double a = now(); e.forward(&tok[at], M, at); e.logits(e.hidden, M, z.data()); x[i] = 1e3 * (now() - a); ms[i].push_back(x[i]); }
            for (size_t i = 0; i < S.size(); i++) ra[i].push_back(x[i] / x[0]); }
        printf("%2d words:", M); for (size_t i = 0; i < S.size(); i++) { std::sort(ms[i].begin(), ms[i].end()); std::sort(ra[i].begin(), ra[i].end()); printf("  %s %.1f (%.3f)", S[i].name, ms[i][rounds / 2], ra[i][rounds / 2]); } puts(""); fflush(stdout); }
}
