#include "../src/reader.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int, char ** v) { Engine e(v[1], v[2], 4, 8192); auto tok = read_tokens(v[3]); const int start = atoi(v[5]); Reader rd(e); double a = now(); for (int i = 0; i < start; i += Reader::MOST) rd.forward(&tok[i], std::min<int>(Reader::MOST, start - i), i); printf("reading %.0f/s | ", start / (now() - a));
  int at = start; std::vector<double> ms[17]; for (int r = 0; r < atoi(v[4]); r++) for (int M : {1, 3, 5, 8}) { at = start + (at - start + 37) % 400; e.timer[0] = 0; e.forward(&tok[at], M, at); ms[M].push_back(1e3 * e.timer[0]); }
  for (int M : {1, 3, 5, 8}) { std::sort(ms[M].begin(), ms[M].end()); printf("%d words: attention %.1f ms | ", M, ms[M][ms[M].size() / 2]); } puts(""); }
