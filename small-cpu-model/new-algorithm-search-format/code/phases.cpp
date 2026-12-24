#include "reader.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) { Engine e(v[1], "-", 4, 8192); auto tok = read_tokens(v[2]); const int start = 2000; Reader rd(e); for (int i = 0; i < start; i += Reader::MOST) rd.forward(&tok[i], std::min<int>(Reader::MOST, start - i), i);
    const char * n[] = {"norm, input rounding", "layer 0", "router + wait", "choosing experts", "shared expert", "expert pieces", "waiting at the end", "adding up"};
    for (int M : {8, 4}) { memset(PH, 0, sizeof PH); PHN[0] = PHN[1] = 0; int at = start; const int R = 40; double tot = 0; for (int r = 0; r < R; r++) { at = start + (at - start + 37) % 400; const double a = tick_now(); e.forward(&tok[at], M, at); tot += tick_now() - a; }
        printf("%d words: %.1f ms, %.1f experts per layer\n", M, 1e3 * tot / R, (double) PHN[0] / PHN[1]); for (int i = 0; i < 8; i++) { printf("  %-22s", n[i]); for (int t = 0; t < 4; t++) printf(" %6.2f", 1e3 * PH[t][i] / R); puts(" ms"); } printf("  pieces of 209 KB      "); for (int t = 0; t < 4; t++) printf(" %6.0f", PH[t][8] / R); puts(""); } }
