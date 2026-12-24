// spar MODEL WEIGHTS TOKENS OUT : log weight of every block of 32 old positions, per head, for single words
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 16384); Reader r(e); auto tok = read_tokens(v[3]); int at = 0; FILE * o = fopen(v[4], "wb");
    for (int n : {4096, 12288}) { for (; at < n; at += Reader::MOST) r.forward(&tok[at], Reader::MOST, at); grab_w = grab_all;
        for (int k = 0; k < 12; k++) { memset(grab_all, 0, sizeof grab_all); e.forward(&tok[at + k], 1, at + k); const int32_t b = (at + k + 1 + 31) / 32; fwrite(&b, 4, 1, o); for (int l = 0; l < 28; l++) fwrite(grab_all[l], 4, (size_t) b * 32, o); } grab_w = nullptr; }
    fclose(o); puts("ok");
}
