// hid MODEL WEIGHTS TOKENS SEQ PIECES OUT : final states of the prompt reader, FP16
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) { const int L = atoi(v[4]), ch = atoi(v[5]); Engine e(v[1], v[2], 4, L + 256); Reader r(e); auto tok = read_tokens(v[3]); FILE * f = fopen(v[6], "wb"); std::vector<uint16_t> h((size_t) Reader::MOST * D);
    for (int s = 0; s < ch; s++) for (int i = 0; i < L; i += Reader::MOST) { const int m = std::min<int>(Reader::MOST, L - i); r.forward(&tok[(size_t) s * L + i], m, i); for (size_t k = 0; k < (size_t) m * D; k += 16) _mm256_storeu_si256((__m256i *) &h[k], _mm512_cvtps_ph(_mm512_loadu_ps(r.xn + k), 0)); fwrite(h.data(), 2, (size_t) m * D, f); } fclose(f); }
