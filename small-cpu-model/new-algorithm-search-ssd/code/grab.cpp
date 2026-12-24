// grab MODEL SMALL OUTDIR FILE:SEQ:COUNT...: inputs of attention (kind 0) and of the experts (kind 1) as half floats, for four places
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Reader r(e); const int place[4][2] = {{1, 3}, {1, 14}, {1, 24}, {0, 14}};
    for (int k = 4; k < c; k++) {
        std::string a = v[k]; const size_t p2 = a.rfind(':'), p1 = a.rfind(':', p2 - 1); const std::string f = a.substr(0, p1); const int L = atoi(a.substr(p1 + 1).c_str()), n = atoi(a.substr(p2 + 1).c_str());
        auto t = read_tokens(f.c_str()); std::vector<std::vector<uint16_t>> o(4, std::vector<uint16_t>((size_t) n * L * D)); size_t at = 0;
        grab = [&](int kind, int l, int m, const float * x) { for (int q = 0; q < 4; q++) if (place[q][0] == kind && place[q][1] == l) for (int i = 0; i < D; i += 16) _mm256_storeu_si256((__m256i *) &o[q][(at + m) * D + i], _mm512_cvtps_ph(_mm512_loadu_ps(x + i), 0)); };
        for (int s = 0; s < n; s++) for (int i = 0; i < L; i += Reader::MOST) { at = (size_t) s * L + i; r.forward(&t[at], std::min<int>(Reader::MOST, L - i), i); }
        std::string b = f.substr(f.rfind('/') + 1); for (int q = 0; q < 4; q++) { FILE * g = fopen((std::string(v[3]) + "/" + b + "." + std::to_string(q)).c_str(), "wb"); fwrite(o[q].data(), 2, o[q].size(), g); fclose(g); } printf("%s done\n", f.c_str()); fflush(stdout);
    }
}
