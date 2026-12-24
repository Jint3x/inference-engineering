// states MODEL SMALL TOKENS FROM N LAYER,LAYER OUT: expert inputs of N words (texts of 1024 words), and the expert weights of these layers
#include "engine.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 1024 + 64); auto tok = read_tokens(v[3]); const int from = atoi(v[4]), n = atoi(v[5]); std::vector<int> ls; for (const char * s = v[6]; s; ) { ls.push_back(atoi(s)); s = strchr(s, ','); if (s) s++; } std::vector<FILE *> f; for (int l : ls) f.push_back(fopen((std::string(v[7]) + "." + std::to_string(l) + ".x").c_str(), "wb"));
    std::vector<float> w((size_t) 28 * n * 160); e.gate_dump = w.data(); e.gate_n = n; e.see = [&](int l, int M, const float * x) { for (size_t i = 0; i < ls.size(); i++) if (ls[i] == l) fwrite(x, 4, (size_t) M * D, f[i]); };
    for (int i = 0; i + 128 <= n; i += 128) { e.gate_at = i; e.forward(&tok[from + i], 128, i % 1024); } for (size_t i = 0; i < ls.size(); i++) { fclose(f[i]); FILE * g = fopen((std::string(v[7]) + "." + std::to_string(ls[i]) + ".w").c_str(), "wb"); fwrite(&w[(size_t) ls[i] * n * 160], 4, (size_t) n * 160, g); fclose(g); }
}
