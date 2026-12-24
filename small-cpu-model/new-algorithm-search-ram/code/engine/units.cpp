// Gate and up values of every hidden unit used by N consecutive words in some layers
#include "engine.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 4096); auto tok = read_tokens(v[3]); const int from = atoi(v[4]), ctx = 1024, n = 64; for (int i = 0; i < ctx; i += 64) e.forward(&tok[from + i], 64, i);
    units.on = true; e.forward(&tok[from + ctx], n, ctx); auto wr = [&](const char * x, const void * p, size_t b) { FILE * f = fopen((std::string(v[5]) + x).c_str(), "wb"); fwrite(p, 1, b, f); fclose(f); };
    wr(".key", units.key.data(), units.key.size() * 4); wr(".w", units.w.data(), units.w.size() * 4); wr(".g", units.g.data(), units.g.size() * 4); wr(".h", units.h.data(), units.h.size() * 4); printf("%zu\n", units.w.size());
}
