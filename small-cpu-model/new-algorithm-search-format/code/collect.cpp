// collect HF TOKENS SEQ N LAYERS(comma) OUTDIR : inputs of chosen layers, expert activations and router weights of the original model
#include "../eng/forward.h"
#include <set>
int main(int c, char ** v) {
    Weights w(v[1]); auto tok = read_tokens(v[2]); const int L = atoi(v[3]), n = atoi(v[4]); tok.resize(n); std::set<int> want; for (char * s = strtok(v[5], ","); s; s = strtok(nullptr, ",")) want.insert(atoi(s));
    Forward f{w, L, {}, false}; Buf x; f.embed(tok, x); const std::string dir = v[6]; FILE * fe = nullptr;
    auto save = [&](const std::string & k, const void * p, size_t b) { FILE * o = fopen((dir + "/" + k).c_str(), "wb"); fwrite(p, 1, b, o); fclose(o); };
    f.hooks.ffn_in = [&](int l, const float * xn, int m, const std::vector<std::vector<int>> & rows, const std::vector<std::vector<float>> & weight) { if (!want.count(l)) return; save("x" + std::to_string(l), xn, (size_t) m * D * 4);
        std::vector<float> a((size_t) m * EXPERTS, 0.f); for (int e = 0; e < EXPERTS; e++) for (size_t i = 0; i < rows[e].size(); i++) a[(size_t) rows[e][i] * EXPERTS + e] = weight[e][i]; save("r" + std::to_string(l), a.data(), a.size() * 4); };
    f.hooks.attn_in = [&](int l, const float * xn, int m) { if (want.count(l)) save("a" + std::to_string(l), xn, (size_t) m * D * 4); };
    f.hooks.expert = [&](int l, int e, const float *, const float * h, int m) { if (!want.count(l)) return; if (!fe || e == -1) { if (fe) fclose(fe); fe = fopen((dir + "/h" + std::to_string(l)).c_str(), "wb"); } fwrite(h, 4, (size_t) m * EH, fe); };   // shared first, then experts in order, rows of the tokens that chose them
    const int last = *want.rbegin(); for (int l = 0; l <= last; l++) { double t = omp_get_wtime(); f.layer(l, x); fprintf(stderr, "%d %.1f ", l, omp_get_wtime() - t); } if (fe) fclose(fe);
}
