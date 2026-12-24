// Runs the original BF16 model over chunks of tokens. Writes the final hidden states and, if asked, the
// log-probabilities in the format that llama-perplexity --kl-divergence reads.
// ref WEIGHTS_DIR TOKENS SEQ_LEN HIDDEN_OUT [KLD_BASE_OUT]
#include "forward.h"
int main(int c, char ** v) {
    Weights w(v[1]); auto tok = read_tokens(v[2]); const int L = atoi(v[3]); tok.resize(tok.size() / L * L); const int n = tok.size();
    Forward f{w, L, {}, true}; Buf x; f.embed(tok, x);
    FILE * rt = getenv("ROUTES") ? fopen(getenv("ROUTES"), "wb") : nullptr;   // per layer from 1 on: tokens x 160 floats, the weight of each expert
    if (rt) f.hooks.ffn_in = [&](int, const float *, int m, const std::vector<std::vector<int>> & rows, const std::vector<std::vector<float>> & weight) { std::vector<float> a((size_t) m * EXPERTS, 0.f); for (int e = 0; e < EXPERTS; e++) for (size_t i = 0; i < rows[e].size(); i++) a[(size_t) rows[e][i] * EXPERTS + e] = weight[e][i]; fwrite(a.data(), 4, a.size(), rt); };
    for (int l = 0; l < LAYERS; l++) { double t = omp_get_wtime(); f.layer(l, x); fprintf(stderr, "layer %d %.1f s\n", l, omp_get_wtime() - t); }
    if (rt) fclose(rt);
    f.final_norm(x);
    FILE * o = fopen(v[4], "wb"); fwrite(x.data(), 4, x.size(), o); fclose(o);
    FILE * k = c > 5 ? fopen(v[5], "wb") : nullptr;
    if (k) { uint32_t nc = L; int nv = VOCAB, ch = n / L; fwrite("_logits_", 1, 8, k); fwrite(&nc, 4, 1, k); fwrite(&nv, 4, 1, k); fwrite(&ch, 4, 1, k); fwrite(tok.data(), 4, n, k); }
    double nll = 0; long cnt = 0; const int first = L / 2, m = L - 1 - first; Buf z((size_t) m * VOCAB); std::vector<uint16_t> lp((size_t) m * (VOCAB + 4));
    for (int s = 0; s < n / L; s++) {
        f.logits(&x[((size_t) s * L + first) * D], m, z.data());
        #pragma omp parallel for reduction(+:nll)
        for (int i = 0; i < m; i++) {
            const float * a = &z[(size_t) i * VOCAB]; float mx = a[0], mn = a[0]; for (int j = 1; j < VOCAB; j++) { mx = std::max(mx, a[j]); mn = std::min(mn, a[j]); }
            mn = std::max(mn, mx - 16); double se = 0; for (int j = 0; j < VOCAB; j++) se += std::exp(a[j] - mx);
            const float ls = std::log(se), scale = (mx - mn) / 65535.f, lo = mn - mx - ls; uint16_t * d = &lp[(size_t) i * (VOCAB + 4)]; memcpy(d, &scale, 4); memcpy(d + 2, &lo, 4);
            for (int j = 0; j < VOCAB; j++) d[4 + j] = a[j] > mn ? (uint16_t) std::lrint((a[j] - mn) / scale) : 0;
            nll += mx + ls - a[tok[(size_t) s * L + first + i + 1]];
        }
        cnt += m; if (k) fwrite(lp.data(), 2, lp.size(), k);
        printf("[%d] ppl %.4f\n", s + 1, std::exp(nll / cnt)); fflush(stdout);
    }
    if (k) fclose(k);
}
