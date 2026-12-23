// Builds the rough output layer: head WEIGHTS_DIR HIDDEN_STATES OUT_FILE [MEGABYTES]
// Rotates the state so that the directions that matter most for the scores come first, and gives them more bits.
#include "forward.h"
#include "gptq.h"
int main(int c, char ** v) {
    Weights w(v[1]); FILE * f = fopen(v[2], "rb"); fseeko(f, 0, SEEK_END); const int n = ftello(f) / 4 / D; rewind(f); Buf h((size_t) n * D); if (fread(h.data(), 4, h.size(), f) != h.size()) return 1; fclose(f); const double budget = (c > 4 ? atof(v[4]) : 46) * 1e6;
    const uint16_t * b = w.bf16("lm_head.weight"); Buf W((size_t) VOCAB * D); std::vector<double> mean(D, 0);
    #pragma omp parallel for
    for (size_t i = 0; i < W.size(); i++) W[i] = bf16_to_float(b[i]);
    for (int i = 0; i < VOCAB; i++) for (int j = 0; j < D; j++) mean[j] += W[(size_t) i * D + j] / VOCAB;
    #pragma omp parallel for
    for (int i = 0; i < VOCAB; i++) for (int j = 0; j < D; j++) W[(size_t) i * D + j] -= mean[j];
    // Directions: eigenvectors of S^T C S would mix both sides. Here: eigenvectors of the state's covariance, in units where every word score counts the same.
    Buf C((size_t) D * D, 0.f), V((size_t) D * D, 0.f); cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, D, n, 1.f / n, h.data(), D, 0, C.data(), D); cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, D, VOCAB, 1.f / VOCAB, W.data(), D, 0, V.data(), D); (void) V;
    std::vector<float> ev(D); if (LAPACKE_ssyevd(LAPACK_ROW_MAJOR, 'V', 'U', D, C.data(), D, ev.data())) return 1;   // columns of C are directions
    Buf R((size_t) VOCAB * D); cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, VOCAB, D, D, 1, W.data(), D, C.data(), D, 0, R.data(), D); Buf().swap(W);
    std::vector<double> col(D, 0), imp(D); for (int i = 0; i < VOCAB; i++) for (int j = 0; j < D; j++) col[j] += (double) R[(size_t) i * D + j] * R[(size_t) i * D + j] / VOCAB;
    std::vector<int> order(D); for (int j = 0; j < D; j++) { order[j] = j; imp[j] = std::max(ev[j], 0.f) * col[j]; } std::sort(order.begin(), order.end(), [&](int a, int b) { return imp[a] > imp[b]; });
    // Bits per group of 32 directions: always spend where the error falls most per byte
    const double left[7] = {1, 1, 0.105, 0.03, 0.0085, 0.0024, 0.0007}; std::vector<double> gi(D / G, 0); double total = 0; for (int j = 0; j < D; j++) { gi[j / G] += imp[order[j]]; total += imp[order[j]]; } std::vector<int> bits(D / G, 0); double used = 0; const double per = VOCAB * (double) G / 8;
    while (true) { int best = -1, to = 0; double gain = 0; for (int g = 0; g < D / G; g++) for (int t = std::max(2, bits[g] + 1); t <= 6; t++) { const double cost = per * (t + 0.25 - (bits[g] ? bits[g] + 0.25 : 0)), r = gi[g] * (left[bits[g]] - left[t]) / cost; if (r > gain && used + cost <= budget) { gain = r; best = g; to = t; } } if (best < 0) break; used += per * (to + 0.25 - (bits[best] ? bits[best] + 0.25 : 0)); bits[best] = to; }
    for (int g = 1; g < D / G; g++) bits[g] = std::min(bits[g], bits[g - 1]);
    int dims = 0; while (dims < D && bits[dims / G]) dims += G; double lost = 0; for (int g = 0; g < D / G; g++) lost += gi[g] * left[bits[g]]; printf("%d directions, %.1f MB, expected error of the scores %.4f of their variance %.3f\n", dims, used / 1e6, lost / total, total); for (int g = 0; g < dims / G; g++) printf("%d", bits[g]); puts("");
    QMat q; q.rows = VOCAB; q.cols = dims; q.order = BY_ROWS; Buf X((size_t) VOCAB * dims), Q; q.bits.assign(bits.begin(), bits.begin() + dims / G);
    #pragma omp parallel for
    for (int i = 0; i < VOCAB; i++) for (int j = 0; j < dims; j++) X[(size_t) i * dims + j] = R[(size_t) i * D + order[j]];
    for (int b = 2; b <= 6; b++) { int a = 0, z = 0; for (int g = 0; g < dims / G; g++) { if (bits[g] == b) { if (!z) a = g; z = g + 1; } } if (!z) continue; Buf S((size_t) (VOCAB / 8) * (z - a) * G); for (int i = 0; i < VOCAB / 8; i++) memcpy(&S[(size_t) i * (z - a) * G], &X[(size_t) i * 8 * dims + a * G], (z - a) * G * 4ul); q.levels[b] = fit_levels(S.data(), VOCAB / 8, (z - a) * G, b, false); q.levels[b].bits = b; }
    Buf Id((size_t) dims * dims, 0.f); for (int i = 0; i < dims; i++) Id[(size_t) i * dims + i] = 1; Q.resize(X.size()); printf("error of the weights %.4f\n", gptq(X.data(), Id.data(), q, Q.data()));
    std::vector<float> spread(D + 1, 0); for (int j = 0; j < dims; j++) { double s = 0; for (int i = 0; i < VOCAB; i++) { const double e = X[(size_t) i * dims + j] - Q[(size_t) i * dims + j]; s += e * e; } spread[j] = s / VOCAB; }
    double rv = 0, re = 1e-30; for (int j = dims; j < D; j++) { rv += imp[order[j]]; re += std::max(ev[order[j]], 0.f); } spread[dims] = rv / re;
    FILE * o = fopen(v[3], "wb"); q.write(o, "rough_head"); QMat t; t.rows = dims; t.cols = D; t.bits.assign(D / G, 0); t.data.resize((size_t) dims * D * 2 + D * 4 + (D + 1) * 4); auto * u = (uint16_t *) t.data.data();
    for (int j = 0; j < dims; j++) for (int i = 0; i < D; i += 16) { float r[16]; for (int k = 0; k < 16; k++) r[k] = C[(size_t) (i + k) * D + order[j]]; _mm256_storeu_si256((__m256i *) (u + (size_t) j * D + i), (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(r))); }
    float * m = (float *) (u + (size_t) dims * D); for (int i = 0; i < D; i++) m[i] = mean[i]; memcpy(m + D, spread.data(), (D + 1) * 4); t.write(o, "rough_turn"); fclose(o);
}
