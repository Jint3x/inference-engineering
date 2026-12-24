// rp MODEL WEIGHTS PROMPTS N_NEW DRAFT DRAFT.safetensors OUT ONLY : greedy answers, then a fresh draft at every place of them.
// OUT: per answer int32 prompt number, prompt length, answer length, then the answer's words, then per place 7 guesses, 7 confidences, 7 chances of the best word. OUT.h: per place the big model's final state for the word before, and the drafter's final states for 4 words, FP16
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Draft d(e, v[5], v[6]); Generator g(e, &d); auto file = read_tokens(v[3]); const int nn = atoi(v[4]); FILE * o = fopen(v[7], "ab"); FILE * oh = fopen((std::string(v[7]) + ".h").c_str(), "ab"); std::vector<uint16_t> hf((size_t) 5 * D); auto half = [&](const float * a, uint16_t * b) { for (int i = 0; i < D; i += 16) _mm256_storeu_si256((__m256i *) (b + i), _mm512_cvtps_ph(_mm512_loadu_ps(a + i), 0)); }; const std::string only = "," + std::string(v[8]) + ","; const int32_t * p = file.data() + 1;
    for (int q = 0; q < file[0]; q++) { const int np = *p++; std::vector<int32_t> t(p, p + np); p += np; if (only.find("," + std::to_string(q) + ",") == std::string::npos) continue; g.have.clear(); if (!g.read(t)) continue;
        Sampler s; g.write(nn, s, [&](int32_t w) { t.push_back(w); return w != 1 && w != 130073; }); const int n = t.size(); std::vector<float> tap((size_t) n * Engine::TAPS * D), fin((size_t) n * D); for (int i = 0; i < n; i += Reader::MOST) { const int m = std::min<int>(Reader::MOST, n - i); g.fast->forward(&t[i], m, i, &tap[(size_t) i * Engine::TAPS * D]); memcpy(&fin[(size_t) i * D], g.fast->xn, (size_t) m * D * 4); }
        for (int i = np - 1; i < n; i += 1) d.feed(1, i, i, tap.data()); const int32_t head[3] = {q, np, n - np}; fwrite(head, 4, 3, o); fwrite(&t[np], 4, n - np, o);
        for (int i = np; i < n; i++) { int w[8]; float su[8]; d.guess(t[i], i, 7, w, su); fwrite(w, 4, 7, o); fwrite(su, 4, 7, o); fwrite(d.prob, 4, 7, o); half(&fin[(size_t) (i - 1) * D], &hf[0]); for (int k = 0; k < 4; k++) half(e.hidden + (size_t) k * D, &hf[(size_t) (k + 1) * D]); fwrite(hf.data(), 2, hf.size(), oh); d.feed(1, i, i, tap.data()); }
        fflush(o); fflush(oh); printf("%d: %d words, %.1f/s\n", q, n - np, g.stats.answer / g.stats.answer_s); fflush(stdout); }
}
