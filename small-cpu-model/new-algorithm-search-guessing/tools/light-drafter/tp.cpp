// tp MODEL WEIGHTS REC PROMPTS OUT SKIP TAKE : the big model's tapped states (BF16) for the answers recorded by rq (REC), prompt and answer. OUT: per answer int32 n_prompt, n, words, then n x TAPS x D BF16
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Generator g(e, nullptr); auto file = read_tokens(v[4]); std::vector<std::vector<int32_t>> P; { const int32_t * p = file.data() + 1; for (int q = 0; q < file[0]; q++) { const int n = *p++; P.emplace_back(p, p + n); p += n; } }
    FILE * r = fopen(v[3], "rb"), * o = fopen(v[5], "wb"); int32_t h[3]; const int skip = atoi(v[6]), take = atoi(v[7]);
    for (int a = 0; a < skip + take && fread(h, 4, 3, r) == 3; a++) { std::vector<int32_t> t = P[h[0]], w(h[2]); if (fread(w.data(), 4, h[2], r) != (size_t) h[2]) break; fseeko(r, (off_t) h[2] * 84, SEEK_CUR); if (a < skip) continue;
        t.insert(t.end(), w.begin(), w.end()); const int n = t.size(); std::vector<float> tap((size_t) n * Engine::TAPS * D); for (int i = 0; i < n; i += Reader::MOST) g.fast->forward(&t[i], std::min<int>(Reader::MOST, n - i), i, &tap[(size_t) i * Engine::TAPS * D]);
        const int32_t k[2] = {h[1], n}; fwrite(k, 4, 2, o); fwrite(t.data(), 4, n, o); std::vector<uint16_t> b(tap.size()); for (size_t i = 0; i < tap.size(); i += 16) _mm256_storeu_si256((__m256i *) (b.data() + i), pack_bf16(_mm512_loadu_ps(tap.data() + i))); fwrite(b.data(), 2, b.size(), o); printf("%d ", n); fflush(stdout); }
    fclose(o);
}
