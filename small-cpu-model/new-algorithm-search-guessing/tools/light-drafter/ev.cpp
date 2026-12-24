// ev MODEL WEIGHTS DRAFT.mcq DRAFT.safetensors TAP OUT : a fresh draft at every place of the answers in TAP. OUT as rq.dat (prompt number -1)
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int c, char ** v) {
    Engine e(v[1], v[2], 4, 4096); Draft d(e, v[3], v[4]); FILE * f = fopen(v[5], "rb"), * o = fopen(v[6], "wb"); int32_t h[2]; long first = 0, all = 0, places = 0; double tg = 0;
    const uint8_t * flush = getenv("FLUSH") ? (uint8_t *) big_alloc((size_t) 160 << 20) : nullptr; if (flush) memset((void *) flush, 1, (size_t) 160 << 20); const long limit = getenv("LIMIT") ? atol(getenv("LIMIT")) : 1 << 30;
    std::vector<std::pair<int, int>> sets; if (const char * z = getenv("SETS")) { int a, b, n; while (sscanf(z, "%d,%d%n", &a, &b, &n) == 2) { sets.push_back({a, b}); z += n; if (*z == ' ') z++; } } std::vector<std::vector<double>> took(sets.size());
    while (places < limit && fread(h, 4, 2, f) == 2) { const int np = h[0], n = h[1]; std::vector<int32_t> t(n); std::vector<uint16_t> b((size_t) n * Engine::TAPS * D); if (fread(t.data(), 4, n, f) != (size_t) n || fread(b.data(), 2, b.size(), f) != b.size()) return 1;
        std::vector<float> tap(b.size()); for (size_t i = 0; i < b.size(); i += 16) _mm512_storeu_ps(&tap[i], _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) &b[i])), 16)));
        d.hear(t.data(), n); for (int i = 0; i < np; i += 8) d.feed(std::min(8, np - i), i, i, tap.data());
        const int32_t k[3] = {-1, np, n - np}; fwrite(k, 4, 3, o); fwrite(&t[np], 4, n - np, o);
        for (int i = np; i < n; i++) { int w[8]; float su[8]; if (flush) e.pool.run([&](int t) { __m512i z = _mm512_setzero_si512(); const size_t n = (size_t) 160 << 20; for (size_t k = n * t / 4; k < n * (t + 1) / 4; k += 64) z = _mm512_xor_si512(z, _mm512_load_si512(flush + k)); if (t == 0) d.lh[0] += _mm512_reduce_add_epi64(z) & 1; }); if (places >= limit) break; if (!sets.empty()) ; const double t0 = Draft::now(); d.guess(t[i], i, 7, w, su); tg += Draft::now() - t0; if (!sets.empty()) took[places % sets.size()].push_back(Draft::now() - t0); fwrite(w, 4, 7, o); fwrite(su, 4, 7, o); fwrite(su, 4, 7, o); if (i + 8 < n) { int r = 0; while (r < 7 && w[r] == t[i + 1 + r]) r++; first += r > 0; all += r; places++; } d.feed(1, i, i, tap.data()); } }
    for (size_t i = 0; i < sets.size(); i++) { std::sort(took[i].begin(), took[i].end()); printf("%d,%d: %.2f  ", sets[i].first, sets[i].second, 1e3 * took[i][took[i].size() / 2]); } puts("");
    printf("%s: %ld places, first guess right %.4f, right in a row %.3f, %.2f ms per draft, %.0f MB\n", v[3], places, (double) first / places, (double) all / places, 1e3 * tg / places, d.bytes / 1e6);
}
