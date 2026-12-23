// park MODEL WEIGHTS PROMPTS N_NEW DRAFT.mcq DRAFT.safetensors A B: two conversations that take turns, with and without parking
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
int main(int, char ** v) {
    Engine e(v[1], v[2], 4, 8192); Draft d(e, v[5], v[6]); auto file = read_tokens(v[3]); std::vector<int32_t> p[2]; const int nn = atoi(v[4]); std::vector<int32_t> out[2][8];
    for (int i = 0; i < 2; i++) { const int32_t * q = file.data() + 1; for (int k = atoi(v[7 + i]); k > 0; k--) q += *q + 1; p[i].assign(q + 1, q + 1 + *q); if (getenv("CUT")) p[i].resize(std::min<size_t>(p[i].size(), atoi(getenv("CUT")))); }
    for (int parking = 0; parking < 2; parking++) { Generator g(e, &d); g.room = parking ? (size_t) 1 << 30 : 0; std::vector<int32_t> talk[2] = {p[0], p[1]};
        for (int turn = 0; turn < 6; turn++) { const int w = turn % 2; if (!g.read(talk[w])) return 1; Sampler s; std::vector<int32_t> a; g.write(nn, s, [&](int32_t t) { a.push_back(t); return true; }); out[parking][turn] = a; talk[w].insert(talk[w].end(), a.begin(), a.end()); talk[w].insert(talk[w].end(), p[1 - w].begin(), p[1 - w].begin() + 30);
            printf("parking %d, turn %d, conversation %c: %d words of prompt, %d known already, read in %.2f s, %zu parked (%.0f MB)%s\n", parking, turn, 'A' + w, g.stats.prompt, g.stats.reused, g.stats.read_s, g.parked.size(), g.parked_bytes / 1e6, parking ? out[0][turn] == a ? ", same answer" : ", OTHER answer" : ""); fflush(stdout); } }
}
