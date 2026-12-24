// Quantizes the drafter: draft_prep DRAFT.safetensors OUT.mcq [BITS] [COMMON.bin]   COMMON: int32 ids of the words it may guess, the most used ones
#include "gptq.h"
#include "model.h"
int main(int c, char ** v) {
    Weights w; int fd = open(v[1], O_RDONLY); struct stat st; fstat(fd, &st); auto * p = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0); uint64_t n; memcpy(&n, p, 8); w.parse(std::string((const char *) p + 8, n), p + 8 + n); const int bits = c > 3 ? atoi(v[3]) : 4; FILE * o = fopen(v[2], "wb");
    auto add = [&](const std::string & name, std::vector<std::string> parts, int cols, Order order) {
        std::vector<float> W; for (auto & x : parts) { const uint16_t * b = w.bf16(x); const size_t k = w.get(x).bytes / 2, at = W.size(); W.resize(at + k); for (size_t i = 0; i < k; i++) W[at + i] = bf16_to_float(b[i]); }
        QMat q; q.rows = W.size() / cols; q.cols = cols; q.order = order; q.bits.assign(cols / G, bits); q.levels[bits] = fit_levels(W.data(), q.rows, cols, bits, false); std::vector<float> I((size_t) cols * cols, 0.f); for (int i = 0; i < cols; i++) I[(size_t) i * cols + i] = 1; const double e = gptq(W.data(), I.data(), q, nullptr); q.write(o, name); printf("%s %dx%d error %.4f\n", name.c_str(), q.rows, cols, e); fflush(stdout); };
    add("draft.fc", {"fc.weight"}, 5 * D, BY_ROWS);
    for (int l = 0; l < 5; l++) { const std::string s = "layers." + std::to_string(l) + ".", d = "draft" + std::to_string(l) + ".", a = s + "self_attn.", m = s + "mlp."; add(d + "q", {a + "q_proj.weight"}, D, BY_ROWS); add(d + "kv", {a + "k_proj.weight", a + "v_proj.weight"}, D, BY_ROWS); add(d + "o", {a + "o_proj.weight"}, QD, BY_COLS); add(d + "in", {m + "gate_proj.weight", m + "up_proj.weight"}, D, BY_ROWS); add(d + "down", {m + "down_proj.weight"}, DENSE_H, BY_COLS); }
    if (c > 4) { QMat q; FILE * f = fopen(v[4], "rb"); fseeko(f, 0, SEEK_END); q.data.resize(ftello(f)); rewind(f); if (fread(q.data.data(), 1, q.data.size(), f) != q.data.size()) return 1; fclose(f); q.write(o, "draft.common"); }
    fclose(o);
}
