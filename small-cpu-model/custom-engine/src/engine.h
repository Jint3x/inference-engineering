// MiniCPM5-15B-A2.5B on 4 CPU cores. Every barrier-free stretch lets a thread read its weights in one direction.
#pragma once
#include "attend.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <sched.h>
#include <thread>

inline void * big_alloc(size_t n) {   // 2 MB pages
    const size_t two = 2u << 20; n = (n + two - 1) / two * two + two;
    char * p = (char *) mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    p = (char *) (((uintptr_t) p + two - 1) & ~(uintptr_t) (two - 1)); madvise(p, n - two, MADV_HUGEPAGE); return p;
}

struct Pool {
    int n; std::vector<std::thread> th; std::function<void(int)> job; std::atomic<uint64_t> gen{0}; std::atomic<bool> stop{false};
    alignas(64) std::atomic<int> left{0}; alignas(64) std::atomic<uint32_t> phase{0};
    explicit Pool(int n_) : n(n_) { left = n; pin(0); for (int t = 1; t < n; t++) th.emplace_back([this, t] { pin(t); uint64_t seen = 0; while (true) { int spins = 0; while (gen.load(std::memory_order_acquire) == seen) { if (++spins > 200000) std::this_thread::yield(); else _mm_pause(); } seen++; if (stop) return; job(t); barrier(); } }); }
    static void pin(int t) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(t, &s); sched_setaffinity(0, sizeof s, &s); }
    void run(std::function<void(int)> f) { job = std::move(f); gen.fetch_add(1, std::memory_order_release); job(0); barrier(); }
    void barrier() {
        const uint32_t p = phase.load(std::memory_order_relaxed);
        if (left.fetch_sub(1, std::memory_order_acq_rel) == 1) { left.store(n, std::memory_order_relaxed); phase.store(p + 1, std::memory_order_release); }
        else { Tape & tp = tape; while (phase.load(std::memory_order_acquire) == p) { tp.idle(4); _mm_pause(); } }
    }
    ~Pool() { stop = true; gen.fetch_add(1); for (auto & t : th) t.join(); }
};

// Work split among threads: everyone starts with an equal stretch and takes it from the front. Who is done early helps the thread
// with the most left, from the back. The cores are not equally fast, because their other halves may work for someone else.
struct Shares {
    struct alignas(64) One { std::atomic<uint64_t> v{0}; }; One of[64];
    void give(int t, int T, int total) { of[t].v.store((uint64_t) (total * t / T) << 32 | (uint32_t) (total * (t + 1) / T), std::memory_order_release); }   // before a barrier that everyone passes
    bool take(int t, int T, int chunk, int & from, int & to) {
        uint64_t v = of[t].v.load(std::memory_order_relaxed);
        while (true) { const int a = v >> 32, b = (uint32_t) v; if (a >= b) break; const int n = std::min(b, a + chunk); if (of[t].v.compare_exchange_weak(v, (uint64_t) n << 32 | (uint32_t) b, std::memory_order_acq_rel)) { from = a; to = n; return true; } }
        while (true) { int most = 0, who = -1; uint64_t w = 0; for (int k = 0; k < T; k++) { const uint64_t u = of[k].v.load(std::memory_order_relaxed); const int left = (int) (uint32_t) u - (int) (u >> 32); if (left > most) { most = left; who = k; w = u; } }
            if (who < 0) return false; const int a = w >> 32, b = (uint32_t) w, n = std::max(a, b - chunk); if (of[who].v.compare_exchange_strong(w, (uint64_t) a << 32 | (uint32_t) n, std::memory_order_acq_rel)) { from = n; to = b; return true; } }
    }
};

struct Mat { int bits = 4; float base = 1; __m512i lut; size_t block = 0; const uint8_t * data = nullptr; };   // blocks one after another
struct Segment { int bits, from, to; __m512i lut; };   // column groups from..to-1
// Output layer in two steps: a rough score for every word from the first `dims` directions of a rotated state, then exact
// scores for the best words. `centre` is the mean row, which changes all scores equally and is left out.
struct Rough { int dims = 0; float base = 1; size_t block = 0; const uint8_t * data = nullptr; std::vector<Segment> seg; const uint16_t * turn = nullptr; const float * centre = nullptr, * spread = nullptr; };
struct Mlp { Mat gate_up, down; const uint8_t * slices = nullptr; size_t slice = 0; int n = 0; };                // slice = 32 hidden units: 2 gate, 2 up strips, 1 down group
struct Layer { Mat kv, q_gate, out; Mlp shared; std::vector<Mlp> experts; const float * norm1, * norm2; const uint16_t * router; const float * bias; };

constexpr int MAX_BATCH = 128;
// Which stored width each part uses: "attn,kv,out,exp,down,shared,dense,head"
struct Widths { int b[8] = {4, 4, 4, 4, 4, 4, 4, 4}; Widths() {} explicit Widths(const char * s) { for (int i = 0; i < 8 && s; i++) { b[i] = atoi(s); s = strchr(s, ','); if (s) s++; } } };

struct Engine {
    Pool pool; const int T; std::vector<Layer> layers; Mat head; Rough rough; const uint16_t * exact = nullptr; int exact_words = 4096; const float * final_norm; struct { const uint16_t * p = nullptr; const uint16_t * data() const { return p; } } embed; int max_ctx;
    // Keys: per layer and key head, blocks of 16 positions, 4 groups of 32 dims, 8 vectors [16 positions][4 dims] as unsigned bytes. Values: 128 bytes per position.
    Store store;   // used instead of the four below if the CPU has AMX
    uint8_t * keys = nullptr; float * key_scale; int8_t * vals; float * val_scale; size_t bytes_per_token = 0;
    // Work buffers
    float * x, * qg, * kvb, * z, * route; XQ<D> * xq; std::vector<XQ<D> *> own; std::vector<float *> acc; std::vector<Partial *> part; float * hidden;
    std::vector<double> timer = std::vector<double>(8, 0); std::atomic<int> next{0};
    long used_experts = 0; Shares share_q, share_o, share_f; bool help = true;   // help: threads take over work from slower ones
    bool take(Shares & s, int t, int chunk, int & a, int & b) { if (help) return s.take(t, T, chunk, a, b); const uint64_t v = s.of[t].v.load(std::memory_order_relaxed); a = v >> 32; b = (uint32_t) v; if (a >= b) return false; s.of[t].v.store((uint64_t) b << 32 | (uint32_t) b, std::memory_order_relaxed); return true; }
    struct Task { int e; int n; const int * tok; const float * w; }; std::vector<Task> tasks; std::vector<int> tok_lists; std::vector<float> w_lists;

    int n_layers = LAYERS;   // fewer only for tests on unfinished files
    // For a drafter: states after some layers, one row of TAPS x D per token of the last batch, and extra layers in the key-value store
    static constexpr int TAPS = 5, EXTRA = 5; int taps[TAPS] = {1, 7, 13, 19, 25}; float * tapped = nullptr;
    uint8_t * arena = nullptr; size_t used = 0; uint8_t * place(size_t n) { uint8_t * p = arena + used; used += (n + 4095) / 4096 * 4096 + 4096; return p; }
    static Mat mat(const QMat & m) { Mat r; r.bits = m.bits[0]; r.base = m.base; r.lut = Table(m.levels[r.bits]).lut; r.block = m.block_bytes(0); if (plain(m.levels[r.bits])) r.bits = PAIRS; return r; }
    void pairs(const Mat & m, uint8_t * p, int blocks, size_t scales) { if (m.bits == PAIRS) pool.run([&](int t) { for (int b = blocks * t / T; b < blocks * (t + 1) / T; b++) for (size_t i = scales; i < m.block; i += 256) to_pairs(p + m.block * b + i); }); }
    Mat keep(const QMat & q) { Mat m = mat(q); uint8_t * p = place(q.data.size()); memcpy(p, q.data.data(), q.data.size()); m.data = p; pairs(m, p, q.blocks(), q.scale_bytes()); return m; }
    Mat duo(Mat m, const QMat & q) { if (m.bits == PAIRS) { const int n = q.blocks() / 2; pool.run([&](int t) { for (int b = n * t / T; b < n * (t + 1) / T; b++) to_duo(const_cast<uint8_t *>(m.data) + 2 * m.block * b, m.block, q.scale_bytes()); }); m.bits = DUO; } return m; }   // for matrices that strips_mul reads
    Mlp keep_mlp(const QMat & in, const QMat & q) {   // cuts both matrices into slices of 32 hidden units
        Mlp m; m.gate_up = mat(in); m.down = mat(q); const int H = q.cols; m.n = H / G; m.slice = 4 * m.gate_up.block + m.down.block; uint8_t * p = place(m.slice * m.n); m.slices = p; const size_t gb = m.gate_up.block;
        pool.run([&](int t) { for (int s = m.n * t / T; s < m.n * (t + 1) / T; s++) { uint8_t * o = p + m.slice * s; const auto fix = [](const Mat & a, uint8_t * b, size_t scales) { if (a.bits == PAIRS) for (size_t i = scales; i < a.block; i += 256) to_pairs(b + i); };
            for (int k = 0; k < 4; k++, o += gb) { memcpy(o, in.data.data() + gb * ((k < 2 ? 0 : H / 16) + 2 * s + k % 2), gb); fix(m.gate_up, o, in.scale_bytes()); if (m.gate_up.bits == PAIRS && k % 2) to_duo(o - gb, gb, in.scale_bytes()); } memcpy(o, q.data.data() + m.down.block * s, m.down.block); fix(m.down, o, q.scale_bytes()); } });
        if (m.gate_up.bits == PAIRS) m.gate_up.bits = DUO; return m;
    }

    Engine(const char * path, const std::string & weights_dir, int threads, int ctx, const Widths & widths = {}) : pool(threads), T(threads), max_ctx((ctx + Store::ROUND - 1) / Store::ROUND * Store::ROUND) { load(path, weights_dir, widths); buffers(); }

    void load(const char * path, const std::string & dir, const Widths & widths) {
        if (const size_t n = strlen(path); n > 6 && !strcmp(path + n - 6, ".ready")) { load_ready(path); count_bytes(); return; }
        Weights w(dir); layers.resize(LAYERS); auto keepf = [](const uint16_t * b, size_t n) { float * f = (float *) aligned_alloc(64, (n * 4 + 63) / 64 * 64); for (size_t i = 0; i < n; i++) f[i] = bf16_to_float(b[i]); return f; };
        for (int l = 0; l < LAYERS; l++) {
            layers[l].norm1 = keepf(w.bf16(Weights::layer(l, "input_layernorm.weight")), D); layers[l].norm2 = keepf(w.bf16(Weights::layer(l, "post_attention_layernorm.weight")), D);
            if (l) { layers[l].experts.resize(EXPERTS); auto * r = (uint16_t *) aligned_alloc(64, (size_t) EXPERTS * D * 2); memcpy(r, w.bf16(Weights::layer(l, "mlp.gate.weight")), (size_t) EXPERTS * D * 2); layers[l].router = r;
                auto * b = (float *) aligned_alloc(64, EXPERTS * 4); memcpy(b, w.get(Weights::layer(l, "mlp.gate.e_score_correction_bias")).data, EXPERTS * 4); layers[l].bias = b; }
        }
        final_norm = keepf(w.bf16("model.norm.weight"), D); { size_t n = (size_t) VOCAB * D * 2; auto * p = (uint16_t *) big_alloc(n); memcpy(p, w.bf16("lm_head.weight"), n); exact = p; } const uint16_t * e = w.bf16("model.embed_tokens.weight"); { const size_t n = (size_t) VOCAB * D * 2; auto * p = (uint16_t *) big_alloc(n); memcpy(p, e, n); embed.p = p; }
        std::vector<std::string> files; for (const char * s = path; s; ) { const char * c = strchr(s, ','); files.push_back(c ? std::string(s, c) : std::string(s)); s = c ? c + 1 : nullptr; }   // "a.mcq,b.mcq": the later file wins
        size_t size = 0; for (auto & p : files) { struct stat st; if (stat(p.c_str(), &st)) { perror(p.c_str()); exit(1); } size += st.st_size; }   // address space only, pages are taken when written
        arena = (uint8_t *) big_alloc(size + ((size_t) 4 << 30)); used = 0;
        QMat q, in; std::string name;
        auto ends = [](const std::string & a, const char * b) { const size_t n = strlen(b); return a.size() >= n && a.compare(a.size() - n, n, b) == 0; };
        for (auto & file : files) { FILE * f = fopen(file.c_str(), "rb"); while (q.read_header(f, name)) {
            const size_t cut = name.find('@'); const int width = cut == std::string::npos ? 0 : atoi(name.c_str() + cut + 1); name = name.substr(0, cut);
            const std::string kind = name.substr(name.find('.') + 1); const int l = name[0] == 'l' ? atoi(name.c_str() + 5) : -1; const bool expert = kind.compare(0, 6, "expert") == 0;
            const int part = name == "head" ? 7 : kind == "q_gate" ? 0 : kind == "k_v" ? 1 : kind == "o" ? 2 : expert ? (ends(kind, ".in") ? 3 : 4) : kind.compare(0, 6, "shared") == 0 ? 5 : 6;
            if (width && width != widths.b[part]) { q.skip_data(f); continue; }
            if (!q.read_data(f)) { fprintf(stderr, "file ends in %s\n", name.c_str()); break; }
            auto whole = [&] { return keep(q); };
            if (name == "rough_head") {
                rough.dims = q.cols; rough.base = q.base; rough.block = q.block_bytes(0); uint8_t * p = place(q.data.size()); memcpy(p, q.data.data(), q.data.size()); rough.data = p;
                for (int g = 0; g < q.groups(); g++) if (rough.seg.empty() || rough.seg.back().bits != q.bits[g]) rough.seg.push_back({q.bits[g], g, g + 1, Table(q.levels[q.bits[g]]).lut}); else rough.seg.back().to++;
                continue;
            }
            if (name == "rough_turn") {   // raw: directions x 2048 BF16, then the mean row and the missing variance per direction as floats
                uint8_t * p = place(q.data.size()); memcpy(p, q.data.data(), q.data.size()); rough.turn = (const uint16_t *) p; rough.centre = (const float *) (p + (size_t) q.rows * D * 2); rough.spread = rough.centre + D; continue;
            }
            if (name == "head") head = whole(); else if (kind == "q_gate") layers[l].q_gate = duo(whole(), q); else if (kind == "k_v") layers[l].kv = duo(whole(), q); else if (kind == "o") layers[l].out = whole();
            else if (ends(kind, ".in")) in = q;
            else {
                Mlp m = keep_mlp(in, q);
                if (expert) { layers[l].experts[atoi(kind.c_str() + 6)] = m; } else layers[l].shared = m;
            }
        }
        fclose(f); } bytes_per_token = 0; count_bytes();
    }
    // A ready file holds the weights the way they lie in memory, so loading is only reading: many big direct reads at once, no copy, no
    // work for the cores. Layout: head (4 KB), index, weights (from a multiple of 4 KB on), exact output rows, embeddings.
    // When the layout changes (to_duo, slices, Mat, Mlp), raise the number in magic. The sizes catch most changes that forget it.
    struct ReadyHead { char magic[8] = {'M', 'C', '5', 'R', 'D', 'Y', '0', '2'}; uint32_t sizes[6] = {sizeof(Mat), sizeof(Mlp), sizeof(Layer), PAIRS, DUO, G}; uint64_t index = 0, used = 0; };
    static constexpr size_t WORDS_BYTES = (size_t) VOCAB * D * 2;
    template <class Io> void index(Io & io) {   // the same walk writes and reads the index
        io.plain(head); io.at(head.data); int n = rough.seg.size(); io.plain(rough.dims); io.plain(rough.base); io.plain(rough.block); io.at(rough.data); io.plain(n); rough.seg.resize(n); for (auto & s : rough.seg) io.plain(s); io.at(rough.turn); io.at(rough.centre); io.at(rough.spread);
        io.floats(final_norm, D); layers.resize(LAYERS);
        for (int l = 0; l < LAYERS; l++) { Layer & L = layers[l]; for (Mat * m : {&L.kv, &L.q_gate, &L.out}) { io.plain(*m); io.at(m->data); } io.floats(L.norm1, D); io.floats(L.norm2, D); L.experts.resize(l ? EXPERTS : 0); io.plain(L.shared); io.at(L.shared.slices); for (auto & e : L.experts) { io.plain(e); io.at(e.slices); } if (l) { io.floats(L.router, (size_t) EXPERTS * D); io.floats(L.bias, EXPERTS); } }
    }
    struct Out { std::vector<char> b; const uint8_t * base; template <class X> void plain(X & x) { b.insert(b.end(), (char *) &x, (char *) &x + sizeof(X)); } template <class X> void at(X *& p) { uint64_t o = p ? (const uint8_t *) p - base : ~0ull; plain(o); } template <class X> void floats(X *& p, size_t n) { b.insert(b.end(), (char *) p, (char *) (p + n)); } };
    struct In { const char * b; const uint8_t * base; template <class X> void plain(X & x) { memcpy((void *) &x, b, sizeof(X)); b += sizeof(X); } template <class X> void at(X *& p) { uint64_t o; plain(o); p = o == ~0ull ? nullptr : (X *) (base + o); } template <class X> void floats(X *& p, size_t n) { void * a = aligned_alloc(64, (n * sizeof(X) + 63) / 64 * 64); memcpy(a, b, n * sizeof(X)); p = (X *) a; b += n * sizeof(X); } };
    void save_ready(const char * path) {
        Out o{{}, arena}; index(o); ReadyHead h; h.index = o.b.size(); h.used = used; FILE * f = fopen(path, "wb"); if (!f) { perror(path); exit(1); } std::vector<char> pad(4096); memcpy(pad.data(), &h, sizeof h);
        bool ok = fwrite(pad.data(), 4096, 1, f); o.b.resize((o.b.size() + 4095) / 4096 * 4096); ok &= fwrite(o.b.data(), o.b.size(), 1, f) && fwrite(arena, used, 1, f) && fwrite(exact, WORDS_BYTES, 1, f) && fwrite(embed.p, WORDS_BYTES, 1, f); if (fclose(f) || !ok) { fprintf(stderr, "%s: not written completely\n", path); exit(1); }
    }
    void load_ready(const char * path) {
        const int direct = open(path, O_RDONLY | O_DIRECT), f = direct >= 0 ? direct : open(path, O_RDONLY); if (f < 0) { perror(path); exit(1); } const auto bad = [&] { fprintf(stderr, "%s: cannot be read\n", path); exit(1); };
        const auto whole = [&](void * to, size_t n, size_t at) { while (n) { const ssize_t k = pread(f, to, n, at); if (k <= 0) return false; to = (char *) to + k; n -= k; at += k; } return true; };
        char * first = (char *) aligned_alloc(4096, 4096); if (!whole(first, 4096, 0)) bad(); const ReadyHead h = *(ReadyHead *) first, mine; if (memcmp(&h, &mine, offsetof(ReadyHead, index))) { fprintf(stderr, "%s: written by another version of the engine, write it again with bench ... save\n", path); exit(1); }
        const size_t in = (h.index + 4095) / 4096 * 4096, start = 4096 + in, total = h.used + 2 * WORDS_BYTES; struct stat st; if (fstat(f, &st) || (size_t) st.st_size != start + total) bad();
        char * idx = (char *) aligned_alloc(4096, in); arena = (uint8_t *) big_alloc(total + ((size_t) 4 << 30));   // address space only behind the weights, the drafter goes there
        std::atomic<size_t> next{0}; std::atomic<bool> ok{true}; const size_t B = 4u << 20; const int readers = getenv("READERS") ? atoi(getenv("READERS")) : 16;
        std::vector<std::thread> th; for (int t = 0; t < readers; t++) th.emplace_back([&] { for (size_t i; (i = next.fetch_add(B)) < total; ) if (!whole(arena + i, std::min(B, total - i), start + i)) ok = false; });
        if (!whole(idx, in, 4096)) ok = false; for (auto & x : th) x.join(); if (!ok) bad(); close(f); In i{idx, arena}; index(i); exact = (const uint16_t *) (arena + h.used); used = (total + 4095) / 4096 * 4096; embed.p = exact + (size_t) VOCAB * D; free(idx); free(first);
    }
    void count_bytes() {   // read for one token: everything, but 16 experts per layer
        bytes_per_token = (size_t) (LAYERS - 1) * EXPERTS * D * 2 + (rough.dims ? rough.block * (VOCAB / 16) + (size_t) rough.dims * D * 2 : head.block * (VOCAB / 16));
        for (int l = 0; l < LAYERS; l++) { const Layer & L = layers[l]; bytes_per_token += L.kv.block * 32 + L.q_gate.block * 512 + L.out.block * (QD / G) + L.shared.slice * L.shared.n; if (l) bytes_per_token += L.experts[0].slice * L.experts[0].n * TOPK; }
    }
    void buffers() {
        const size_t B = MAX_BATCH; const size_t blocks = max_ctx / 16; auto fl = [](size_t n) { return (float *) big_alloc(n * 4); };
        if (amx_bf16_ready() && !getenv("NO_AMX")) store.allocate(LAYERS + EXTRA, max_ctx, big_alloc);
        else { keys = (uint8_t *) big_alloc((size_t) (LAYERS + EXTRA) * KVH * blocks * 2048); key_scale = fl((size_t) (LAYERS + EXTRA) * KVH * blocks * 64); vals = (int8_t *) big_alloc((size_t) (LAYERS + EXTRA) * KVH * max_ctx * HD); val_scale = fl((size_t) (LAYERS + EXTRA) * KVH * max_ctx * 4); }
        x = fl(B * D); qg = fl(B * 2 * QD); kvb = fl(B * 2 * KD); z = fl(B * QD); route = fl(B * EXPERTS); hidden = fl(B * D); tapped = fl(B * TAPS * D); xq = (XQ<D> *) big_alloc(B * sizeof(XQ<D>));
        for (int t = 0; t < T; t++) { own.push_back((XQ<D> *) big_alloc(sizeof(XQ<D>))); acc.push_back(fl(B * D)); part.push_back((Partial *) big_alloc(B * sizeof(Partial))); }
    }

    static void norm(const float * a, const float * g, float * o) {
        __m512 s = _mm512_setzero_ps(); for (int i = 0; i < D; i += 16) { const __m512 v = _mm512_load_ps(a + i); s = _mm512_fmadd_ps(v, v, s); }
        const __m512 r = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(s) / D + EPS)); for (int i = 0; i < D; i += 16) _mm512_store_ps(o + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(a + i), r), _mm512_load_ps(g + i)));
    }
    // Normalized and quantized inputs of all M tokens. One token: every thread makes its own copy, which saves a barrier.
    void inputs(int t, int M, const float * g, const XQ<D> ** px, float * keep) {
        alignas(64) float n[D];
        if (M == 1) { norm(x, g, keep ? keep : n); quantize<D>(keep ? keep : n, *own[t]); px[0] = own[t]; return; }
        for (int m = M * t / T; m < M * (t + 1) / T; m++) { float * o = keep ? keep + (size_t) m * D : n; norm(x + (size_t) m * D, g, o); quantize<D>(o, xq[m]); }
        for (int m = 0; m < M; m++) px[m] = &xq[m]; pool.barrier();
    }
    static void rope(float * v, int pos) {
        static const std::vector<double> freq = [] { std::vector<double> f(HD / 2); for (int i = 0; i < HD / 2; i++) f[i] = std::pow(ROPE_THETA, -2.0 * i / HD); return f; }();
        struct Turn { int pos = -1; alignas(64) float c[HD / 2], s[HD / 2]; }; static thread_local Turn known[16]; Turn & k = known[pos % 16];   // the words of a pass take turns, so the last 16 positions are kept
        if (k.pos != pos) { k.pos = pos; for (int i = 0; i < HD / 2; i++) { k.c[i] = std::cos(pos * freq[i]); k.s[i] = std::sin(pos * freq[i]); } } const float * c = k.c, * s = k.s;
        for (int i = 0; i < HD / 2; i += 16) { const __m512 a = _mm512_loadu_ps(v + i), b = _mm512_loadu_ps(v + i + 64), C = _mm512_load_ps(c + i), S = _mm512_load_ps(s + i); _mm512_storeu_ps(v + i, _mm512_fmsub_ps(a, C, _mm512_mul_ps(b, S))); _mm512_storeu_ps(v + i + 64, _mm512_fmadd_ps(b, C, _mm512_mul_ps(a, S))); }
    }
    void store_kv(int l, int pos, float * kv) {   // kv: 256 key values, then 256 values
        if (store.K) { for (int h = 0; h < KVH; h++) { rope(kv + h * HD, pos); store.put(l, h, pos, kv + h * HD, kv + KD + h * HD); } return; }
        for (int h = 0; h < KVH; h++) {
            rope(kv + h * HD, pos); const size_t at = (size_t) (l * KVH + h) * max_ctx + pos; uint8_t * kb = keys + (at / 16) * 2048; float * ks = key_scale + (at / 16) * 64;
            for (int g = 0; g < 4; g++) {
                alignas(64) int8_t q[32]; float s; int32_t off; quantize_group(kv + h * HD + g * G, 1, q, s, off); ks[g * 16 + pos % 16] = s;
                for (int i = 0; i < 32; i++) kb[g * 512 + (i / 4) * 64 + (pos % 16) * 4 + i % 4] = (uint8_t) (q[i] + 128);
                quantize_group(kv + KD + h * HD + g * G, 1, q, s, off); val_scale[at * 4 + g] = s; memcpy(vals + at * HD + g * G, q, 32);
            }
        }
    }
    // Keys and values of the first n positions, all layers and the drafter's: copied out to `to`, or back in. Returns the bytes.
    size_t move_kv(int n, uint8_t * to, bool in) {
        const int whole = std::min(max_ctx, (n + 31) / 32 * 32); size_t at = 0; std::vector<std::array<uint8_t *, 3>> parts;   // where in the store, where outside, bytes
        auto add = [&](void * p, size_t bytes) { parts.push_back({(uint8_t *) p, to + at, (uint8_t *) bytes}); at += bytes; };
        for (int k = 0; k < (LAYERS + EXTRA) * KVH; k++) { const size_t first = (size_t) k * max_ctx;
            if (store.K) { add(store.K + first * HD, (size_t) whole * HD * 2); add(store.V + first * HD, (size_t) whole * HD * 2); }
            else { add(keys + first * HD, (size_t) whole * HD); add(key_scale + first * 4, (size_t) whole * 16); add(vals + first * HD, (size_t) whole * HD); add(val_scale + first * 4, (size_t) whole * 16); } }
        if (to) { std::atomic<size_t> i{0}; pool.run([&](int) { for (size_t k; (k = i.fetch_add(1)) < parts.size();) { auto & p = parts[k]; if (in) memcpy(p[0], p[1], (size_t) p[2]); else memcpy(p[1], p[0], (size_t) p[2]); } }); }
        return at;
    }
    // Attention of the 16 query heads of key head h over positions from..to-1 (from is a multiple of 16), without normalizing
    void look_back(int l, int h, const float * query, int from, int to, Partial & P) {
        constexpr int Q = HEADS / KVH; const int n = to - from; float * const mx = P.max + h * Q, * const sm = P.sum + h * Q;
        for (int i = 0; i < Q; i++) { mx[i] = -INFINITY; sm[i] = 0; memset(P.out[h * Q + i], 0, HD * 4); }
        if (n <= 0) return;
        static thread_local std::vector<float> sv; sv.resize((size_t) Q * ((n + 15) / 16 * 16 + 16)); float * S = (float *) (((uintptr_t) sv.data() + 63) & ~(uintptr_t) 63); const int row = (n + 15) / 16 * 16;
        XQ<HD> q[Q]; for (int i = 0; i < Q; i++) quantize<HD>(query + (size_t) (h * Q + i) * 2 * HD, q[i]);
        const size_t at = (size_t) (l * KVH + h) * max_ctx + from; const __m512 f = _mm512_set1_ps(1 / std::sqrt((float) HD)); __m512 vm[Q]; for (auto & v : vm) v = _mm512_set1_ps(-INFINITY);
        for (int b = 0; b < (n + 15) / 16; b++) {
            const uint8_t * kb = keys + (at / 16 + b) * 2048; const float * ks = key_scale + (at / 16 + b) * 64; const __mmask16 k = n - b * 16 >= 16 ? 0xffff : (1u << (n - b * 16)) - 1; __m512 a[Q]; for (auto & v : a) v = _mm512_setzero_ps();
            for (int g = 0; g < 4; g++) { __m512i w[8]; for (int i = 0; i < 8; i++) w[i] = _mm512_load_si512(kb + g * 512 + i * 64); const __m512 sc = _mm512_load_ps(ks + g * 16);
                for (int i = 0; i < Q; i++) a[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dot8(w, q[i].q + g * G), _mm512_set1_epi32(q[i].off[g]))), _mm512_mul_ps(sc, _mm512_set1_ps(q[i].scale[g])), a[i]); }
            for (int i = 0; i < Q; i++) { const __m512 v = _mm512_mask_mul_ps(_mm512_set1_ps(-INFINITY), k, a[i], f); _mm512_store_ps(S + (size_t) i * row + b * 16, v); vm[i] = _mm512_max_ps(vm[i], v); }
        }
        for (int i = 0; i < Q; i++) { mx[i] = _mm512_reduce_max_ps(vm[i]); const __m512 m = _mm512_set1_ps(mx[i]); __m512 s = _mm512_setzero_ps(); for (int b = 0; b < row; b += 16) { float * p = S + (size_t) i * row + b; const __m512 v = _mm512_load_ps(p), e = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(v, _mm512_set1_ps(-1e30f), _CMP_GT_OQ), exp_ps(_mm512_sub_ps(v, m))); _mm512_store_ps(p, e); s = _mm512_add_ps(s, e); } sm[i] = _mm512_reduce_add_ps(s); }
        constexpr int C = 32; alignas(64) float V[C][16];
        for (int b = 0; b < n; b += C) { const int e = std::min(C, n - b);
            for (int d = 0; d < HD; d += 16) {
                for (int j = 0; j < e; j++) _mm512_store_ps(V[j], _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (vals + (at + b + j) * HD + d)))), _mm512_set1_ps(val_scale[(at + b + j) * 4 + d / 32])));
                for (int i = 0; i < Q; i++) { __m512 a = _mm512_load_ps(P.out[h * Q + i] + d); const float * p = S + (size_t) i * row + b; for (int j = 0; j < e; j++) a = _mm512_fmadd_ps(_mm512_set1_ps(p[j]), _mm512_load_ps(V[j]), a); _mm512_store_ps(P.out[h * Q + i] + d, a); }
            } }
    }
    // Thread t's part of what words 0..M-1 (queries in qg) see of the first seen(m) positions. Words whose positions are split in the same way go together.
    template <class Seen> void look_together(int t, int l, int M, Seen seen) {
        const float * query[KVH][Store::TOGETHER]; int n[Store::TOGETHER]; Partial * P[Store::TOGETHER];
        for (int m = 0, k; m < M; m = k) {
            const int from = Store::bound(seen(m), t, T), to = Store::bound(seen(m), t + 1, T), whole = Store::bound(seen(m), T, T);
            for (k = m; k < M && k - m < Store::TOGETHER && Store::bound(seen(k), T, T) == whole; k++) { n[k - m] = seen(k); P[k - m] = &part[t][k]; for (int h = 0; h < KVH; h++) query[h][k - m] = qg + (size_t) k * 2 * QD + h * Store::Q * 2 * HD; }
            for (int h = 0; h < KVH; h++) store.look(l, h, k - m, query[h], 2 * HD, n, from, to, P);
        }
    }
    void reduce(int t, int M) {   // add every thread's result to the running state
        if (M == 1) { for (int i = D * t / T; i < D * (t + 1) / T; i += 16) { __m512 a = _mm512_load_ps(x + i); for (int k = 0; k < T; k++) a = _mm512_add_ps(a, _mm512_load_ps(acc[k] + i)); _mm512_store_ps(x + i, a); } return; }
        for (int m = M * t / T; m < M * (t + 1) / T; m++) for (int i = 0; i < D; i += 16) { const size_t o = (size_t) m * D + i; __m512 a = _mm512_load_ps(x + o); for (int k = 0; k < T; k++) a = _mm512_add_ps(a, _mm512_load_ps(acc[k] + o)); _mm512_store_ps(x + o, a); }
    }
    // What thread t reads for sure in layer l: keys and values, queries, attention output, its part of the shared expert, the router. attend.h fetches the stored words itself.
    struct alignas(64) Marks { uint32_t kv, q, out, shared, route, experts; }; Marks mark[2][64];
    void plan(int t, int l, int M, int pos) {
        if (tape.off || l > n_layers) return;
        if (l == n_layers) { plan_output(t); return; }
        const Layer & L = layers[l]; Marks & k = mark[l & 1][t]; const int s = 16 * t / T * 2, n = 16 * (t + 1) / T * 2 - s;
        k.kv = tape.push(L.kv.data + L.kv.block * s, L.kv.block * n); const int u0 = 2 * HEADS * t / T, u1 = 2 * HEADS * (t + 1) / T; k.q = tape.push(L.q_gate.data + L.q_gate.block * 8 * u0, L.q_gate.block * 8 * (u1 - u0));
        const int g0 = QD / G * t / T, g1 = QD / G * (t + 1) / T; k.out = tape.push(L.out.data + L.out.block * g0, L.out.block * (g1 - g0));
        if (l) { const int e = EXPERTS * t / T; k.route = tape.push(L.router + (size_t) e * D, (size_t) (EXPERTS * (t + 1) / T - e) * D * 2); }
        const int a = L.shared.n * t / T, b = L.shared.n * (t + 1) / T; k.shared = tape.push(L.shared.slices + L.shared.slice * a, L.shared.slice * (b - a));
    }
    struct alignas(64) OutputMarks { uint32_t turn, words; } out_mark[64];
    void plan_output(int t) { if (!rough.dims) return; const int a = rough.dims * t / T, b = rough.dims * (t + 1) / T, c = VOCAB / 16 * t / T, d = VOCAB / 16 * (t + 1) / T; out_mark[t].turn = tape.push(rough.turn + (size_t) a * D, (size_t) (b - a) * D * 2); out_mark[t].words = tape.push(rough.data + rough.block * c, rough.block * (d - c)); }
    void attention(int t, int l, int M, int pos) {
        const Layer & L = layers[l]; const Marks & mk = mark[l & 1][t]; const XQ<D> * px[MAX_BATCH]; float * py[MAX_BATCH]; inputs(t, M, L.norm1, px, nullptr);
        tape.here(mk.kv); { const int s = 16 * t / T * 2, n = 16 * (t + 1) / T * 2 - s; for (int m = 0; m < M; m++) py[m] = kvb + (size_t) m * 2 * KD + s * 16;
            #define F(b) strips_mul<b, D>(L.kv.data + L.kv.block * s, L.kv.block, n, L.kv.lut, L.kv.base, px, M, py)
            BY_BITS(L.kv.bits, F)
            #undef F
        }
        const int h0 = HEADS * t / T, h1 = HEADS * (t + 1) / T; tape.here(mk.q);
        for (int u0, u1; take(share_q, t, 1, u0, u1);) for (int u = u0; u < u1; u++) {   // half a head: 8 strips of the query, or of the gate
            for (int m = 0; m < M; m++) py[m] = qg + (size_t) m * 2 * QD + u * HD;
            #define F(b) strips_mul<b, D>(L.q_gate.data + L.q_gate.block * 8 * u, L.q_gate.block, 8, L.q_gate.lut, L.q_gate.base, px, M, py)
            BY_BITS(L.q_gate.bits, F)
            #undef F
            if (u % 2 == 0) for (int m = 0; m < M; m++) rope(qg + (size_t) m * 2 * QD + u * HD, pos + m);
        }
        pool.barrier();
        for (int m = M * t / T; m < M * (t + 1) / T; m++) store_kv(l, pos + m, kvb + (size_t) m * 2 * KD);
        pool.barrier();
        const bool split = store.K || M <= 8;   // few tokens: every thread takes a range of earlier positions. Many: every thread takes some tokens.
        if (split) {
            if (store.K) look_together(t, l, M, [&](int m) { return pos + m + 1; });
            else for (int m = 0; m < M; m++) { const int n = pos + m + 1, blocks = (n + 15) / 16, a = blocks * t / T * 16, b = std::min(n, blocks * (t + 1) / T * 16); for (int h = 0; h < KVH; h++) look_back(l, h, qg + (size_t) m * 2 * QD, a, b, part[t][m]); }
            pool.barrier();
        }
        if (split) for (int m = 0; m < M; m++) for (int h = h0; h < h1; h++) merge(m, h, qg + (size_t) m * 2 * QD + h * 2 * HD + HD);
        else {
            for (int m = t; m < M; m += T) { Partial & P = part[t][0]; for (int h = 0; h < KVH; h++) look_back(l, h, qg + (size_t) m * 2 * QD, 0, pos + m + 1, P); for (int h = 0; h < HEADS; h++) { float * o = z + (size_t) m * QD + h * HD; memcpy(o, P.out[h], HD * 4); finish(o, 1 / P.sum[h], qg + (size_t) m * 2 * QD + h * 2 * HD + HD); } }
            share_o.give(t, T, QD / G); pool.barrier();
        }
        float * a = acc[t]; memset(a, 0, (size_t) M * D * 4); for (int m = 0; m < M; m++) py[m] = a + (size_t) m * D;
        if (split) { share_o.give(t, T, QD / G); pool.barrier(); }   // heads are merged by now
        tape.here(mk.out); for (int g0, g1; take(share_o, t, 2, g0, g1);) project(L.out, g0, g1, M, py);
        pool.barrier(); reduce(t, M); pool.barrier();
    }
    static void finish(float * o, float scale, const float * gate) { const __m512 f = _mm512_set1_ps(scale); for (int i = 0; i < HD; i += 16) { __m512 v = _mm512_mul_ps(_mm512_load_ps(o + i), f); if (gate) v = _mm512_mul_ps(v, sigmoid_ps(_mm512_loadu_ps(gate + i))); _mm512_store_ps(o + i, v); } }
    void merge(int m, int h, const float * gate) {   // one head's result from the threads' ranges of positions
        float mx = -INFINITY; for (int k = 0; k < T; k++) mx = std::max(mx, part[k][m].max[h]); float * o = z + (size_t) m * QD + h * HD; memset(o, 0, HD * 4); float sum = 0;
        for (int k = 0; k < T; k++) { if (part[k][m].max[h] == -INFINITY) continue; const float f = std::exp(part[k][m].max[h] - mx); sum += f * part[k][m].sum[h]; for (int i = 0; i < HD; i += 16) _mm512_store_ps(o + i, _mm512_fmadd_ps(_mm512_set1_ps(f), _mm512_load_ps(part[k][m].out[h] + i), _mm512_load_ps(o + i))); }
        finish(o, 1 / sum, gate);
    }
    void project(const Mat & O, int g0, int g1, int M, float * const * py) {   // attention results z times column groups g0..g1-1
        alignas(64) int8_t gq[MAX_BATCH][32]; GroupX gx[MAX_BATCH];
        for (int g = g0; g < g1; g++) {
            for (int m = 0; m < M; m++) { quantize_group(z + (size_t) m * QD + g * G, 1, gq[m], gx[m].scale, gx[m].off); gx[m].q = gq[m]; }
            #define F(b) column_mul<b>(O.data + O.block * g, O.lut, O.base, D / 16, gx, M, py)
            BY_BITS(O.bits, F)
            #undef F
        }
    }
    // 32 hidden units of one expert (or of the shared or dense layer) for the tokens in the list
    void slice(const Mlp & e, int s, const XQ<D> * const * px, const float * w, int M, float * const * out) {
        const uint8_t * p = e.slices + e.slice * s; alignas(64) float h[MAX_BATCH][64]; float * py[MAX_BATCH];
        { for (int m = 0; m < M; m++) py[m] = h[m];
            #define F(b) strips_mul<b, D>(p, e.gate_up.block, 4, e.gate_up.lut, e.gate_up.base, px, M, py)
            BY_BITS(e.gate_up.bits, F)
            #undef F
        p += 4 * e.gate_up.block; }
        alignas(64) int8_t gq[MAX_BATCH][32]; GroupX gx[MAX_BATCH];
        for (int m = 0; m < M; m++) { for (int k = 0; k < 32; k += 16) { const __m512 g = _mm512_load_ps(h[m] + k); _mm512_store_ps(h[m] + k, _mm512_mul_ps(_mm512_mul_ps(g, sigmoid_ps(g)), _mm512_load_ps(h[m] + 32 + k))); } quantize_group(h[m], w ? w[m] : 1, gq[m], gx[m].scale, gx[m].off); gx[m].q = gq[m]; }
        #define F(b) column_mul<b>(p, e.down.lut, e.down.base, D / 16, gx, M, out)
        BY_BITS(e.down.bits, F)
        #undef F
    }
    template <int M> static inline void route_row(const uint16_t * r, const float * xn, float * out) {   // the words take turns, so that no sum has to wait for its last step
        __m512 a[M], b[M]; for (int m = 0; m < M; m++) a[m] = b[m] = _mm512_setzero_ps();
        for (int i = 0; i < D; i += 32) { const __m512 p = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *) (r + i))), 16)), q = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *) (r + i + 16))), 16));
            #pragma GCC unroll 8
            for (int m = 0; m < M; m++) { const float * v = xn + (size_t) m * D + i; a[m] = _mm512_fmadd_ps(p, _mm512_load_ps(v), a[m]); b[m] = _mm512_fmadd_ps(q, _mm512_load_ps(v + 16), b[m]); } }
        for (int m = 0; m < M; m++) out[(size_t) m * EXPERTS] = 1 / (1 + std::exp(-_mm512_reduce_add_ps(_mm512_add_ps(a[m], b[m]))));
    }
    void routes(int t, int l, int M, const float * xn) {
        const Layer & L = layers[l];
        for (int e = EXPERTS * t / T; e < EXPERTS * (t + 1) / T; e++) { const uint16_t * r = L.router + (size_t) e * D;
            tape.tick(D * 2 / 64);
            for (int m = 0; m < M; m += 8) {
                #define F(k) route_row<k>(r, xn + (size_t) m * D, route + (size_t) m * EXPERTS + e);
                BY_INPUTS(M - m, F)
                #undef F
            } }
    }
    float drop = 0;   // leaves out a token's weakest experts while their weights add up to less than this share
    int choose(const float * s, const float * bias, int * id, float * w) const {
        float p[EXPERTS], q[EXPERTS]; for (int e = 0; e < EXPERTS; e++) p[e] = q[e] = s[e] + bias[e];
        std::nth_element(q, q + TOPK - 1, q + EXPERTS, std::greater<float>()); const float limit = q[TOPK - 1]; int same = TOPK, all[TOPK], k = 0; for (int e = 0; e < EXPERTS; e++) same -= p[e] > limit;   // `same`: how many experts exactly at the limit still fit
        for (int e = 0; e < EXPERTS && k < TOPK; e++) if (p[e] > limit || (p[e] == limit && same-- > 0)) all[k++] = e;
        float sum = 0; for (int i = 0; i < TOPK; i++) sum += s[all[i]]; for (int i = 0; i < TOPK; i++) { id[i] = all[i]; w[i] = s[all[i]] / (sum + 1e-20f) * ROUTE_SCALE; }
        if (drop <= 0) return TOPK;
        int o[TOPK]; for (int i = 0; i < TOPK; i++) o[i] = i; std::sort(o, o + TOPK, [&](int a, int b) { return w[a] < w[b]; }); float gone = 0; k = 0; while (k < TOPK && (gone += w[o[k]]) < drop * ROUTE_SCALE) w[o[k++]] = 0;
        int n = 0; for (int i = 0; i < TOPK; i++) if (w[i] > 0) { id[n] = id[i]; w[n++] = w[i]; } return n;
    }
    void ffn(int t, int l, int M, int pos) {
        const Layer & L = layers[l]; const XQ<D> * px[MAX_BATCH]; float * py[MAX_BATCH]; alignas(64) static thread_local float mine[D]; float * xn = M == 1 ? mine : hidden; inputs(t, M, L.norm2, px, xn);
        float * a = acc[t]; memset(a, 0, (size_t) M * D * 4); for (int m = 0; m < M; m++) py[m] = a + (size_t) m * D;
        const Marks & mk = mark[l & 1][t]; auto shared = [&] { tape.here(mk.shared); for (int s = L.shared.n * t / T; s < L.shared.n * (t + 1) / T; s++) slice(L.shared, s, px, nullptr, M, py); };
        if (l == 0) { plan(t, l + 1, M, pos); shared(); }
        else {
            tape.here(mk.route); routes(t, l, M, xn); share_f.give(t, T, TOPK * (EH / G)); pool.barrier();
            if (M == 1) {
                int id[TOPK]; float w[TOPK]; const int n = choose(route, L.bias, id, w), per = EH / G; if (t == 0) used_experts += n;
                const uint32_t first = tape.tail; if (!tape.off) for (int i = TOPK * per * t / T, z = TOPK * per * (t + 1) / T; i < z;) { const int e = i / per, j = std::min(z, (e + 1) * per); if (e < n) { const Mlp & E = L.experts[id[e]]; tape.push(E.slices + E.slice * (i % per), E.slice * (j - i)); } i = j; }
                plan(t, l + 1, M, pos); shared(); tape.here(first);
                for (int i0, i1; take(share_f, t, 2, i0, i1);) for (int i = i0; i < i1; i++) { const int e = i / per; if (e >= n) continue; slice(L.experts[id[e]], i % per, px, &w[e], 1, py); }
            } else {
                struct Choice { int n, id[TOPK]; float w[TOPK]; }; static Choice chosen[MAX_BATCH]; for (int m = M * t / T; m < M * (t + 1) / T; m++) chosen[m].n = choose(route + (size_t) m * EXPERTS, L.bias, chosen[m].id, chosen[m].w);
                pool.barrier();
                if (t == 0) {
                    int count[EXPERTS] = {}, at[EXPERTS]; for (int m = 0; m < M; m++) for (int i = 0; i < chosen[m].n; i++) count[chosen[m].id[i]]++;
                    tok_lists.resize(MAX_BATCH * TOPK); w_lists.resize(MAX_BATCH * TOPK); tasks.clear(); for (int e = 0, s = 0; e < EXPERTS; e++) { at[e] = s; if (count[e]) tasks.push_back({e, count[e], tok_lists.data() + s, w_lists.data() + s}); s += count[e]; }
                    for (int m = 0; m < M; m++) for (int i = 0; i < chosen[m].n; i++) { const int k = at[chosen[m].id[i]]++; tok_lists[k] = m; w_lists[k] = chosen[m].w[i]; }
                    for (int k = 0; k < T; k++) share_f.give(k, T, tasks.size() * (EH / G / 2));
                }
                pool.barrier(); const int per = EH / G, step = 2, chunks = per / step, total = tasks.size() * chunks;
                const uint32_t first = tape.tail; if (!tape.off) for (int i = total * t / T, z = total * (t + 1) / T; i < z;) { const int k = i / chunks, j = std::min(z, (k + 1) * chunks); const Mlp & E = L.experts[tasks[k].e]; tape.push(E.slices + E.slice * (i % chunks * step), E.slice * (j - i) * step); i = j; }
                plan(t, l + 1, M, pos); shared(); tape.here(first);
                for (int i, i1; take(share_f, t, 1, i, i1);) { const int k = i / chunks; const int s0 = (i % chunks) * step;
                    const Task & q = tasks[k]; const XQ<D> * qx[MAX_BATCH]; float * qy[MAX_BATCH]; for (int j = 0; j < q.n; j++) { qx[j] = px[q.tok[j]]; qy[j] = py[q.tok[j]]; } for (int s = s0; s < s0 + step; s++) slice(L.experts[q.e], s, qx, q.w, q.n, qy); }
            }
        }
        pool.barrier(); reduce(t, M); share_q.give(t, T, 2 * HEADS); pool.barrier();   // the queries of the next layer
    }
    // Runs M tokens at positions pos.. and leaves the normalized final states in `hidden`
    void forward(const int32_t * tok, int M, int pos) {
        for (int m = 0; m < M; m++) { const uint16_t * e = embed.data() + (size_t) tok[m] * D; for (int i = 0; i < D; i += 16) _mm512_store_ps(x + (size_t) m * D + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) (e + i))), 16))); }
        for (int t = 0; t < T; t++) share_q.give(t, T, 2 * HEADS);
        pool.run([&](int t) { auto now = [] { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }; double c = now(); tape.clear(); plan(t, 0, M, pos);
            for (int l = 0; l < n_layers; l++) { attention(t, l, M, pos); if (t == 0) { double d = now(); timer[0] += d - c; c = d; } ffn(t, l, M, pos); for (int k = 0; k < TAPS; k++) if (taps[k] == l) for (int m = M * t / T; m < M * (t + 1) / T; m++) memcpy(tapped + ((size_t) m * TAPS + k) * D, x + (size_t) m * D, D * 4); if (t == 0) { double d = now(); timer[1] += d - c; c = d; } } });
        for (int m = 0; m < M; m++) norm(x + (size_t) m * D, final_norm, hidden + (size_t) m * D);
    }
    static float dot_bf16(const uint16_t * r, const float * v, const uint16_t * later = nullptr) {   // later: a row that is needed soon, fetched line by line on the way
        __m512 a = _mm512_setzero_ps(), b = a, c = a, d = a; auto up = [&](int i) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) (r + i))), 16)); };
        for (int i = 0; i < D; i += 64) { if (later) { _mm_prefetch((const char *) (later + i), _MM_HINT_T0); _mm_prefetch((const char *) (later + i + 32), _MM_HINT_T0); } a = _mm512_fmadd_ps(up(i), _mm512_loadu_ps(v + i), a); b = _mm512_fmadd_ps(up(i + 16), _mm512_loadu_ps(v + i + 16), b); c = _mm512_fmadd_ps(up(i + 32), _mm512_loadu_ps(v + i + 32), c); d = _mm512_fmadd_ps(up(i + 48), _mm512_loadu_ps(v + i + 48), d); }
        return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a, b), _mm512_add_ps(c, d)));
    }
    // Rough scores of all words for M states (one pass over the rough matrix), exact ones for every word within `margin` of the
    // best (at most `exact_words`). Differs from the full output layer by a constant. out: M rows of VOCAB.
    std::vector<std::vector<int>> picked; std::vector<std::vector<int>> hist; float margin = 40; long exact_done = 0;
    XQ<D> * tq = nullptr; float * turned = nullptr;
    void turn(int t, const float * h, int M, float * shift) {   // rotated and quantized states, and the usual size of what the rough score misses
        const int r = rough.dims; for (int i = r * t / T; i < r * (t + 1) / T; i++, tape.tick(D * 2 / 64)) for (int m = 0; m < M; m++) turned[(size_t) m * D + i] = dot_bf16(rough.turn + (size_t) i * D, h + (size_t) m * D);
        pool.barrier();
        for (int m = M * t / T; m < M * (t + 1) / T; m++) { const float * u = turned + (size_t) m * D, * v = h + (size_t) m * D;
            for (int g = 0; g < r / G; g++) quantize_group(u + g * G, 1, tq[m].q + g * G, tq[m].scale[g], tq[m].off[g]);
            double seen = 0, all = 0, var = 0; for (int i = 0; i < D; i++) all += (double) v[i] * v[i]; for (int i = 0; i < r; i++) { const double q = (double) u[i] * u[i]; seen += q; var += q * rough.spread[i]; }
            shift[m] = 0.5 * (var + std::max(0.0, all - seen) * rough.spread[r]); }   // adds, on average, half its variance
        pool.barrier();
    }
    void rough_strip(int s, const XQ<D> * const * px, int M, __m512 * acc) const { rough_strip(rough.data + rough.block * s, px, M, acc); }   // scores of words 16s..16s+15 without base
    void rough_strip(const uint8_t * blk, const XQ<D> * const * px, int M, __m512 * acc) const {
        const uint8_t * p = blk + (rough.dims / G * 16 + 63) / 64 * 64; for (int m = 0; m < M; m++) acc[m] = _mm512_setzero_ps();
        for (auto & k : rough.seg) {
            #define F(b) strip_part<b>(blk, p, k.from, k.to, k.lut, px, M, acc)
            BY_BITS(k.bits, F)
            #undef F
            p += (size_t) 64 * k.bits * (k.to - k.from);
        }
    }
    // The same for S strips that lie `step` bytes apart
    template <int M, int S> void rough_strips(const uint8_t * blk, size_t step, const XQ<D> * const * px, __m512 (* acc)[M]) const {
        const uint8_t * p = blk + (rough.dims / G * 16 + 63) / 64 * 64; memset(acc, 0, S * sizeof *acc);
        for (auto & k : rough.seg) {
            #define F(b) strips_part<b, M, S>(blk, p, step, k.from, k.to, k.lut, px, acc)
            BY_BITS(k.bits, F)
            #undef F
            p += (size_t) 64 * k.bits * (k.to - k.from);
        }
    }
    template <int M> void rough_all(int a, int b, const XQ<D> * const * px, const float * shift, float * out, __m512 * mx) const {   // strips a..b-1 in 4 stretches at the same time
        const int part = (b - a) / 4; const __m512 bs = _mm512_set1_ps(rough.base); __m512 acc[4][M];
        for (int i = 0; i < part; i++) { rough_strips<M, 4>(rough.data + rough.block * (a + i), rough.block * part, px, acc);
            for (int k = 0; k < 4; k++) for (int m = 0; m < M; m++) { const __m512 v = _mm512_fmadd_ps(acc[k][m], bs, _mm512_set1_ps(shift[m])); mx[m] = _mm512_max_ps(mx[m], v); _mm512_storeu_ps(out + (size_t) m * VOCAB + (a + i + k * part) * 16, v); } }
        for (int s = a + 4 * part; s < b; s++) { rough_strip(s, px, M, acc[0]); for (int m = 0; m < M; m++) { const __m512 v = _mm512_fmadd_ps(acc[0][m], bs, _mm512_set1_ps(shift[m])); mx[m] = _mm512_max_ps(mx[m], v); _mm512_storeu_ps(out + (size_t) m * VOCAB + s * 16, v); } }
    }
    void two_step_logits(const float * h, int M, float * out) {
        constexpr int BINS = 2048; const int n = VOCAB / 16; picked.resize(T * M); hist.resize(T * M); float shift[MAX_BATCH], low[MAX_BATCH]; std::vector<float> top(T * M, -INFINITY); const float step = margin / BINS;
        if (!tq) { tq = (XQ<D> *) big_alloc(MAX_BATCH * sizeof(XQ<D>)); turned = (float *) big_alloc((size_t) MAX_BATCH * D * 4); }
        pool.run([&](int t) {
            tape.here(out_mark[t].turn); turn(t, h, M, shift); tape.here(out_mark[t].words);
            const int a = n * t / T, b = n * (t + 1) / T; __m512 mx[MAX_BATCH], acc[MAX_BATCH]; const XQ<D> * px[MAX_BATCH]; for (int m = 0; m < M; m++) { mx[m] = _mm512_set1_ps(-INFINITY); px[m] = &tq[m]; } const __m512 bs = _mm512_set1_ps(rough.base);
            if (M <= 8) {
                #define F(m) rough_all<m>(a, b, px, shift, out, mx)
                BY_INPUTS(M, F)
                #undef F
            } else for (int s = a; s < b; s++) { rough_strip(s, px, M, acc); for (int m = 0; m < M; m++) { const __m512 v = _mm512_fmadd_ps(acc[m], bs, _mm512_set1_ps(shift[m])); mx[m] = _mm512_max_ps(mx[m], v); _mm512_storeu_ps(out + (size_t) m * VOCAB + s * 16, v); } }
            for (int m = 0; m < M; m++) top[m * T + t] = _mm512_reduce_max_ps(mx[m]);
            pool.barrier();
            if (t == 0) for (int m = 0; m < M; m++) low[m] = *std::max_element(top.begin() + m * T, top.begin() + (m + 1) * T) - margin;
            pool.barrier();
            for (int m = 0; m < M; m++) { auto & hs = hist[m * T + t]; hs.assign(BINS + 1, 0); const float inv = 1 / step; const float * o = out + (size_t) m * VOCAB; const __m512 lo = _mm512_set1_ps(low[m]);
                for (int i = a * 16; i < b * 16; i += 16) { __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(o + i), lo, _CMP_GT_OQ); while (k) { const int j = i + __builtin_ctz(k); k &= k - 1; hs[std::min((int) ((o[j] - low[m]) * inv), BINS)]++; } } }
            pool.barrier();
            for (int m = 0; m < M; m++) {
                int cut = BINS, sum = 0; while (cut >= 0) { int c = 0; for (int k = 0; k < T; k++) c += hist[m * T + k][cut]; if (sum + c > exact_words) break; sum += c; cut--; }
                if (t == 0) exact_done += sum;
                float * o = out + (size_t) m * VOCAB; const __m512 lim = _mm512_set1_ps(low[m] + (cut + 1) * step); auto & pk = picked[m * T + t]; pk.resize((b - a) * 16 + 16); int c = 0;
                for (int i = a * 16; i < b * 16; i += 16) { const __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(o + i), lim, _CMP_GE_OQ); if (k) { _mm512_storeu_si512(pk.data() + c, _mm512_maskz_compress_epi32(k, _mm512_add_epi32(_mm512_set1_epi32(i), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)))); c += _mm_popcnt_u32(k); } }
                pk.resize(c);
            }
            pool.barrier();   // the likely words crowd together at the low numbers, so they are shared out again
            for (int m = 0; m < M; m++) {
                const float * hm = h + (size_t) m * D; float * o = out + (size_t) m * VOCAB; float mean = 0; for (int i = 0; i < D; i++) mean += rough.centre[i] * hm[i];
                size_t all = 0; for (int k = 0; k < T; k++) all += picked[m * T + k].size(); size_t i0 = all * t / T, left = all * (t + 1) / T - i0; int k = 0; while (k < T && i0 >= picked[m * T + k].size()) i0 -= picked[m * T + k++].size();
                for (; left; k++, i0 = 0) { const auto & pk = picked[m * T + k]; const size_t to = std::min(pk.size(), i0 + left); left -= to - i0;
                    for (size_t i = i0; i < to; i++) { const auto row = [&](size_t k) { return exact + (size_t) pk[std::min(k, to - 1)] * D; }; if (i == i0) for (int k = 0; k < 3; k++) for (int q = 0; q < D; q += 32) _mm_prefetch((const char *) (row(i + k) + q), _MM_HINT_T0); o[pk[i]] = dot_bf16(row(i), hm, row(i + 3)) - mean; } }
            }
        });
    }
    void logits(const float * h, float * out) { logits(h, 1, out); }
    void logits(const float * h, int M, float * out) {
        if (rough.dims && exact_words) { timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); two_step_logits(h, M, out); clock_gettime(CLOCK_MONOTONIC, &b); timer[2] += b.tv_sec - a.tv_sec + 1e-9 * (b.tv_nsec - a.tv_nsec); return; }
        timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); const XQ<D> * px[MAX_BATCH]; for (int m = 0; m < M; m++) { quantize<D>(h + (size_t) m * D, xq[m]); px[m] = &xq[m]; } const int n = VOCAB / 16;
        pool.run([&](int t) { float * y[MAX_BATCH]; for (int s = n * t / T; s < n * (t + 1) / T; s++) { for (int m = 0; m < M; m++) y[m] = out + (size_t) m * VOCAB + s * 16;
            #define F(b) strip_mul<b, D>(head.data + head.block * s, head.lut, head.base, px, M, y)
            BY_BITS(head.bits, F)
            #undef F
        } }); clock_gettime(CLOCK_MONOTONIC, &b); timer[2] += b.tv_sec - a.tv_sec + 1e-9 * (b.tv_nsec - a.tv_nsec);
    }
};
