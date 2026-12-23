// Fast reading of long prompts with the CPU's matrix unit (AMX with BF16, Sapphire Rapids and later).
// Up to 1024 tokens go through a layer together. Weights are unpacked once per layer into small BF16 tiles in the L1 cache, and
// each tile is multiplied with all tokens that need it. Falls back to Engine::forward on CPUs without AMX.
#pragma once
#include "engine.h"

struct Reader {
    static constexpr int MOST = 1024, GC = 8, TB = 1024;   // tokens per batch, column groups per step, bytes of a tile
    Engine & e; int M = 0, blocks = 0, pos = 0;
    char * wide = nullptr;              // inputs all tokens share: [block of 16 tokens][group of 32 columns][16 tokens][32 BF16]
    std::vector<char *> own, weights;   // per thread: inputs of one expert, unpacked weights
    std::vector<float *> sums, hid, acc; std::vector<uint16_t *> hid16;
    std::vector<Partial *> seen; float * qg, * kvb, * z, * x, * xn; std::atomic<int> next{0};
    struct Job { int e, from, n; }; std::vector<Job> jobs; std::vector<int> who; std::vector<float> how;

    explicit Reader(Engine & en) : e(en) {
        if (!e.store.K) return; auto fl = [](size_t n) { return (float *) big_alloc(n * 4); };
        wide = (char *) big_alloc((size_t) MOST * QD * 2); const int units = std::max(EH, (DENSE_H / G + e.T - 1) / e.T * G);   // hidden units of one thread: the first layer is not split into experts
        for (int t = 0; t < e.T; t++) { own.push_back((char *) big_alloc((size_t) MOST * D * 2)); weights.push_back((char *) big_alloc(256 << 10)); sums.push_back(fl((size_t) MOST * 32)); hid.push_back(fl((size_t) MOST * units)); hid16.push_back((uint16_t *) big_alloc((size_t) MOST * units * 2)); acc.push_back(fl((size_t) MOST * D)); }
        for (int t = 0; t < e.T; t++) seen.push_back((Partial *) big_alloc(Store::TOGETHER * sizeof(Partial)));
        x = fl((size_t) MOST * D); xn = fl((size_t) MOST * D); qg = fl((size_t) MOST * 2 * QD); kvb = fl((size_t) MOST * 2 * KD); z = fl((size_t) MOST * QD);
    }
    bool ready() const { return wide; }

    // tiles: 0, 1 results of tokens block a with strips 0, 1; 2, 3 the same for the next block; 4, 5 tokens; 6, 7 weights
    // One group (16 rows x 32 columns) as a tile: 16 pairs of columns x 16 rows
    template <int B> static inline __attribute__((always_inline)) void tile(const uint8_t * p, const __m512i sl, const Spread<B> & sp, const __m512 v, __m512i * o) {
        __m512i w[8]; unpack8<B>(p, sl, sp, w); const __mmask32 odd = 0xaaaaaaaa;
        #pragma GCC unroll 8
        for (int k = 0; k < 8; k++) {
            const __m512 a = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w[k], 24), 24)), v), b = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w[k], 16), 24)), v);
            const __m512 c = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w[k], 8), 24)), v), d = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(w[k], 24)), v);
            _mm512_store_si512(o + 2 * k, _mm512_mask_blend_epi16(odd, _mm512_srli_epi32(to_bf16(a), 16), to_bf16(b))); _mm512_store_si512(o + 2 * k + 1, _mm512_mask_blend_epi16(odd, _mm512_srli_epi32(to_bf16(c), 16), to_bf16(d)));
        }
    }
    // sum[n x 32] += n tokens (packed, `stride` bytes from block to block) times gc groups of two strips (tiles at w: group, strip)
    AMXB static void multiply(const char * in, size_t stride, int n, const char * w, int gc, float * sum) {
        for (int m = 0; m < n; m += 32) {
            const int left = std::min(32, n - m), r = left > 16 ? left - 16 : 0; const char * a = in + stride * (m / 16), * b = a + stride; float * s = sum + (size_t) m * 32; tile_shape(r ? r : 16);
            if (left < 16) { tile_shape(left); _tile_loadd(2, s, 128); _tile_loadd(3, s + 16, 128); for (int g = 0; g < gc; g++) { _tile_loadd(5, a + g * TB, 64); _tile_loadd(6, w + g * 2 * TB, 64); _tile_loadd(7, w + (g * 2 + 1) * TB, 64); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); } _tile_stored(2, s, 128); _tile_stored(3, s + 16, 128); continue; }
            _tile_loadd(0, s, 128); _tile_loadd(1, s + 16, 128); if (r) { _tile_loadd(2, s + 16 * 32, 128); _tile_loadd(3, s + 16 * 32 + 16, 128); }
            for (int g = 0; g < gc; g++) { _tile_loadd(6, w + g * 2 * TB, 64); _tile_loadd(7, w + (g * 2 + 1) * TB, 64); _tile_loadd(4, a + g * TB, 64); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); if (r) { _tile_loadd(5, b + g * TB, 64); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); } }
            _tile_stored(0, s, 128); _tile_stored(1, s + 16, 128); if (r) { _tile_stored(2, s + 16 * 32, 128); _tile_stored(3, s + 16 * 32 + 16, 128); }
        }
    }
    // Two strips (stored one after the other) times n tokens -> sum[n x 32]. cols: input width
    template <int B> void two_strips(int t, const uint8_t * blk, size_t block, const __m512i lut, float base, int cols, const char * in, int n, float * sum) {
        static const Spread<B> sp; const Spread<B> s = sp; const __m512i sl = signed_levels(lut); const int groups = cols / G; const size_t sb = (groups * 16 + 63) / 64 * 64; __m512i * w = (__m512i *) weights[t]; const __m512 bs = _mm512_set1_ps(base); memset(sum, 0, (size_t) n * 128);
        for (int g0 = 0; g0 < groups; g0 += GC) { const int gc = std::min(GC, groups - g0);
            for (int k = 0; k < 2; k++) { const uint8_t * b = blk + block * k, * p = b + sb + (size_t) g0 * 64 * B; for (int g = 0; g < gc; g++, p += 64 * B) { fetch_ahead<B>(p, 2048); tile<B>(p, sl, s, _mm512_mul_ps(scale_values(_mm_load_si128((const __m128i *) (b + 16 * (g0 + g)))), bs), w + (g * 2 + k) * 16); } }
            multiply(in + (size_t) g0 * TB, (size_t) groups * TB, n, (const char *) w, gc, sum); }
    }
    // Two strips of a matrix stored by column groups, `block` bytes apart
    template <int B> void two_strips_cols(int t, const uint8_t * first, size_t block, const __m512i lut, float base, int groups, int s0, const char * in, int n, float * sum) {
        static const Spread<B> sp; const Spread<B> s = sp; const __m512i sl = signed_levels(lut); __m512i * w = (__m512i *) weights[t]; const __m512 bs = _mm512_set1_ps(base); memset(sum, 0, (size_t) n * 128);
        for (int g0 = 0; g0 < groups; g0 += GC) { const int gc = std::min(GC, groups - g0);
            for (int g = 0; g < gc; g++) for (int k = 0; k < 2; k++) { const uint8_t * b = first + block * (g0 + g), * p = b + D + (size_t) (s0 + k) * 64 * B; fetch_ahead<B>(p, 2 * 64 * B); tile<B>(p, sl, s, _mm512_mul_ps(scale_values(_mm_load_si128((const __m128i *) (b + 16 * (s0 + k)))), bs), w + (g * 2 + k) * 16); }
            multiply(in + (size_t) g0 * TB, (size_t) groups * TB, n, (const char *) w, gc, sum); }
    }
    // Row `m` of the inputs (cols floats) into its place in the packed tiles
    static void pack(const float * v, int cols, int m, char * out) {
        char * o = out + (size_t) (m / 16) * (cols / G) * TB + (m % 16) * 64; const __m512i idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30); (void) idx;
        for (int g = 0; g < cols / G; g++, o += TB) { const __m256i a = _mm512_cvtepi32_epi16(_mm512_srli_epi32(to_bf16(_mm512_loadu_ps(v + g * G)), 16)), b = _mm512_cvtepi32_epi16(_mm512_srli_epi32(to_bf16(_mm512_loadu_ps(v + g * G + 16)), 16)); _mm512_store_si512(o, _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1)); }
    }

    AMXB void attention(int t, int l, bool store_only = false) {   // store_only: just the keys and values
        const Layer & L = e.layers[l]; const int T = e.T; Pool & P = e.pool; float * sum = sums[t];
        for (int b = blocks * t / T; b < blocks * (t + 1) / T; b++) for (int m = b * 16; m < std::min(M, b * 16 + 16); m++) { Engine::norm(x + (size_t) m * D, L.norm1, xn + (size_t) m * D); pack(xn + (size_t) m * D, D, m, wide); }
        P.barrier();
        for (int s = 16 * t / T; s < 16 * (t + 1) / T; s++) {
            #define F(b) two_strips<b>(t, L.kv.data + L.kv.block * 2 * s, L.kv.block, L.kv.lut, L.kv.base, D, wide, M, sum)
            BY_BITS(L.kv.bits, F)
            #undef F
            for (int m = 0; m < M; m++) memcpy(kvb + (size_t) m * 2 * KD + s * 32, sum + (size_t) m * 32, 128);
        }
        if (!store_only) for (int s = 256 * t / T; s < 256 * (t + 1) / T; s++) {
            #define F(b) two_strips<b>(t, L.q_gate.data + L.q_gate.block * 2 * s, L.q_gate.block, L.q_gate.lut, L.q_gate.base, D, wide, M, sum)
            BY_BITS(L.q_gate.bits, F)
            #undef F
            for (int m = 0; m < M; m++) memcpy(qg + (size_t) m * 2 * QD + s * 32, sum + (size_t) m * 32, 128);
        }
        P.barrier();
        for (int m = M * t / T; m < M * (t + 1) / T; m++) { float * kv = kvb + (size_t) m * 2 * KD; e.store_kv(l, pos + m, kv); if (!store_only) for (int h = 0; h < HEADS; h++) Engine::rope(qg + (size_t) m * 2 * QD + h * 2 * HD, pos + m); }
        P.barrier();
        if (store_only) return;
        if (t == 0) next = 0; P.barrier();
        for (int b; (b = next.fetch_add(Store::TOGETHER)) < M;) look_back(t, l, b, std::min(M, b + Store::TOGETHER));
        P.barrier();
        for (int b = blocks * t / T; b < blocks * (t + 1) / T; b++) for (int m = b * 16; m < std::min(M, b * 16 + 16); m++) pack(z + (size_t) m * QD, QD, m, wide);
        P.barrier();
        for (int s = 64 * t / T; s < 64 * (t + 1) / T; s++) {
            #define F(b) two_strips_cols<b>(t, L.out.data, L.out.block, L.out.lut, L.out.base, QD / G, 2 * s, wide, M, sum)
            BY_BITS(L.out.bits, F)
            #undef F
            for (int m = 0; m < M; m++) { float * o = x + (size_t) m * D + s * 32; _mm512_storeu_ps(o, _mm512_add_ps(_mm512_loadu_ps(o), _mm512_loadu_ps(sum + m * 32))); _mm512_storeu_ps(o + 16, _mm512_add_ps(_mm512_loadu_ps(o + 16), _mm512_loadu_ps(sum + m * 32 + 16))); }
        }
        P.barrier();
    }
    void look_back(int t, int l, int m0, int m1) {   // words m0..m1-1
        const float * query[Store::TOGETHER]; int n[Store::TOGETHER]; Partial * P[Store::TOGETHER];
        for (int h = 0; h < KVH; h++) {
            for (int m = m0; m < m1; m++) { query[m - m0] = qg + (size_t) m * 2 * QD + h * Store::Q * 2 * HD; n[m - m0] = pos + m + 1; P[m - m0] = &seen[t][m - m0]; }
            e.store.look(l, h, m1 - m0, query, 2 * HD, n, 0, Store::bound(pos + m1, 1, 1), P);
        }
        for (int m = m0; m < m1; m++) for (int h = 0; h < HEADS; h++) { float * o = z + (size_t) m * QD + h * HD; memcpy(o, P[m - m0]->out[h], HD * 4); Engine::finish(o, 1 / P[m - m0]->sum[h], qg + (size_t) m * 2 * QD + h * 2 * HD + HD); }
    }
    static constexpr float FINE = 1 << 19;   // results are added up as whole numbers, so the order in which threads finish experts changes nothing
    // One expert (or the shared or dense layer) from hidden slice s0 to s1 for n tokens: out rows += result
    AMXB void expert(int t, const Mlp & E, int s0, int s1, const char * in, int n, const float * w, const int * rows, int32_t * out) {
        const int units = (s1 - s0) * G; float * h = hid[t], * sum = sums[t]; char * ho = (char *) hid16[t];
        for (int s = s0; s < s1; s++) { const uint8_t * p = E.slices + E.slice * s; alignas(64) static thread_local float gate[MOST * 32];
            #define F(b) two_strips<b>(t, p, E.gate_up.block, E.gate_up.lut, E.gate_up.base, D, in, n, gate)
            BY_BITS(E.gate_up.bits, F)
            #undef F
            #define F(b) two_strips<b>(t, p + 2 * E.gate_up.block, E.gate_up.block, E.gate_up.lut, E.gate_up.base, D, in, n, sum)
            BY_BITS(E.gate_up.bits, F)
            #undef F
            for (int m = 0; m < n; m++) for (int k = 0; k < 32; k += 16) { const __m512 g = _mm512_load_ps(gate + m * 32 + k); _mm512_store_ps(h + (size_t) m * units + (s - s0) * 32 + k, _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(g, sigmoid_ps(g)), _mm512_load_ps(sum + m * 32 + k)), _mm512_set1_ps(w ? w[m] : 1))); }
        }
        for (int m = 0; m < n; m++) pack(h + (size_t) m * units, units, m, ho);
        for (int s = 0; s < 64; s++) {
            #define F(b) two_strips_cols<b>(t, E.slices + E.slice * s0 + 4 * E.gate_up.block, E.slice, E.down.lut, E.down.base, s1 - s0, 2 * s, ho, n, sum)
            BY_BITS(E.down.bits, F)
            #undef F
            for (int m = 0; m < n; m++) { int32_t * o = out + (size_t) (rows ? rows[m] : m) * D + s * 32; for (int k = 0; k < 32; k += 16) _mm512_store_si512(o + k, _mm512_add_epi32(_mm512_load_si512(o + k), _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(sum + m * 32 + k), _mm512_set1_ps(FINE))))); }
        }
    }
    void ffn(int t, int l) {
        const Layer & L = e.layers[l]; const int T = e.T; Pool & P = e.pool; int32_t * a = (int32_t *) acc[t]; memset(a, 0, (size_t) M * D * 4);
        for (int b = blocks * t / T; b < blocks * (t + 1) / T; b++) for (int m = b * 16; m < std::min(M, b * 16 + 16); m++) { Engine::norm(x + (size_t) m * D, L.norm2, xn + (size_t) m * D); pack(xn + (size_t) m * D, D, m, wide); }
        P.barrier();
        if (l) {
            static float * route = (float *) big_alloc((size_t) MOST * EXPERTS * 4);
            for (int m = M * t / T; m < M * (t + 1) / T; m++) for (int k = 0; k < EXPERTS; k++) route[(size_t) m * EXPERTS + k] = 1 / (1 + std::exp(-Engine::dot_bf16(L.router + (size_t) k * D, xn + (size_t) m * D)));
            P.barrier();
            if (t == 0) {
                static std::vector<int> count; count.assign(EXPERTS, 0); std::vector<int> id((size_t) M * TOPK), num(M); std::vector<float> w((size_t) M * TOPK); for (int m = 0; m < M; m++) { num[m] = e.choose(route + (size_t) m * EXPERTS, L.bias, &id[(size_t) m * TOPK], &w[(size_t) m * TOPK]); for (int i = 0; i < num[m]; i++) count[id[(size_t) m * TOPK + i]]++; }
                std::vector<int> at(EXPERTS, 0); int s = 0; jobs.clear(); for (int k = 0; k < EXPERTS; k++) { at[k] = s; if (count[k]) jobs.push_back({k, s, count[k]}); s += count[k]; } who.resize(s); how.resize(s); for (int m = 0; m < M; m++) for (int i = 0; i < num[m]; i++) { const int k = id[(size_t) m * TOPK + i]; who[at[k]] = m; how[at[k]++] = w[(size_t) m * TOPK + i]; }
                std::sort(jobs.begin(), jobs.end(), [](const Job & a, const Job & b) { return a.n > b.n; }); next = 0;
            }
            P.barrier();
        } else if (t == 0) { jobs.clear(); next = 0; }
        P.barrier();
        expert(t, L.shared, L.shared.n * t / T, L.shared.n * (t + 1) / T, wide, M, nullptr, nullptr, a);
        for (int i; (i = next.fetch_add(1)) < (int) jobs.size();) { const Job & j = jobs[i]; for (int m = 0; m < j.n; m++) copy_row(who[j.from + m], m, own[t]); expert(t, L.experts[j.e], 0, L.experts[j.e].n, own[t], j.n, &how[j.from], &who[j.from], a); }
        P.barrier();
        for (int m = M * t / T; m < M * (t + 1) / T; m++) for (int i = 0; i < D; i += 16) { const size_t o = (size_t) m * D + i; __m512i s = _mm512_setzero_si512(); for (int k = 0; k < T; k++) s = _mm512_add_epi32(s, _mm512_load_si512(acc[k] + o)); const __m512 y = _mm512_mul_ps(_mm512_cvtepi32_ps(s), _mm512_set1_ps(1 / FINE)); _mm512_store_ps(x + o, _mm512_add_ps(_mm512_load_ps(x + o), y)); }
        P.barrier();
    }
    void copy_row(int from, int to, char * out) const { const char * a = wide + (size_t) (from / 16) * (D / G) * TB + (from % 16) * 64; char * b = out + (size_t) (to / 16) * (D / G) * TB + (to % 16) * 64; for (int g = 0; g < D / G; g++) _mm512_store_si512(b + (size_t) g * TB, _mm512_load_si512(a + (size_t) g * TB)); }

    // Runs n tokens (at most MOST) at positions p.. and leaves the normalized final states in xn, and the drafter's states in `tapped` (rows of TAPS x D) if given.
    // last_only: xn gets only the last token's state, as its first row. Nobody reads the last layer's results of the other tokens, so it only stores their keys and values.
    void forward(const int32_t * tok, int n, int p, float * tapped = nullptr, bool last_only = false) {
        M = n; blocks = (n + 15) / 16; pos = p;
        for (int m = 0; m < M; m++) { const uint16_t * b = e.embed.data() + (size_t) tok[m] * D; for (int i = 0; i < D; i++) x[(size_t) m * D + i] = bf16_to_float(b[i]); }
        e.pool.run([&](int t) {
            for (int l = 0; l < e.n_layers; l++) {
                if (last_only && l == LAYERS - 1 && M > 1) { attention(t, l, true); if (t == 0) { memcpy(x, x + (size_t) (M - 1) * D, D * 4); pos += M - 1; M = blocks = 1; } e.pool.barrier(); }
                attention(t, l); ffn(t, l); if (tapped) for (int k = 0; k < Engine::TAPS; k++) if (e.taps[k] == l) for (int m = M * t / e.T; m < M * (t + 1) / e.T; m++) memcpy(tapped + ((size_t) m * Engine::TAPS + k) * D, x + (size_t) m * D, D * 4); }
            for (int m = M * t / e.T; m < M * (t + 1) / e.T; m++) Engine::norm(x + (size_t) m * D, e.final_norm, xn + (size_t) m * D);
        });
    }
};
