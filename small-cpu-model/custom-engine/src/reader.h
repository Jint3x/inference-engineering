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
    struct Finished; std::vector<float *> sums, acc; std::vector<char *> hid; uint16_t * flat = nullptr; std::vector<Finished *> ta, tb;   // hid: hidden values as tiles; ta, tb: finished weights of the two matrices in use
    std::vector<Partial *> seen; float * qg, * kvb, * z, * x, * xn; std::atomic<int> next{0};
    struct Job { int e, from, n; }; std::vector<Job> jobs; std::vector<int> who; std::vector<float> how;

    explicit Reader(Engine & en) : e(en) {
        if (!e.store.K) return; auto fl = [](size_t n) { return (float *) big_alloc(n * 4); };
        wide = (char *) big_alloc((size_t) MOST * QD * 2); const int units = std::max(EH, (DENSE_H / G + e.T - 1) / e.T * G);   // hidden units of one thread: the first layer is not split into experts
        for (int t = 0; t < e.T; t++) { own.push_back((char *) big_alloc((size_t) MOST * D * 2)); weights.push_back((char *) big_alloc(256 << 10)); sums.push_back(fl((size_t) MOST * 64)); hid.push_back((char *) big_alloc((size_t) MOST * units * 2)); ta.push_back((Finished *) big_alloc(sizeof(Finished))); tb.push_back((Finished *) big_alloc(sizeof(Finished))); acc.push_back(fl((size_t) MOST * D)); }
        for (int t = 0; t < e.T; t++) seen.push_back((Partial *) big_alloc(Store::TOGETHER * sizeof(Partial)));
        flat = (uint16_t *) big_alloc((size_t) MOST * QD * 2); x = fl((size_t) MOST * D); xn = fl((size_t) MOST * D); qg = fl((size_t) MOST * 2 * QD); kvb = fl((size_t) MOST * 2 * KD); z = fl((size_t) MOST * QD);
    }
    bool ready() const { return wide; }

    // Weights are the first operand of the tile product: one row of a weight tile is one output row times 32 columns, and exactly that stretch has
    // one scale. So all BF16 values that a matrix can have are 256 scales x 16 levels, and 32 weights take one table row and one lookup.
    struct Finished {
        alignas(64) uint16_t v[256][16];
        void make(const Mat & m) {
            alignas(64) int8_t l[64]; _mm512_store_si512(l, signed_levels(m.lut)); alignas(64) uint8_t id[16]; alignas(64) float f[16]; const __m512 levels = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const __m128i *) l)));
            for (int c = 0; c < 256; c += 16) { for (int i = 0; i < 16; i++) id[i] = c + i; _mm512_store_ps(f, _mm512_mul_ps(scale_values(_mm_load_si128((const __m128i *) id)), _mm512_set1_ps(m.base))); for (int i = 0; i < 16; i++) _mm256_store_si256((__m256i *) v[c + i], pack_bf16(_mm512_mul_ps(levels, _mm512_set1_ps(f[i])))); }
        }
    };
    struct Cut { alignas(64) uint8_t place[4][64]; alignas(64) uint16_t shift[32]; Cut() { for (int r = 0; r < 4; r++) for (int w = 0; w < 32; w++) place[r][2 * w] = r * 16 + w / 8 * 4 + w % 4, place[r][2 * w + 1] = 0; for (int w = 0; w < 32; w++) shift[w] = w / 4 % 2 * 4; } };
    // One group (16 rows x 32 columns) as a tile: 16 rows x 32 columns. p: codes, sc: the 16 scales
    template <int B> static inline __attribute__((always_inline)) void tile(const uint8_t * p, const uint8_t * sc, const Mat & m, const Finished & f, const Cut & c, const Spread<B> & sp, __m512i * o) {
        if constexpr (B >= PAIRS) {
            const __m512i a = _mm512_load_si512(p), b = _mm512_load_si512(p + 64), d = _mm512_load_si512(p + 128), e = _mm512_load_si512(p + 192), sh = _mm512_load_si512(c.shift);
            const __m512i x = _mm512_unpacklo_epi32(a, b), y = _mm512_unpackhi_epi32(a, b), z = _mm512_unpacklo_epi32(d, e), w = _mm512_unpackhi_epi32(d, e);
            const __m512i q[4] = {_mm512_unpacklo_epi64(x, z), _mm512_unpackhi_epi64(x, z), _mm512_unpacklo_epi64(y, w), _mm512_unpackhi_epi64(y, w)};   // q[i]: rows i, i + 4, i + 8, i + 12, 16 bytes each
            #pragma GCC unroll 4
            for (int i = 0; i < 4; i++)
                #pragma GCC unroll 4
                for (int l = 0; l < 4; l++) { const int r = l * 4 + i; const __m512i t = _mm512_broadcast_i64x4(_mm256_load_si256((const __m256i *) f.v[sc[r]])); _mm512_store_si512(o + r, _mm512_permutexvar_epi16(_mm512_srlv_epi16(_mm512_permutexvar_epi8(_mm512_load_si512(c.place[l]), q[i]), sh), t)); }   // the lookup ignores all but 5 bits, and the table is there twice
        } else {
            __m512i w[8]; unpack8<B>(p, signed_levels(m.lut), sp, w); const __mmask32 odd = 0xaaaaaaaa; const __m512 v = _mm512_mul_ps(scale_values(_mm_load_si128((const __m128i *) sc)), _mm512_set1_ps(m.base));
            for (int k = 0; k < 8; k++) {
                const __m512 a = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w[k], 24), 24)), v), b = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w[k], 16), 24)), v);
                const __m512 d = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(w[k], 8), 24)), v), e = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(w[k], 24)), v);
                o[2 * k] = _mm512_mask_blend_epi16(odd, _mm512_srli_epi32(to_bf16(a), 16), to_bf16(b)); o[2 * k + 1] = _mm512_mask_blend_epi16(odd, _mm512_srli_epi32(to_bf16(d), 16), to_bf16(e));
            }
            turn(o);
        }
    }
    // 16 x 16 numbers of 32 bits: rows to columns
    static inline __attribute__((always_inline)) void turn(__m512i * o) {
        __m512i a[16], b[16];
        for (int i = 0; i < 16; i += 2) { a[i] = _mm512_unpacklo_epi32(o[i], o[i + 1]); a[i + 1] = _mm512_unpackhi_epi32(o[i], o[i + 1]); }
        for (int i = 0; i < 16; i += 4) { b[i] = _mm512_unpacklo_epi64(a[i], a[i + 2]); b[i + 1] = _mm512_unpackhi_epi64(a[i], a[i + 2]); b[i + 2] = _mm512_unpacklo_epi64(a[i + 1], a[i + 3]); b[i + 3] = _mm512_unpackhi_epi64(a[i + 1], a[i + 3]); }
        for (int i = 0; i < 4; i++) { const __m512i p = _mm512_shuffle_i32x4(b[i], b[i + 4], 0x88), q = _mm512_shuffle_i32x4(b[i], b[i + 4], 0xdd), r = _mm512_shuffle_i32x4(b[i + 8], b[i + 12], 0x88), s = _mm512_shuffle_i32x4(b[i + 8], b[i + 12], 0xdd); o[i] = _mm512_shuffle_i32x4(p, r, 0x88); o[i + 8] = _mm512_shuffle_i32x4(p, r, 0xdd); o[i + 4] = _mm512_shuffle_i32x4(q, s, 0x88); o[i + 12] = _mm512_shuffle_i32x4(q, s, 0xdd); }
    }
    // tiles: 0, 1 results of word block b with strips 0, 1; 2, 3 the same for the next block; 4, 5 weights; 6, 7 words
    // sum[block][strip] (tiles of 16 rows x 16 words) += gc groups of two strips (tiles at w: group, strip) times the words (`stride` bytes from block to block)
    AMXB static void multiply(const char * in, size_t stride, int bl, const char * w, int gc, char * sum) {
        tile_shape(16);
        for (int b = 0; b < bl; b += 2) { const bool two = b + 1 < bl; const char * x = in + stride * b, * y = x + stride; char * s = sum + (size_t) b * 2 * TB;
            _tile_loadd(0, s, 64); _tile_loadd(1, s + TB, 64); if (two) { _tile_loadd(2, s + 2 * TB, 64); _tile_loadd(3, s + 3 * TB, 64); }
            for (int g = 0; g < gc; g++) { _tile_loadd(4, w + g * 2 * TB, 64); _tile_loadd(5, w + (g * 2 + 1) * TB, 64); _tile_loadd(6, x + g * TB, 64); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 5, 6); if (two) { _tile_loadd(7, y + g * TB, 64); _tile_dpbf16ps(2, 4, 7); _tile_dpbf16ps(3, 5, 7); } }
            _tile_stored(0, s, 64); _tile_stored(1, s + TB, 64); if (two) { _tile_stored(2, s + 2 * TB, 64); _tile_stored(3, s + 3 * TB, 64); } }
    }
    static inline __attribute__((always_inline)) void ahead(const uint8_t * p, int lines, int near, int far) { for (int i = 0; i < lines; i++) { _mm_prefetch((const char *) p + near + 64 * i, _MM_HINT_T0); _mm_prefetch((const char *) p + far + 64 * i, _MM_HINT_T1); } }
    // Two strips (stored one after the other) times bl blocks of words. cols: input width
    template <int B> void two_strips(int t, const uint8_t * blk, size_t block, const Mat & m, const Finished & f, int cols, const char * in, int bl, float * sum) {
        static const Spread<B> sp; static const Cut cut; const int groups = cols / G; const size_t sb = (groups * 16 + 63) / 64 * 64; __m512i * w = (__m512i *) weights[t]; memset(sum, 0, (size_t) bl * 2 * TB);
        for (int g0 = 0; g0 < groups; g0 += GC) { const int gc = std::min(GC, groups - g0);
            for (int k = 0; k < 2; k++) { const uint8_t * sc = blk + (B == DUO ? sb : block) * k, * p = B == DUO ? blk + 2 * sb + (size_t) (2 * g0 + k) * 256 : sc + sb + (size_t) g0 * 64 * LINES<B>; for (int g = 0; g < gc; g++, p += B == DUO ? 512 : 64 * LINES<B>) { ahead(p, LINES<B>, 1024, 12288); tile<B>(p, sc + 16 * (g0 + g), m, f, cut, sp, w + (g * 2 + k) * 16); } }
            multiply(in + (size_t) g0 * TB, (size_t) groups * TB, bl, (const char *) w, gc, (char *) sum); }
    }
    // Two strips of a matrix stored by column groups, `block` bytes apart
    template <int B> void two_strips_cols(int t, const uint8_t * first, size_t block, const Mat & m, const Finished & f, int groups, int s0, const char * in, int bl, float * sum) {
        static const Spread<B> sp; static const Cut cut; __m512i * w = (__m512i *) weights[t]; memset(sum, 0, (size_t) bl * 2 * TB);
        for (int g0 = 0; g0 < groups; g0 += GC) { const int gc = std::min(GC, groups - g0);
            for (int g = 0; g < gc; g++) for (int k = 0; k < 2; k++) { const uint8_t * b = first + block * (g0 + g), * p = b + D + (size_t) (s0 + k) * 64 * LINES<B>; ahead(p, LINES<B>, 2 * 64 * LINES<B>, 6 * 64 * LINES<B>); tile<B>(p, b + 16 * (s0 + k), m, f, cut, sp, w + (g * 2 + k) * 16); }
            multiply(in + (size_t) g0 * TB, (size_t) groups * TB, bl, (const char *) w, gc, (char *) sum); }
    }
    // Up to 16 rows of BF16 numbers into the tiles of one block: [group of 32 columns][16 pairs of columns][16 words][2]
    static void pack(const uint16_t * const * row, int n, int cols, char * out) {
        for (int g = 0; g < cols / G; g++, out += TB) { __m512i a[16]; for (int m = 0; m < 16; m++) a[m] = m < n ? _mm512_load_si512(row[m] + g * G) : _mm512_setzero_si512(); turn(a); for (int i = 0; i < 16; i++) _mm512_store_si512(out + 64 * i, a[i]); }
    }
    static void to_flat(const float * v, int cols, uint16_t * o) { for (int i = 0; i < cols; i += 32) { _mm256_store_si256((__m256i *) (o + i), pack_bf16(_mm512_loadu_ps(v + i))); _mm256_store_si256((__m256i *) (o + i + 16), pack_bf16(_mm512_loadu_ps(v + i + 16))); } }
    // Block b of the words' numbers v[M x cols]: as BF16 rows, and as tiles in `wide`
    void wide_block(const float * v, int cols, int b) { const uint16_t * row[16]; const int n = std::min(16, M - b * 16); for (int k = 0; k < n; k++) { uint16_t * o = flat + (size_t) (b * 16 + k) * cols; to_flat(v + (size_t) (b * 16 + k) * cols, cols, o); row[k] = o; } pack(row, n, cols, wide + (size_t) b * (cols / G) * TB); }
    // Results of two strips as one row of 32 numbers per word
    template <class Put> static inline __attribute__((always_inline)) void by_words(const float * sum, int n, Put put) { for (int m = 0; m < n; m += 16) for (int k = 0; k < 2; k++) { __m512i a[16]; for (int i = 0; i < 16; i++) a[i] = _mm512_load_si512(sum + (size_t) m * 32 + k * 256 + i * 16); turn(a); for (int i = 0; i < std::min(16, n - m); i++) put(m + i, k * 16, a[i]); } }

    AMXB void attention(int t, int l, bool store_only = false) {   // store_only: just the keys and values
        const Layer & L = e.layers[l]; const int T = e.T; Pool & P = e.pool; float * sum = sums[t];
        for (int b = blocks * t / T; b < blocks * (t + 1) / T; b++) for (int m = b * 16; m < std::min(M, b * 16 + 16); m++) { Engine::norm(x + (size_t) m * D, L.norm1, xn + (size_t) m * D); if (m % 16 == 15 || m == M - 1) wide_block(xn, D, b); }
        P.barrier(); Finished & f = *ta[t]; f.make(L.kv);
        for (int s = 16 * t / T; s < 16 * (t + 1) / T; s++) {
            #define F(b) two_strips<b>(t, L.kv.data + L.kv.block * 2 * s, L.kv.block, L.kv, f, D, wide, blocks, sum)
            BY_BITS(L.kv.bits, F)
            #undef F
            by_words(sum, M, [&](int m, int k, __m512i v) { _mm512_storeu_si512(kvb + (size_t) m * 2 * KD + s * 32 + k, v); });
        }
        f.make(L.q_gate); if (!store_only) for (int s = 256 * t / T; s < 256 * (t + 1) / T; s++) {
            #define F(b) two_strips<b>(t, L.q_gate.data + L.q_gate.block * 2 * s, L.q_gate.block, L.q_gate, f, D, wide, blocks, sum)
            BY_BITS(L.q_gate.bits, F)
            #undef F
            by_words(sum, M, [&](int m, int k, __m512i v) { _mm512_storeu_si512(qg + (size_t) m * 2 * QD + s * 32 + k, v); });
        }
        P.barrier();
        for (int m = M * t / T; m < M * (t + 1) / T; m++) { float * kv = kvb + (size_t) m * 2 * KD; e.store_kv(l, pos + m, kv); if (!store_only) for (int h = 0; h < HEADS; h++) Engine::rope(qg + (size_t) m * 2 * QD + h * 2 * HD, pos + m); }
        P.barrier();
        if (store_only) return;
        if (t == 0) next = 0; P.barrier();
        for (int b; (b = next.fetch_add(Store::TOGETHER)) < M;) look_back(t, l, b, std::min(M, b + Store::TOGETHER));
        P.barrier();
        for (int b = blocks * t / T; b < blocks * (t + 1) / T; b++) wide_block(z, QD, b);
        P.barrier(); f.make(L.out);
        for (int s = 64 * t / T; s < 64 * (t + 1) / T; s++) {
            #define F(b) two_strips_cols<b>(t, L.out.data, L.out.block, L.out, f, QD / G, 2 * s, wide, blocks, sum)
            BY_BITS(L.out.bits, F)
            #undef F
            by_words(sum, M, [&](int m, int k, __m512i v) { float * o = x + (size_t) m * D + s * 32 + k; _mm512_store_ps(o, _mm512_add_ps(_mm512_load_ps(o), _mm512_castsi512_ps(v))); });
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
    // One expert (or the shared or dense layer) from hidden slice s0 to s1 for n tokens (tiles at `in`): out rows += result
    AMXB void expert(int t, const Mlp & E, int s0, int s1, const char * in, int n, const float * w, const int * rows, int32_t * out) {
        const int bl = (n + 15) / 16; float * sum = sums[t]; char * ho = hid[t]; ta[t]->make(E.gate_up); tb[t]->make(E.down); alignas(64) static thread_local float gate[MOST * 64], how[MOST + 16]; for (int m = 0; m < bl * 16; m++) how[m] = w && m < n ? w[m] : 1;
        for (int s = s0; s < s1; s++) { const uint8_t * p = E.slices + E.slice * s;
            #define F(b) two_strips<b>(t, p, E.gate_up.block, E.gate_up, *ta[t], D, in, bl, gate)
            BY_BITS(E.gate_up.bits, F)
            #undef F
            #define F(b) two_strips<b>(t, p + 2 * E.gate_up.block, E.gate_up.block, E.gate_up, *ta[t], D, in, bl, sum)
            BY_BITS(E.gate_up.bits, F)
            #undef F
            for (int b = 0; b < bl; b++) { char * o = ho + ((size_t) b * (s1 - s0) + (s - s0)) * TB; const float * ga = gate + (size_t) b * 512, * up = sum + (size_t) b * 512; const __m512 f = _mm512_load_ps(how + b * 16);   // two hidden units next to each other, 16 words
                const auto unit = [&](int u) { const __m512 g = _mm512_load_ps(ga + u * 16); return to_bf16(_mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(g, sigmoid_ps(g)), _mm512_load_ps(up + u * 16)), f)); };
                for (int u = 0; u < 32; u += 2) _mm512_store_si512(o + u * 32, _mm512_mask_blend_epi16(0xaaaaaaaa, _mm512_srli_epi32(unit(u), 16), unit(u + 1))); }
        }
        for (int s = 0; s < 64; s++) {
            #define F(b) two_strips_cols<b>(t, E.slices + E.slice * s0 + 4 * E.gate_up.block, E.slice, E.down, *tb[t], s1 - s0, 2 * s, ho, bl, sum)
            BY_BITS(E.down.bits, F)
            #undef F
            by_words(sum, n, [&](int m, int k, __m512i v) { int32_t * o = out + (size_t) (rows ? rows[m] : m) * D + s * 32 + k; _mm512_store_si512(o, _mm512_add_epi32(_mm512_load_si512(o), _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(v), _mm512_set1_ps(FINE))))); });
        }
    }
    void ffn(int t, int l) {
        const Layer & L = e.layers[l]; const int T = e.T; Pool & P = e.pool; int32_t * a = (int32_t *) acc[t]; memset(a, 0, (size_t) M * D * 4);
        for (int b = blocks * t / T; b < blocks * (t + 1) / T; b++) for (int m = b * 16; m < std::min(M, b * 16 + 16); m++) { Engine::norm(x + (size_t) m * D, L.norm2, xn + (size_t) m * D); if (m % 16 == 15 || m == M - 1) wide_block(xn, D, b); }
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
        for (int i; (i = next.fetch_add(1)) < (int) jobs.size();) { const Job & j = jobs[i]; for (int m = 0; m < j.n; m += 16) { const uint16_t * row[16]; const int k = std::min(16, j.n - m); for (int q = 0; q < k; q++) row[q] = flat + (size_t) who[j.from + m + q] * D; pack(row, k, D, own[t] + (size_t) m / 16 * (D / G) * TB); } expert(t, L.experts[j.e], 0, L.experts[j.e].n, own[t], j.n, &how[j.from], &who[j.from], a); }
        P.barrier();
        for (int m = M * t / T; m < M * (t + 1) / T; m++) for (int i = 0; i < D; i += 16) { const size_t o = (size_t) m * D + i; __m512i s = _mm512_setzero_si512(); for (int k = 0; k < T; k++) s = _mm512_add_epi32(s, _mm512_load_si512(acc[k] + o)); const __m512 y = _mm512_mul_ps(_mm512_cvtepi32_ps(s), _mm512_set1_ps(1 / FINE)); _mm512_store_ps(x + o, _mm512_add_ps(_mm512_load_ps(x + o), y)); }
        P.barrier();
    }
    // Runs n tokens (at most MOST) at positions p.. and leaves the normalized final states in xn, and the drafter's states in `tapped` (rows of TAPS x D) if given.
    // last_only: xn gets only the last token's state, as its first row. Nobody reads the last layer's results of the other tokens, so it only stores their keys and values.
    void forward(const int32_t * tok, int n, int p, float * tapped = nullptr, bool last_only = false) {
        M = n; blocks = (n + 15) / 16; pos = p;
        for (int m = 0; m < M; m++) { const uint16_t * b = e.embed.data() + (size_t) tok[m] * D; for (int i = 0; i < D; i++) x[(size_t) m * D + i] = bf16_to_float(b[i]); }
        e.pool.run([&](int t) {
            tape.clear();   // this reader fetches by itself
            for (int l = 0; l < e.n_layers; l++) {
                if (last_only && l == LAYERS - 1 && M > 1) { attention(t, l, true); if (t == 0) { memcpy(x, x + (size_t) (M - 1) * D, D * 4); pos += M - 1; M = blocks = 1; } e.pool.barrier(); }
                attention(t, l); ffn(t, l); if (tapped) for (int k = 0; k < Engine::TAPS; k++) if (e.taps[k] == l) for (int m = M * t / e.T; m < M * (t + 1) / e.T; m++) memcpy(tapped + ((size_t) m * Engine::TAPS + k) * D, x + (size_t) m * D, D * 4); }
            for (int m = M * t / e.T; m < M * (t + 1) / e.T; m++) Engine::norm(x + (size_t) m * D, e.final_norm, xn + (size_t) m * D);
        });
    }
};
