// OpenBMB's DSpark drafter for this model: 5 dense layers that guess up to 7 next tokens in one pass.
// Its attention sees the big model's states (after layers 1, 7, 13, 19, 25) for all earlier tokens, and the whole block.
// A small table then ties each guess to the one before it, and a confidence score says how likely the guess is right.
#pragma once
#include "engine.h"
#include "lookup.h"

// The rough output layer for a part of the words: the most used ones and all that appear in the conversation. A guess that misses a
// rare word costs a little speed and never changes the answer.
struct Short {
    static constexpr int ROOM = 49152; Engine & e; std::vector<int> ids; std::vector<uint8_t> has = std::vector<uint8_t>(VOCAB, 0); uint8_t * data = nullptr;
    explicit Short(Engine & en) : e(en) { data = (uint8_t *) big_alloc(e.rough.block * (ROOM / 16)); }
    void add(const int32_t * tok, int n) {
        const Rough & R = e.rough; const size_t head = (R.dims / G * 16 + 63) / 64 * 64; const int first = ids.size(); for (int i = 0; i < n; i++) if (tok[i] >= 0 && tok[i] < VOCAB && !has[tok[i]] && (int) ids.size() < ROOM) { has[tok[i]] = 1; ids.push_back(tok[i]); }
        const int last = ids.size(); if (first == last) return; const int s0 = first / 16, s1 = (last + 15) / 16; std::atomic<int> at{s0};
        auto work = [&](int) { for (int s; (s = at.fetch_add(1)) < s1;) { uint8_t * to = data + R.block * s; const int r0 = std::max(0, first - 16 * s), r1 = std::min(16, last - 16 * s); size_t off = head; int g = 0;
            for (auto & k : R.seg) for (int i = k.from; i < k.to; i++, g++, off += 64 * k.bits) { uint8_t mine[G][R16] = {}, theirs[G][R16]; if (r0) unpack_group(to + off, k.bits, mine); int have = -1;
                for (int r = r0; r < r1; r++) { const int id = ids[16 * s + r]; const uint8_t * from = R.data + R.block * (id / 16); if (id / 16 != have) { unpack_group(from + off, k.bits, theirs); have = id / 16; } for (int c = 0; c < G; c++) mine[c][r] = theirs[c][id % 16]; to[16 * g + r] = from[16 * g + id % 16]; }
                pack_group(mine, k.bits, to + off); } } };
        if (s1 - s0 > 8) e.pool.run(work); else work(0);
    }
    int strips() const { return (ids.size() + 15) / 16; }
};

struct Draft {
    static constexpr int N = 5, BLOCK = 7, MASK = 5, FEAT = N * D, RANK = 256, KEEP = 48;
    struct L { Mat kv, q, out; Mlp mlp; const float * norm1, * norm2, * qn, * kn; };
    Engine & e; L layer[N]; Mat fc; const float * hidden_norm, * norm; const uint16_t * w1, * w2; alignas(64) float conf[D + RANK]; float conf_b = 0; size_t bytes = 0;
    std::unique_ptr<Short> words; XQ<FEAT> * fq; XQ<D> * hq; float * g, * kv; double time = 0; int window = 6144;   // how far back the drafter looks. Beyond about 8,000 words it guesses worse, and looking takes longer
    struct Best { float s[2 * KEEP]; int id[2 * KEEP]; int n; float low; void prune() { std::vector<int> o(n); for (int i = 0; i < n; i++) o[i] = i; std::nth_element(o.begin(), o.begin() + KEEP - 1, o.end(), [&](int a, int b) { return s[a] > s[b]; }); float a[KEEP]; int b[KEEP]; for (int i = 0; i < KEEP; i++) { a[i] = s[o[i]]; b[i] = id[o[i]]; } low = a[KEEP - 1]; memcpy(s, a, sizeof a); memcpy(id, b, sizeof b); n = KEEP; } };

    Draft(Engine & e_, const char * path, const char * original) : e(e_) {
        static Weights w; FILE * f = fopen(original, "rb"); if (!f) { perror(original); exit(1); } struct stat st; fstat(fileno(f), &st); auto * p = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fileno(f), 0); fclose(f); uint64_t hn; memcpy(&hn, p, 8); w.parse(std::string((const char *) p + 8, hn), p + 8 + hn);
        auto fl = [&](const std::string & n, int k) { const uint16_t * b = w.bf16(n); float * o = (float *) aligned_alloc(64, (k * 4 + 63) / 64 * 64); for (int i = 0; i < k; i++) o[i] = bf16_to_float(b[i]); return o; };
        hidden_norm = fl("hidden_norm.weight", D); norm = fl("norm.weight", D); { float * c = fl("confidence_head.proj.weight", D + RANK); memcpy(conf, c, sizeof conf); free(c); conf_b = bf16_to_float(w.bf16("confidence_head.proj.bias")[0]); }
        const size_t n = (size_t) VOCAB * RANK * 2; auto * a = (uint16_t *) big_alloc(2 * n); memcpy(a, w.bf16("markov_head.markov_w1.weight"), n); memcpy(a + n / 2, w.bf16("markov_head.markov_w2.weight"), n); w1 = a; w2 = a + n / 2;
        for (int i = 0; i < N; i++) { const std::string s = "layers." + std::to_string(i) + "."; layer[i].norm1 = fl(s + "input_layernorm.weight", D); layer[i].norm2 = fl(s + "post_attention_layernorm.weight", D); layer[i].qn = fl(s + "self_attn.q_norm.weight", HD); layer[i].kn = fl(s + "self_attn.k_norm.weight", HD); }
        FILE * q = fopen(path, "rb"); if (!q) { perror(path); exit(1); } QMat m, in; std::string name;
        while (m.read_header(q, name)) { if (!m.read_data(q)) exit(1); if (name == "draft.fc") { fc = e.keep(m); bytes += m.data.size(); continue; } if (name == "draft.common") { words.reset(new Short(e)); words->add((const int32_t *) m.data.data(), m.data.size() / 4); bytes += e.rough.block * words->strips(); std::vector<int32_t> s; for (int i = 130000; i < VOCAB; i++) s.push_back(i); words->add(s.data(), s.size()); continue; } bytes += m.data.size(); L & l = layer[atoi(name.c_str() + 5)]; const std::string k = name.substr(name.find('.') + 1);
            if (k == "kv") l.kv = e.keep(m); else if (k == "q") l.q = e.keep(m); else if (k == "o") l.out = e.keep(m); else if (k == "in") in = m; else l.mlp = e.keep_mlp(in, m); }
        fclose(q); fq = (XQ<FEAT> *) big_alloc(MAX_BATCH * sizeof(XQ<FEAT>)); hq = (XQ<D> *) big_alloc(MAX_BATCH * sizeof(XQ<D>)); g = (float *) big_alloc((size_t) MAX_BATCH * D * 4); kv = (float *) big_alloc((size_t) MAX_BATCH * N * 2 * KD * 4);
    }
    static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
    static void head_norm(float * v, const float * w) { __m512 s = _mm512_setzero_ps(); for (int i = 0; i < HD; i += 16) { const __m512 a = _mm512_loadu_ps(v + i); s = _mm512_fmadd_ps(a, a, s); } const __m512 r = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(s) / HD + EPS)); for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(v + i), r), _mm512_load_ps(w + i))); }
    void put(int l, int pos, float * v) { for (int h = 0; h < KVH; h++) head_norm(v + h * HD, layer[l].kn); e.store_kv(LAYERS + l, pos, v); }

    // Keys and values of M tokens the big model has just run at positions pos.. (their states are the rows from..from+M-1 of e.tapped, or of `states`)
    void feed(int M, int pos, int from = 0, const float * states = nullptr) {
        const double t0 = now();
        e.pool.run([&](int t) {
            tape.clear(); if (!tape.off) { const int s0 = D / 16 * t / e.T, s1 = D / 16 * (t + 1) / e.T; tape.push(fc.data + fc.block * s0, fc.block * (s1 - s0)); for (int k = N * 32 * t / e.T, z = N * 32 * (t + 1) / e.T; k < z;) { const int j = std::min(z, (k / 32 + 1) * 32); const Mat & K = layer[k / 32].kv; tape.push(K.data + K.block * (k % 32), K.block * (j - k)); k = j; } }
            const int T = e.T, a = M * t / T, b = M * (t + 1) / T; const XQ<FEAT> * px[MAX_BATCH]; const XQ<D> * ph[MAX_BATCH]; float * py[MAX_BATCH]; for (int m = 0; m < M; m++) { px[m] = &fq[m]; ph[m] = &hq[m]; }
            for (int m = a; m < b; m++) quantize<FEAT>((states ? states : e.tapped) + (size_t) (from + m) * FEAT, fq[m]);
            e.pool.barrier();
            for (int s = D / 16 * t / T; s < D / 16 * (t + 1) / T; s++) { for (int m = 0; m < M; m++) py[m] = g + (size_t) m * D + s * 16;
                #define F(b) strip_mul<b, FEAT>(fc.data + fc.block * s, fc.lut, fc.base, px, M, py)
                BY_BITS(fc.bits, F)
                #undef F
            }
            e.pool.barrier();
            for (int m = a; m < b; m++) { alignas(64) float n[D]; Engine::norm(g + (size_t) m * D, hidden_norm, n); quantize<D>(n, hq[m]); }
            e.pool.barrier();
            for (int k = N * 32 * t / T; k < N * 32 * (t + 1) / T; k++) { const int l = k / 32, s = k % 32; const Mat & K = layer[l].kv; for (int m = 0; m < M; m++) py[m] = kv + ((size_t) m * N + l) * 2 * KD + s * 16;
                #define F(b) strip_mul<b, D>(K.data + K.block * s, K.lut, K.base, ph, M, py)
                BY_BITS(K.bits, F)
                #undef F
            }
            e.pool.barrier();
            for (int k = N * M * t / T; k < N * M * (t + 1) / T; k++) put(k % N, pos + k / N, kv + (size_t) k * 2 * KD);
        });
        time += now() - t0;
    }

    void hear(const int32_t * tok, int n) { if (words) words->add(tok, n); }   // tokens of the conversation can be guessed from now on
    // Guesses the n tokens after `last`, which sits at position pos. sure[i]: chance that guess i is right if the ones before are.
    void guess(int last, int pos, int n, int * out, float * sure) {
        const double t0 = now(); const int M = n; Best best[16][BLOCK]; float shift[MAX_BATCH]; int ids[BLOCK][KEEP]; float sc[BLOCK][KEEP];
        for (int m = 0; m < M; m++) { const uint16_t * b = e.embed.data() + (size_t) (m ? MASK : last) * D; for (int i = 0; i < D; i++) e.x[(size_t) m * D + i] = bf16_to_float(b[i]); }
        if (!e.tq) { e.tq = (XQ<D> *) big_alloc(MAX_BATCH * sizeof(XQ<D>)); e.turned = (float *) big_alloc((size_t) MAX_BATCH * D * 4); }
        e.pool.run([&](int t) {
            const int T = e.T, h0 = HEADS * t / T, h1 = HEADS * (t + 1) / T; const XQ<D> * px[MAX_BATCH]; float * py[MAX_BATCH]; float * acc = e.acc[t];
            tape.clear(); if (!tape.off) {
                for (int l = 0; l < N; l++) { const L & Y = layer[l]; const int a = 32 * t / T, b = 32 * (t + 1) / T, c = Y.mlp.n * t / T, z = Y.mlp.n * (t + 1) / T; tape.push(Y.kv.data + Y.kv.block * a, Y.kv.block * (b - a)); tape.push(Y.q.data + Y.q.block * 8 * h0, Y.q.block * 8 * (h1 - h0)); 
                    tape.push(Y.out.data + Y.out.block * 4 * h0, Y.out.block * 4 * (h1 - h0)); tape.push(Y.mlp.slices + Y.mlp.slice * c, Y.mlp.slice * (z - c)); }
                e.plan_output(t); if (words) { const int V = words->strips(); tape.tail--; tape.end = tape.run[tape.tail % Tape::ROOM].at; tape.push(words->data + e.rough.block * (V * t / T), e.rough.block * (V * (t + 1) / T - V * t / T)); }
            }
            for (int l = 0; l < N; l++) {
                const L & Y = layer[l]; e.inputs(t, M, Y.norm1, px, nullptr);
                for (int s = 32 * t / T; s < 32 * (t + 1) / T; s++) { for (int m = 0; m < M; m++) py[m] = e.kvb + (size_t) m * 2 * KD + s * 16;
                    #define F(b) strip_mul<b, D>(Y.kv.data + Y.kv.block * s, Y.kv.lut, Y.kv.base, px, M, py)
                    BY_BITS(Y.kv.bits, F)
                    #undef F
                }
                for (int s = 8 * h0; s < 8 * h1; s++) { for (int m = 0; m < M; m++) py[m] = e.qg + (size_t) m * 2 * QD + s / 8 * 2 * HD + s % 8 * 16;
                    #define F(b) strip_mul<b, D>(Y.q.data + Y.q.block * s, Y.q.lut, Y.q.base, px, M, py)
                    BY_BITS(Y.q.bits, F)
                    #undef F
                }
                for (int m = 0; m < M; m++) for (int h = h0; h < h1; h++) { float * q = e.qg + (size_t) m * 2 * QD + h * 2 * HD; head_norm(q, Y.qn); Engine::rope(q, pos + m); }
                e.pool.barrier();
                for (int m = M * t / T; m < M * (t + 1) / T; m++) put(l, pos + m, e.kvb + (size_t) m * 2 * KD);
                e.pool.barrier();
                const int total = pos + M, blocks = (total + 15) / 16, a = blocks * t / T * 16, b = std::min(total, blocks * (t + 1) / T * 16);
                if (e.store.K) {
                    const int lo = std::max(0, total - window) / 32 * 32, from = lo + Store::bound(total - lo, t, T), to = lo + Store::bound(total - lo, t + 1, T); const float * query[KVH][BLOCK]; int seen[BLOCK]; Partial * P[BLOCK];
                    for (int m = 0; m < M; m++) { seen[m] = total; P[m] = &e.part[t][m]; for (int h = 0; h < KVH; h++) query[h][m] = e.qg + (size_t) m * 2 * QD + h * Store::Q * 2 * HD; }
                    for (int h = 0; h < KVH; h++) e.store.look(LAYERS + l, h, M, query[h], 2 * HD, seen, from, to, P);
                }
                else for (int m = 0; m < M; m++) for (int h = 0; h < KVH; h++) e.look_back(LAYERS + l, h, e.qg + (size_t) m * 2 * QD, a, b, e.part[t][m]);
                e.pool.barrier();
                for (int m = 0; m < M; m++) for (int h = h0; h < h1; h++) e.merge(m, h, nullptr);
                memset(acc, 0, (size_t) M * D * 4); for (int m = 0; m < M; m++) py[m] = acc + (size_t) m * D;
                e.project(Y.out, 4 * h0, 4 * h1, M, py);
                e.pool.barrier(); e.reduce(t, M); e.pool.barrier();
                e.inputs(t, M, Y.norm2, px, nullptr); memset(acc, 0, (size_t) M * D * 4);
                for (int s = Y.mlp.n * t / T; s < Y.mlp.n * (t + 1) / T; s++) e.slice(Y.mlp, s, px, nullptr, M, py);
                e.pool.barrier(); e.reduce(t, M); e.pool.barrier();
            }
            for (int m = M * t / T; m < M * (t + 1) / T; m++) Engine::norm(e.x + (size_t) m * D, norm, e.hidden + (size_t) m * D);
            e.pool.barrier();
            // The best KEEP words of every position by the rough score, then their exact scores
            e.turn(t, e.hidden, M, shift); const int V = words ? words->strips() : VOCAB / 16, count = words ? words->ids.size() : VOCAB; __m512 a[BLOCK]; for (int m = 0; m < M; m++) { px[m] = &e.tq[m]; best[t][m].n = 0; best[t][m].low = -INFINITY; }
            for (int s = V * t / T; s < V * (t + 1) / T; s++) { if (words) e.rough_strip(words->data + e.rough.block * s, px, M, a); else e.rough_strip(s, px, M, a); const __mmask16 real = count - 16 * s >= 16 ? 0xffff : (1u << (count - 16 * s)) - 1;
                for (int m = 0; m < M; m++) { Best & B = best[t][m]; __mmask16 k = _mm512_mask_cmp_ps_mask(real, a[m], _mm512_set1_ps(B.low), _CMP_GT_OQ); if (!k) continue; alignas(64) float v[16]; _mm512_store_ps(v, a[m]); while (k) { const int j = __builtin_ctz(k); k &= k - 1; if (B.n == 2 * KEEP) B.prune(); B.s[B.n] = v[j]; B.id[B.n++] = words ? words->ids[s * 16 + j] : s * 16 + j; } if (B.n >= KEEP + 16) B.prune(); } }
            e.pool.barrier();
            for (int m = M * t / T; m < M * (t + 1) / T; m++) { Best all; all.n = 0; all.low = -INFINITY; for (int k = 0; k < T; k++) { Best & B = best[k][m]; if (B.n > KEEP) B.prune(); for (int i = 0; i < B.n; i++) { if (all.n == 2 * KEEP) all.prune(); all.s[all.n] = B.s[i]; all.id[all.n++] = B.id[i]; } } all.prune(); for (int i = 0; i < KEEP; i++) { ids[m][i] = all.id[i]; sc[m][i] = Engine::dot_bf16(e.exact + (size_t) all.id[i] * D, e.hidden + (size_t) m * D); } }
        });
        int prev = last;
        for (int m = 0; m < M; m++) {
            alignas(64) float r[RANK], score[KEEP]; const uint16_t * a = w1 + (size_t) prev * RANK; for (int i = 0; i < RANK; i++) r[i] = bf16_to_float(a[i]); int b = 0; float top = -INFINITY;
            for (int k = 0; k < KEEP; k++) { const uint16_t * z = w2 + (size_t) ids[m][k] * RANK; __m512 s = _mm512_setzero_ps(); for (int i = 0; i < RANK; i += 16) s = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *) (z + i))), 16)), _mm512_load_ps(r + i), s); const float v = sc[m][k] + _mm512_reduce_add_ps(s); score[k] = v; if (v > top) { top = v; b = ids[m][k]; } }
            float c = conf_b; const float * hm = e.hidden + (size_t) m * D; for (int i = 0; i < D; i++) c += conf[i] * hm[i]; for (int i = 0; i < RANK; i++) c += conf[D + i] * r[i];
            // The drafter's own confidence is too high, and the share of its best word says more. Weights fitted on 9 written answers (2,743 words)
            // and corrected on 4 agent conversations of 14,000 to 16,000 words (3,483 places), where the first two guesses are a little less sure.
            float all = 0; for (int k = 0; k < KEEP; k++) all += std::exp(score[k] - top); const float share = std::min(1 / all, 0.9999f), own = std::clamp(c, -9.2f, 9.2f);
            sure[m] = 1 / (1 + std::exp((m == 0 ? 0.914f : m == 1 ? 0.864f : 0.644f) - 0.2f * own - 0.597f * std::log(share / (1 - share)))); out[m] = prev = b;
        }
        time += now() - t0;
    }
};
