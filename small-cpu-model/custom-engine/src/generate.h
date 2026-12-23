// Reads prompts and writes answers with everything together: the fast reader, the drafter, guesses copied from the text, sampling.
#pragma once
#include "draft.h"
#include "reader.h"
#include <functional>
#include <memory>

struct Sampler {   // temperature and top-p. Temperature 0 takes the best word.
    float temperature = 0, top_p = 1; uint64_t seed = 88172645463325252ull; std::vector<std::pair<float, int>> c;
    double random() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (seed >> 11) * 0x1p-53; }
    int operator()(const float * z) {
        __m512 m = _mm512_set1_ps(-INFINITY); for (int i = 0; i < VOCAB; i += 16) m = _mm512_max_ps(m, _mm512_loadu_ps(z + i)); const float top = _mm512_reduce_max_ps(m);
        if (temperature <= 0) { const __m512 t = _mm512_set1_ps(top); for (int i = 0;; i += 16) if (const __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(z + i), t, _CMP_EQ_OQ)) return i + __builtin_ctz(k); }
        const float reach = 14 * std::min(1.f, temperature); const __m512 lim = _mm512_set1_ps(top - reach); c.clear(); double all = 0;
        for (int i = 0; i < VOCAB; i += 16) for (__mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(z + i), lim, _CMP_GE_OQ); k; k &= k - 1) { const int j = i + __builtin_ctz(k); const float p = std::exp((z[j] - top) / temperature); c.push_back({p, j}); all += p; }
        std::sort(c.rbegin(), c.rend()); double cum = 0; size_t n = 0; while (n < c.size() && cum < top_p * all) cum += c[n++].first; double u = random() * cum; size_t k = 0; while (k + 1 < n && (u -= c[k].first) > 0) k++; return c[k].second;
    }
};

struct Generator {
    Engine & e; Draft * d; std::unique_ptr<Reader> fast; Lookup look; Pace pace; std::vector<int32_t> have; float * z, * tapped; int next = -1;   // have: tokens whose keys and values are stored
    struct Stats { int prompt = 0, reused = 0, answer = 0, passes = 0, guesses = 0, copied = 0; double read_s = 0, answer_s = 0; } stats;
    static constexpr int FAST_FROM = 48;   // shorter pieces are read by the normal path
    bool copy = true; int most = Draft::BLOCK; double other_s = 0; std::function<void(int pos)> between;   // between: called before each pass, for measurements. Its time does not count

    Generator(Engine & e_, Draft * d_, bool fast_reader = true) : e(e_), d(d_) {
        if (fast_reader && e.store.K) fast.reset(new Reader(e)); z = (float *) big_alloc((size_t) VOCAB * 4 * (Pace::MOST + 1)); tapped = (float *) big_alloc((size_t) Reader::MOST * Engine::TAPS * D * 4); e.margin = 14;
    }
    static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }

    // Reads the prompt, except for the beginning that is already stored. Leaves the scores of the next word in z.
    bool read(const std::vector<int32_t> & p) {
        if (p.empty() || (int) p.size() + Pace::MOST + 1 >= e.max_ctx) return false; const double t0 = now(); size_t same = 0; while (same < have.size() && same + 1 < p.size() && have[same] == p[same]) same++;
        stats = Stats(); stats.prompt = p.size(); stats.reused = same; have.resize(same); const float * last = nullptr;
        for (int i = same, n = p.size(); i < n;) {
            const int left = n - i; if (fast && left >= FAST_FROM) { const int m = std::min(left, Reader::MOST); fast->forward(&p[i], m, i, d ? tapped : nullptr, true); if (d) for (int k = 0; k < m; k += MAX_BATCH) d->feed(std::min(MAX_BATCH, m - k), i + k, k, tapped); last = fast->xn; i += m; }
            else { const int m = std::min(left, MAX_BATCH); e.forward(&p[i], m, i); if (d) d->feed(m, i); last = e.hidden + (size_t) (m - 1) * D; i += m; }
        }
        have = p; if (d) d->hear(p.data(), p.size()); look.clear(); for (int32_t t : p) look.push(t); e.logits(last, z); stats.read_s = now() - t0; return true;
    }
    // Writes up to `most_new` words and hands each to `say`, which returns false to stop
    template <class Say> void write(int most_new, Sampler & pick, Say say) {
        const double t0 = now(); other_s = 0; next = pick(z); bool go = true;
        while (go && stats.answer < most_new && (int) have.size() + Pace::MOST + 2 < e.max_ctx) {
            stats.answer++; if (!say(next)) break; if (between) { const double a = now(); between(have.size()); other_s += now() - a; } look.push(next); const int pos = have.size(), was = look.len; int32_t b[Pace::MOST + 1] = {next}; float sure[Pace::MOST]; int n = 0; bool copying = false; double td = 0; const double ta = now();
            if (copy && look.sure() > 0) { const int k = look.guess(Pace::MOST, b + 1); std::fill(sure, sure + k, look.sure()); double rate; const int m = pace.pick(sure, k, pos, 0, &rate); if (m > 0 && rate * pace.cost(1, pos) > 1.5) { copying = true; n = m; } }
            const bool drafting = d && !copying && pace.worth_it(); if (drafting) { d->guess(next, pos, Draft::BLOCK, b + 1, sure); td = now() - ta; n = pace.pick(sure, most, pos, 1e3 * td); }
            n = std::min(n, most_new - stats.answer); const double tb = now(); e.forward(b, n + 1, pos); e.logits(e.hidden, n + 1, z); const double tc = now(); stats.passes++; stats.guesses += n; int k = 0;
            while (true) { next = pick(z + (size_t) k * VOCAB); if (k == n || next != b[k + 1]) break; k++; stats.answer++; if (!say(next)) { go = false; break; } look.push(next); }
            if (copying) { look.seen(was, n, k); stats.copied += k; } have.insert(have.end(), b, b + k + 1); if (d) d->hear(b, k + 1);
            const double tf = now(); if (d) d->feed(k + 1, pos); pace.seen(n + 1, pos, k + 1, 1e3 * (tc - tb), drafting ? 1e3 * (td + now() - tf) : 0);
        }
        stats.answer_s = now() - t0 - other_s;
    }
};
