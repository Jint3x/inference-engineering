// two MODEL WEIGHTS PROMPTS N_NEW DRAFT.mcq DRAFT.safetensors REQUEST REQUEST ...: several conversations, one after the other and all in one pass, without and with guesses. Checks that the answers are the same.
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
static int best(const float * z) { return std::max_element(z, z + VOCAB) - z; }
struct Talk { std::vector<int32_t> prompt, out; int base, pos, next; std::unique_ptr<Lookup> look; int32_t b[32]; float sure[32]; int n; double p[32]; };
int main(int c, char ** v) {
    const int K = c - 7, nn = atoi(v[4]), each = 4096; Engine e(v[1], v[2], 4, each * K); Draft d(e, v[5], v[6]); e.margin = 10; auto file = read_tokens(v[3]); std::vector<Talk> talk(K); static float * z = (float *) big_alloc((size_t) VOCAB * 4 * 64); std::vector<int32_t> answers[4];
    for (int i = 0; i < K; i++) { const int32_t * p = file.data() + 1; for (int q = atoi(v[7 + i]); q > 0; q--) p += *p + 1; const int keep = getenv("CUT") ? std::min(*p, atoi(getenv("CUT"))) : *p; talk[i].prompt.assign(p + 1, p + 1 + keep); talk[i].base = i * each; }
    auto start = [&](Talk & t) { const int n = t.prompt.size(); d.base = t.base; if (t.look) {} t.look.reset(new Lookup()); for (int i = 0; i < n; i += MAX_BATCH) { const int m = std::min(MAX_BATCH, n - i); e.forward(&t.prompt[i], m, i, t.base); d.feed(m, i); if (i + m == n) { e.logits(e.hidden + (size_t) (m - 1) * D, 1, z); t.next = best(z); } } d.hear(t.prompt.data(), n); for (int32_t x : t.prompt) t.look->push(x); t.pos = n; t.out.clear(); };
    std::vector<int> first; for (auto & t : talk) { start(t); first.push_back(t.next); }
    auto again = [&] { for (int i = 0; i < K; i++) { Talk & t = talk[i]; t.next = first[i]; t.pos = t.prompt.size(); t.out.clear(); t.look.reset(new Lookup()); for (int32_t x : t.prompt) t.look->push(x); } };
    // what: conversations in the pass; guesses: with the drafter. Runs until each has nn words.
    auto go = [&](std::vector<Talk *> who, bool guesses) { double draft_s = 0; int passes = 0, words = 0; const double t0 = now();
        while (true) { std::vector<Talk *> on; for (Talk * t : who) if ((int) t->out.size() < nn) on.push_back(t); if (on.empty()) break; int M = on.size(); double gain = M; const int far = on[0]->pos;
            for (Talk * t : on) { t->b[0] = t->next; t->n = 0; if (guesses) { const double a = now(); t->look->push(t->next); d.base = t->base; if (t->look->sure() > 0.7f) { const int k = t->look->guess(16, t->b + 1); std::fill(t->sure, t->sure + k, t->look->sure()); std::fill(t->sure + k, t->sure + 32, 0.f); } else { d.guess(t->next, t->pos, Draft::BLOCK, t->b + 1, t->sure); std::fill(t->sure + Draft::BLOCK, t->sure + 32, 0.f); } double p = 1; for (int i = 0; i < 24; i++) t->p[i] = p *= t->sure[i]; draft_s += now() - a; } }
            const double extra = guesses ? 0.22 * on.size() : 0;
            // the most likely guesses of all conversations first, as long as each raises the words per time
            if (guesses) while (M < 25) { Talk * top = nullptr; for (Talk * t : on) if (t->n < 23 && (int) t->out.size() + t->n + 1 < nn && (!top || t->p[t->n] > top->p[top->n])) top = t; if (!top || (gain + top->p[top->n]) / (Pace::shape(M + 1, far) + extra) <= gain / (Pace::shape(M, far) + extra)) break; gain += top->p[top->n]; top->n++; M++; }
            int32_t tok[32]; int m = 0; for (Talk * t : on) for (int i = 0; i <= t->n; i++, m++) { tok[m] = t->b[i]; e.spot[m] = {t->pos + i, t->base}; } e.run_pass(tok, M); e.logits(e.hidden, M, z); passes++; words += M; m = 0;
            for (Talk * t : on) { int k = 0; t->out.push_back(t->b[0]); while (true) { t->next = best(z + (size_t) (m + k) * VOCAB); if (k == t->n || t->next != t->b[k + 1]) break; k++; t->out.push_back(t->next); if (guesses) t->look->push(t->next); } if (guesses) { const double a = now(); d.base = t->base; d.feed(k + 1, t->pos, m); d.hear(t->b, k + 1); draft_s += now() - a; } t->pos += k + 1; m += t->n + 1; } }
        const double s = now() - t0; printf("%5.1f tokens/s together, %.2f words checked per pass, %.0f ms per pass, %.0f ms of it guessing\n", nn * who.size() / s, (double) words / passes, 1e3 * s / passes, 1e3 * draft_s / passes); fflush(stdout); };
    std::vector<Talk *> all; for (auto & t : talk) all.push_back(&t); const int R = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 2; std::vector<int32_t> ref; int bad = 0;
    for (int r = 0; r < R; r++) for (int mode = 0; mode < 4; mode++) { again(); const bool g = mode & 1, joint = mode & 2; printf("%s, %s: ", joint ? "all in one pass  " : "one after another", g ? "guesses" : "plain  ");
        if (joint) go(all, g); else { const double t0 = now(); std::vector<std::string> x; for (Talk * t : all) { go({t}, g); } printf("   -> %.1f tokens/s over all\n", nn * K / (now() - t0)); }
        std::vector<int32_t> now_; for (auto & t : talk) now_.insert(now_.end(), t.out.begin(), t.out.begin() + nn); if (ref.empty()) ref = now_; else if (ref != now_) { bad++; printf("   DIFFERENT ANSWER\n"); } }
    printf("%s\n", bad ? "answers differ" : "the answers are the same words in all modes");
}
