// bench MODEL.mcq WEIGHTS_DIR speed TOKENS N_PROMPT N_NEW       reading and writing speed, greedy
// WIDTHS=4,4,4,3,3,4,4,4 picks the bits of each part if the file holds several. PF: prefetch distance. THREADS.
// bench MODEL.mcq WEIGHTS_DIR eval NAME SEQ [CHUNKS]            loss against NAME.hidden from the original weights
#include "generate.h"
int PF_ROWS = 2048, PF_COLS = 2048;
static double now() { timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + 1e-9 * s.tv_nsec; }
int main(int c, char ** v) {
    if (getenv("PF")) PF_ROWS = PF_COLS = atoi(getenv("PF")); const int T = getenv("THREADS") ? atoi(getenv("THREADS")) : 4;
    double t0 = now(); Engine e(v[1], v[2], T, getenv("CONTEXT") ? atoi(getenv("CONTEXT")) : 8192, Widths(getenv("WIDTHS"))); printf("loaded in %.1f s, %.3f GB read per token\n", now() - t0, e.bytes_per_token / 1e9);
    if (getenv("DROP")) e.drop = atof(getenv("DROP")); const std::string mode = v[3]; if (mode == "save") { e.save_ready(v[4]); return 0; }   // bench MODEL WEIGHTS_DIR save OUT.ready: then "bench OUT.ready - ..." starts in about 3 s
    float * lg = (float *) big_alloc(VOCAB * 4);
    if (mode == "speed") {
        auto tok = read_tokens(v[4]); const int np = atoi(v[5]), nn = atoi(v[6]);
        for (int r = 0; r < 3; r++) {
            t0 = now(); for (int i = 0; i < np; i += MAX_BATCH) e.forward(tok.data() + i, std::min(MAX_BATCH, np - i), i); double tp = now() - t0; int last = (np - 1) % MAX_BATCH; e.logits(e.hidden + (size_t) last * D, lg);
            std::fill(e.timer.begin(), e.timer.end(), 0); std::vector<int> out; t0 = now(); int next = std::max_element(lg, lg + VOCAB) - lg;
            for (int i = 0; i < nn; i++) { out.push_back(next); e.forward(&next, 1, np + i); e.logits(e.hidden, lg); next = std::max_element(lg, lg + VOCAB) - lg; }
            const double td = now() - t0; printf("prompt %d: %.1f tokens/s   answer %d: %.2f tokens/s (%.1f GB/s; ms per token: attention %.1f, experts %.1f, output layer %.1f)\n", np, np / tp, nn, nn / td, e.bytes_per_token * nn / td / 1e9, 1e3 * e.timer[0] / nn, 1e3 * e.timer[1] / nn, 1e3 * e.timer[2] / nn); fflush(stdout);
            if (r == 0) { printf("first tokens:"); for (int i = 0; i < std::min(nn, 24); i++) printf(" %d", out[i]); puts(""); }
        }
    } else if (mode == "write") {   // bench MODEL.mcq WEIGHTS_DIR write PROMPTS OUT.bin N_NEW SECONDS: samples answers (temperature 0.9, top-p 0.95), saves prompt + answer
        auto file = read_tokens(v[4]); FILE * o = fopen(v[5], "ab"); const int nn = atoi(v[6]); const double limit = now() + atof(v[7]); uint64_t seed = 88172645463325252ull; const int32_t * p = file.data() + 1; long total = 0; e.margin = 14; t0 = now();
        for (int q = 0; q < file[0] && now() < limit; q++) {
            const int np = *p++; std::vector<int32_t> s(p, p + np); p += np; if (np + nn > e.max_ctx || (getenv("FROM") && q < atoi(getenv("FROM")))) continue; for (int i = 0; i < np; i += MAX_BATCH) e.forward(s.data() + i, std::min(MAX_BATCH, np - i), i); const float * h = e.hidden + (size_t) ((np - 1) % MAX_BATCH) * D;
            for (int i = 0; i < nn; i++) {
                e.logits(h, lg); const float mx = *std::max_element(lg, lg + VOCAB); std::vector<std::pair<float, int>> c; double all = 0; for (int k = 0; k < VOCAB; k++) if (lg[k] > mx - 14) { const float x = std::exp((lg[k] - mx) / 0.9f); c.push_back({x, k}); all += x; }
                std::sort(c.rbegin(), c.rend()); double cum = 0; size_t m = 0; while (m < c.size() && cum < 0.95 * all) cum += c[m++].first; seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; double u = (seed >> 11) * 0x1p-53 * cum; size_t k = 0; while (k + 1 < m && (u -= c[k].first) > 0) k++;
                const int32_t t = c[k].second; s.push_back(t); total++; if (t == 1 || t == 130073) break; e.forward(&t, 1, s.size() - 1); h = e.hidden;
            }
            const int32_t head[2] = {(int32_t) s.size(), np}; fwrite(head, 4, 2, o); fwrite(s.data(), 4, s.size(), o); fflush(o); printf("%d: %d + %zu tokens, %.1f tokens/s written so far\n", q, np, s.size() - np, total / (now() - t0)); fflush(stdout);
        }
    } else if (mode == "tune") {   // fetch distances, taking turns so that all see the same moments: bench ... tune ROUNDS
        struct Set { int wr, pr, wc, pc, help = 1; }; std::vector<Set> s; if (c > 6) { for (int h : {0, 1}) for (int w : {1, 2, 4}) s.push_back({w, 1024, 1, 2048, h}); } else { for (int w : {1, 2, 4}) for (int p : {512, 1024, 2048}) s.push_back({w, p, 1, 2048}); for (int w : {1, 2, 4}) for (int p : {512, 1024, 2048}) if (w > 1 || p != 2048) s.push_back({1, 2048, w, p}); s.push_back({2, 1024, 2, 1024}); s.push_back({4, 1024, 4, 1024}); s.push_back({4, 512, 4, 512}); s.push_back({4, 1024, 2, 1024}); }
        const int R = atoi(v[4]), M = c > 5 ? atoi(v[5]) : 1; std::vector<std::vector<double>> a(s.size()), f(s.size()); int32_t t[8]; uint32_t seed = 1; int pos = 0;
        for (int r = 0; r < R; r++) for (size_t i = 0; i < s.size(); i++) { WAYS_ROWS = s[i].wr; PF_ROWS = s[i].pr; WAYS_COLS = s[i].wc; PF_COLS = s[i].pc; e.help = s[i].help; for (int k = 0; k < 2; k++) { for (auto & x : t) x = (seed = seed * 1103515245 + 12345) >> 8 & 0xffff; e.timer[0] = e.timer[1] = 0; e.forward(t, M, pos++ % 256); a[i].push_back(1e3 * e.timer[0]); f[i].push_back(1e3 * e.timer[1]); } }
        auto med = [](std::vector<double> x, double q) { std::sort(x.begin(), x.end()); return x[(size_t) (x.size() * q)]; };
        for (size_t i = 0; i < s.size(); i++) printf("%s strips: %d at once, %4d ahead; columns: %d at once, %4d ahead: attention %.1f, experts %.1f, together %.1f ms (best tenth %.1f)\n", s[i].help ? "helping," : "fixed,  ", s[i].wr, s[i].pr, s[i].wc, s[i].pc, med(a[i], .5), med(f[i], .5), med(a[i], .5) + med(f[i], .5), med(a[i], .1) + med(f[i], .1));
    } else if (mode == "passes") {   // bench ... passes TOKENS ROUNDS [START]: time of a pass with M words of real text after START words, sizes taking turns
        auto tok = read_tokens(v[4]); const int sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16}; std::vector<double> ms[17], part[17]; float * z = (float *) big_alloc((size_t) VOCAB * 4 * 17); const int start = c > 6 ? atoi(v[6]) : 0; int at = start; Reader rd(e); for (int i = 0; i < start; i += Reader::MOST) rd.forward(&tok[i], std::min<int>(Reader::MOST, start - i), i);
        for (int r = 0; r < atoi(v[5]); r++) for (int M : sizes) { at = start + (at - start + 37) % 400; e.timer[1] = 0; const double a = now(); e.forward(&tok[at], M, at); e.logits(e.hidden, M, z); ms[M].push_back(1e3 * (now() - a)); part[M].push_back(1e3 * e.timer[1]); }
        for (int M : sizes) { std::sort(ms[M].begin(), ms[M].end()); std::sort(part[M].begin(), part[M].end()); const size_t k = ms[M].size() / 2; printf("%2d words: %.1f ms (experts %.1f), best tenth %.1f\n", M, ms[M][k], part[M][k], ms[M][ms[M].size() / 10]); }
    } else if (mode == "read") {   // the fast reader next to the normal one: bench ... read TOKENS N [START]
        auto tok = read_tokens(v[4]); const int n = std::min<int>(atoi(v[5]), std::min<int>(tok.size(), e.max_ctx)), from = c > 6 ? atoi(v[6]) : 0; Reader r(e); if (!r.ready()) return puts("no AMX here"); std::vector<float> a((size_t) n * D), b((size_t) n * D);
        t0 = now(); if (getenv("REF")) { FILE * f = fopen(getenv("REF"), "rb"); if (!f || fread(a.data(), 4, a.size(), f) != a.size()) return 1; fclose(f); }   // compare with saved states of the original model instead
        else for (int i = 0; i < n; i += MAX_BATCH) { const int m = std::min(MAX_BATCH, n - i); e.forward(&tok[i], m, i); memcpy(&a[(size_t) i * D], e.hidden, (size_t) m * D * 4); } const double ta = now() - t0;
        t0 = now(); if (getenv("NORMAL")) for (int i = 0; i < n; i += MAX_BATCH) { const int m = std::min(MAX_BATCH, n - i); e.forward(&tok[i], m, i); memcpy(&b[(size_t) i * D], e.hidden, (size_t) m * D * 4); }
        else for (int i = from; i < n; i += Reader::MOST) { const int m = std::min<int>(Reader::MOST, n - i); r.forward(&tok[i], m, i); memcpy(&b[(size_t) i * D], r.xn, (size_t) m * D * 4); } const double tb = now() - t0;
        double worst = 0, d2 = 0, s2 = 0; for (int i = from; i < n; i++) { double d = 0, s = 0; for (int k = 0; k < D; k++) { const double p = a[(size_t) i * D + k], q = b[(size_t) i * D + k]; d += (p - q) * (p - q); s += p * p; } d2 += d; s2 += s; worst = std::max(worst, std::sqrt(d / s)); }
        for (int k = from; k < n; k += 256) { if (n > 4096 && k % 512) continue; double d = 0, s = 0; for (size_t i = (size_t) k * D; i < (size_t) std::min(n, k + 256) * D; i++) d += (a[i] - b[i]) * (a[i] - b[i]), s += a[i] * a[i]; printf("%d:%.3f ", k, std::sqrt(d / s)); } puts("");
        printf("normal %.0f tokens/s, fast %.0f tokens/s; relative difference of the final states %.4f, worst %.4f\n", n / ta, (n - from) / tb, std::sqrt(d2 / s2), worst);
    } else if (mode == "why") {   // token speed next to raw reading and raw arithmetic, taking turns
        std::atomic<long> sink{0}; int32_t t = 1000; int pos = 0;
        for (int r = 0; r < atoi(v[4]); r++) {
            double a = now(); for (int k = 0; k < 5; k++) { t = (t * 7919 + 13) % 100000; e.forward(&t, 1, pos++ % 256); } const double tk = (now() - a) / 5;
            a = now(); const size_t n = (size_t) 1 << 30; e.pool.run([&](int i) { __m512i s = _mm512_setzero_si512(); const uint8_t * p = e.arena + (r % 6) * n + n / 4 * i; for (size_t k = 0; k < n / 4; k += 64) { _mm_prefetch((const char *) p + k + 1024, _MM_HINT_T0); s = _mm512_add_epi64(s, _mm512_load_si512(p + k)); } sink += _mm512_reduce_add_epi64(s); }); const double rd = now() - a;
            a = now(); e.pool.run([&](int) { __m512i x[16]; for (auto & y : x) y = _mm512_set1_epi32(1); const __m512i b = _mm512_set1_epi8(3); for (int k = 0; k < 1000000; k++) for (auto & y : x) y = _mm512_dpbusd_epi32(y, b, b); asm volatile("" : : "m"(x)); }); const double ar = now() - a;
            a = now(); long c = 0; e.pool.run([&](int i) { if (i == 0) for (int k = 0; k < 2000; k++) c++; for (int k = 0; k < 2000; k++) e.pool.barrier(); }); const double br = (now() - a) / 2000;
            a = now(); e.pool.run([&](int i) { uint64_t s = 88172645463325252ull + i; long z = 0; for (int k = 0; k < 200000; k++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; z += e.arena[(s + (z & 1)) % (e.used - 64)]; } sink += z; }); const double lat = (now() - a) / 200000;
            printf("token %.1f ms   reading %.1f GB/s   arithmetic %.2f G/s   barrier %.2f us   random read %.0f ns\n", 1e3 * tk, 1.0737 / rd, 0.016 / ar, 1e6 * br, 1e9 * lat); fflush(stdout);
        }
    } else if (mode == "memory") {   // reading speed of the loaded weights, in pieces of 32 MB
        const size_t piece = 32u << 20, n = e.used / piece; std::vector<double> gb(n); std::atomic<long> sink{0};
        for (int r = 0; r < 2; r++) for (size_t k = 0; k < n; k++) { const double a = now(); e.pool.run([&](int t) { __m512i s = _mm512_setzero_si512(); const uint8_t * p = e.arena + k * piece + piece / 4 * t; for (size_t i = 0; i < piece / 4; i += 64) { _mm_prefetch((const char *) p + i + 1024, _MM_HINT_T0); s = _mm512_add_epi64(s, _mm512_load_si512(p + i)); } sink += _mm512_reduce_add_epi64(s); }); gb[k] = piece / (now() - a) / 1e9; }
        double s = 0; for (double g : gb) s += 1 / g; printf("weights read at %.1f GB/s; by piece:", n / s); for (size_t k = 0; k < n; k += 4) printf(" %.0f", gb[k]); puts("");
    } else if (mode == "agree") {   // the same tokens one by one and M at a time must give the same states
        auto tok = read_tokens(v[4]); const int n = 120; std::vector<float> a((size_t) n * D); for (int nl : {1, 2, 3, 6, 12, 28}) { e.n_layers = nl; printf("%d layers\n", nl);
        for (int i = 0; i < n; i++) { e.forward(&tok[i], 1, i); memcpy(&a[(size_t) i * D], e.hidden, D * 4); }
        for (int M : {1, 2, 8}) { double err = 0, all = 0, worst = 0; for (int i = 0; i < n; i += M) { const int m = std::min(M, n - i); e.forward(&tok[i], m, i); for (int k = 0; k < m; k++) { double d = 0, s = 0; for (int j = 0; j < D; j++) { const double x = a[(size_t) (i + k) * D + j], y = e.hidden[(size_t) k * D + j]; d += (x - y) * (x - y); s += x * x; } err += d; all += s; worst = std::max(worst, d / s); } } printf("%d at a time: relative difference %.2g, worst token %.2g\n", M, std::sqrt(err / all), std::sqrt(worst)); } }
    } else if (mode == "answer") {   // bench ... answer PROMPTS N_NEW DRAFT.mcq|- DRAFT.safetensors|- [ROUNDS]: greedy answers the way the server writes them, with the speed of single tokens measured in between. env: ONLY, OUT, NO_COPY, GUESSES
        auto file = read_tokens(v[4]); const int nn = atoi(v[5]), rounds = c > 8 ? atoi(v[8]) : 1; const std::string only = getenv("ONLY") ? "," + std::string(getenv("ONLY")) + "," : ""; std::unique_ptr<Draft> d; if (strcmp(v[6], "-")) { d.reset(new Draft(e, v[6], v[7])); printf("drafter: %.3f GB read per guess\n", d->bytes / 1e9); }
        Generator g(e, d.get()); g.copy = !getenv("NO_COPY"); if (getenv("GUESSES")) g.most = atoi(getenv("GUESSES")); FILE * o = getenv("OUT") ? fopen(getenv("OUT"), "wb") : nullptr; double all_s = 0, all_one = 0; long all_n = 0;
        for (int r = 0; r < rounds; r++) { const int32_t * p = file.data() + 1; for (int q = 0; q < file[0]; q++) {
            const int np = *p++; std::vector<int32_t> tk(p, p + np), out; p += np; if (!only.empty() && only.find("," + std::to_string(q) + ",") == std::string::npos) continue; g.have.clear(); if (!g.read(tk)) continue; int step = 0, ones = 0; double one = 0; if (d) d->time = 0; std::vector<double> t0s = e.timer;
            g.between = [&](int pos) { if (step++ % 8) return; const auto keep = e.timer; const int32_t any = tk[(step * 7 + 3) % np]; const double a = now(); e.forward(&any, 1, pos); e.logits(e.hidden, lg); one += now() - a; ones++; e.timer = keep; };
            Sampler s; g.write(nn, s, [&](int32_t t) { out.push_back(t); return t != 1 && t != 130073; }); const auto & k = g.stats; const double n = k.answer, ps = k.passes; all_s += k.answer_s; all_n += n; all_one += one / ones * n;
            printf("prompt %d: read %d at %.0f tokens/s; %.0f new: %.1f tokens/s one by one, %.1f with guesses (%.2fx); %.2f per pass, %.2f guesses, %d copied; ms per pass: attention %.1f, experts %.1f, output %.1f, drafter %.1f, all %.1f\n", q, np, np / k.read_s, n, ones / one, n / k.answer_s, n / k.answer_s * one / ones, n / ps, k.guesses / ps, k.copied, 1e3 * (e.timer[0] - t0s[0]) / ps, 1e3 * (e.timer[1] - t0s[1]) / ps, 1e3 * (e.timer[2] - t0s[2]) / ps, d ? 1e3 * d->time / ps : 0, 1e3 * k.answer_s / ps); fflush(stdout);
            if (getenv("COSTS")) { printf("  believed ms for 1.. words:"); for (int m = 1; m < 10; m++) printf(" %.0f", g.pace.cost(m, np)); printf("  draft %.1f\n", g.pace.draft); }
            if (o) { const int32_t len = out.size(); fwrite(&len, 4, 1, o); fwrite(out.data(), 4, len, o); } } }
        printf("all: %.1f tokens/s with guesses, %.1f one by one\n", all_n / all_s, all_n / all_one); if (o) fclose(o);
    } else {
        std::string name = v[4]; std::vector<int32_t> mask; if (FILE * f = fopen((name + ".mask").c_str(), "rb")) { fclose(f); mask = read_tokens((name + ".mask").c_str()); } std::unique_ptr<Reader> fast; if (getenv("FAST")) fast.reset(new Reader(e)); const int L = atoi(v[5]); auto tok = read_tokens((name + ".bin").c_str()); int ch = tok.size() / L; if (c > 6) ch = std::min(ch, atoi(v[6])); std::vector<float> ref((size_t) ch * L * D); FILE * f = fopen((name + ".hidden").c_str(), "rb"); if (!f || fread(ref.data(), 4, ref.size(), f) != ref.size()) return 1; fclose(f);
        constexpr int B = 16; float * z0 = (float *) big_alloc((size_t) B * VOCAB * 4), * z = (float *) big_alloc((size_t) B * VOCAB * 4); struct Sum { double kl = 0, kl2 = 0, same = 0, nq = 0, n0 = 0; long n = 0; } sum; std::vector<Sum> part(T); double tf = 0; std::vector<float> hd((size_t) L * D);
        for (int s = 0; s < ch; s++) {
            t0 = now(); if (fast) for (int i = 0; i < L; i += Reader::MOST) { const int m = std::min<int>(Reader::MOST, L - i); fast->forward(&tok[(size_t) s * L + i], m, i); memcpy(&hd[(size_t) i * D], fast->xn, (size_t) m * D * 4); } else for (int i = 0; i < L; i += MAX_BATCH) { const int m = std::min(MAX_BATCH, L - i); e.forward(&tok[(size_t) s * L + i], m, i); memcpy(&hd[(size_t) i * D], e.hidden, (size_t) m * D * 4); } tf += now() - t0;
            std::vector<int> at_; for (int i = mask.empty() ? L / 2 : 0; i < L - 1; i++) if (mask.empty() || mask[(size_t) s * L + i + 1]) at_.push_back(i);   // with a mask: only where the model writes
            std::vector<float> hh(at_.size() * D), rr(at_.size() * D); for (size_t k = 0; k < at_.size(); k++) { memcpy(&hh[k * D], &hd[(size_t) at_[k] * D], D * 4); memcpy(&rr[k * D], &ref[((size_t) s * L + at_[k]) * D], D * 4); }
            for (int i = 0; i < (int) at_.size(); i += B) {
                const int m = std::min<int>(B, at_.size() - i); e.logits(&hh[(size_t) i * D], m, z); const float * r = &rr[(size_t) i * D]; std::atomic<int> at{0};
                e.pool.run([&](int t) {
                    for (int k = VOCAB * (long) t / T; k < VOCAB * (long) (t + 1) / T; k++) for (int j = 0; j < m; j++) z0[(size_t) j * VOCAB + k] = Engine::dot_bf16(e.exact + (size_t) k * D, r + (size_t) j * D);
                    e.pool.barrier();
                    for (int j; (j = at.fetch_add(1)) < m;) {
                        const float * a = z + (size_t) j * VOCAB, * b = z0 + (size_t) j * VOCAB; const int ia = std::max_element(a, a + VOCAB) - a, ib = std::max_element(b, b + VOCAB) - b; double sa = 0, sb = 0, sd = 0;
                        const __m512 ma = _mm512_set1_ps(a[ia]), mb = _mm512_set1_ps(b[ib]); for (int k = 0; k < VOCAB; k += 16) { const __m512 x = _mm512_sub_ps(_mm512_loadu_ps(a + k), ma), y = _mm512_sub_ps(_mm512_loadu_ps(b + k), mb), p = exp_ps(y); sa += _mm512_reduce_add_ps(exp_ps(x)); sb += _mm512_reduce_add_ps(p); sd += _mm512_reduce_add_ps(_mm512_mul_ps(p, _mm512_sub_ps(y, x))); }
                        const double la = a[ia] + std::log(sa), lb = b[ib] + std::log(sb), kl = sd / sb + std::log(sa) - std::log(sb); const int w = tok[(size_t) s * L + at_[i + j] + 1]; Sum & q = part[t]; q.kl += kl; q.kl2 += kl * kl; q.same += ia == ib; q.nq += la - a[w]; q.n0 += lb - b[w]; q.n++;
                    }
                });
            }
            sum = Sum(); for (auto & q : part) { sum.kl += q.kl; sum.kl2 += q.kl2; sum.same += q.same; sum.nq += q.nq; sum.n0 += q.n0; sum.n += q.n; } const double k = sum.kl / sum.n;
            printf("[%d] KL %.4f +- %.4f  same top %.1f%%  perplexity ratio %.4f  (reading %.0f tokens/s)\n", s + 1, k, std::sqrt((sum.kl2 / sum.n - k * k) / sum.n), 100 * sum.same / sum.n, std::exp((sum.nq - sum.n0) / sum.n), (s + 1) * L / tf); fflush(stdout);
        }
    }
}
