// The engine behind the Python web server (server.py). Talks over stdin and stdout.
// serve MODEL.mcq[,..] WEIGHTS_DIR DRAFT.mcq|- DRAFT.safetensors|- [CONTEXT]
// Request: the byte R, then as int32 the count of prompt tokens, most new tokens, count of stop tokens, temperature * 1000, top-p * 1000, seed; then the prompt, then the stop tokens.
// Answer (int32): each new token; then -1 and prompt tokens, reused tokens, new tokens, passes, guesses, copied, reading in ms, writing in ms.
// env: PARK_MB, memory for the keys and values of other conversations (default 1024, about 34 MB per 1,000 tokens; 0: only the last conversation is kept)
// The byte S while it writes stops the answer. An S that comes too late is ignored.
// The tokens 0 and 1 are never written: they are the characters <s> and </s>, and a chat answer ends with another token. The model spells them
// with plain tokens, so their probability goes to the token that starts that spelling: <s and </.
#include "generate.h"
#include <poll.h>
int PF_ROWS = 2048, PF_COLS = 2048;
static bool get(void * p, size_t n) { auto * b = (char *) p; while (n) { const ssize_t k = read(0, b, n); if (k <= 0) return false; b += k; n -= k; } return true; }
static bool put(const void * p, size_t n) { auto * b = (const char *) p; while (n) { const ssize_t k = write(1, b, n); if (k <= 0) return false; b += k; n -= k; } return true; }
int main(int c, char ** v) {
    if (c < 5) { fprintf(stderr, "serve MODEL WEIGHTS_DIR DRAFT DRAFT_ORIGINAL [CONTEXT]\n"); return 1; }
    Engine e(v[1], v[2], 4, c > 5 ? atoi(v[5]) : 16384); std::unique_ptr<Draft> d; if (strcmp(v[3], "-")) d.reset(new Draft(e, v[3], v[4])); Generator g(e, d.get()); g.room = (size_t) (getenv("PARK_MB") ? atoi(getenv("PARK_MB")) : 1024) << 20; const int32_t ready = -2; put(&ready, 4);
    for (char b; get(&b, 1);) {
        if (b != 'R') continue; int32_t h[6]; if (!get(h, sizeof h)) break; std::vector<int32_t> p(h[0]), stop(h[2]); if (!get(p.data(), p.size() * 4) || !get(stop.data(), stop.size() * 4)) break; Sampler s; s.instead = {{0, 38135}, {1, 352}}; s.temperature = h[3] / 1000.f; s.top_p = h[4] / 1000.f; if (h[5]) s.seed = h[5] * 0x9E3779B97F4A7C15ull;
        int32_t end[9] = {-1}; if (g.read(p)) { g.write(h[1], s, [&](int32_t t) { put(&t, 4); for (int32_t x : stop) if (x == t) return false; pollfd f{0, POLLIN, 0}; if (poll(&f, 1, 0) > 0) { char x; get(&x, 1); return false; } return true; }); }
        const auto & q = g.stats; const int32_t r[8] = {q.prompt, q.reused, q.answer, q.passes, q.guesses, q.copied, (int32_t) (1e3 * q.read_s), (int32_t) (1e3 * q.answer_s)}; memcpy(end + 1, r, sizeof r); put(end, sizeof end);
    }
}
