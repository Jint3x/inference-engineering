// Two free sources of speed around the drafter: guesses copied from earlier text, and the choice of how many guesses to check.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

// Finds the last place where the newest 4 tokens stood before. If the answer repeats earlier text (a file that is being edited,
// a tool result that is quoted), the tokens after that place are good guesses and cost nothing.
struct Lookup {
    static constexpr int KEY = 4, KINDS = 5; std::vector<int32_t> text; std::unordered_map<uint64_t, int> last; int at = -1, len = 0;   // text[at] matches the newest token, len: how many tokens match
    float right[KINDS] = {0.45f, 0.6f, 0.8f, 0.9f, 0.96f};   // how often one guess is right, by length of the match
    static int kind(int n) { return n < 6 ? 0 : n < 9 ? 1 : n < 16 ? 2 : n < 32 ? 3 : 4; }
    uint64_t key(int i) const { uint64_t h = 1469598103934665603ull; for (int k = 0; k < KEY; k++) h = (h ^ (uint32_t) text[i - k]) * 1099511628211ull; return h; }
    void clear() { text.clear(); last.clear(); at = -1; len = 0; }
    void push(int32_t t) {
        text.push_back(t); const int i = text.size() - 1; if (at >= 0 && text[at + 1] == t) { at++; len++; } else { at = -1; len = 0; }
        if (i + 1 < KEY) return; auto & p = last.try_emplace(key(i), -1).first->second;
        if (at < 0 && p >= 0) { int n = 0; while (n < 64 && p - n >= 0 && text[p - n] == text[i - n]) n++; if (n >= KEY) { at = p; len = n; } }
        p = i;
    }
    int guess(int most, int32_t * out) const { if (at < 0) return 0; int n = 0; while (n < most && at + 1 + n < (int) text.size()) { out[n] = text[at + 1 + n]; n++; } return n; }
    float sure() const { return at < 0 ? 0 : right[kind(len)]; }
    void seen(int was, int checked, int hits) { float & p = right[kind(was)]; for (int i = 0; i < checked && i <= hits; i++) p += 0.03f * ((i < hits) - p); p = std::min(p, 0.99f); }
};

// Decides how many guesses are worth checking. A pass with more words takes longer, because the words use different experts.
struct Pace {
    static constexpr int MOST = 24; static constexpr double EDGE = 1.3;
    double one = 25, draft = 6, edge = EDGE; int skip = 0;   // milliseconds of a pass with one word and of one draft; edge: how much faster drafting has been lately
    // Time of a pass with M words after n earlier ones, in passes with one word. The shape is measured (bench passes) and stays the
    // same when the machine slows down, so only `one` is learned: a single slow pass then says nothing about its number of words.
    static double shape(int M, int n) {
        static constexpr double c[11] = {0, 1, 1.46, 1.78, 2.12, 2.47, 2.78, 3.08, 3.28, 3.6, 3.9};
        return (M <= 10 ? c[M] : c[10] + 0.25 * (M - 10)) + n * (1.6e-5 + 0.8e-5 * M);
    }
    double cost(int M, int n) const { return one * shape(M, n); }
    int pick(const float * sure, int most, int n, double extra, double * rate = nullptr) const {   // most words per millisecond; extra: time already spent on guessing
        double p = 1, e = 1, best = 1 / (cost(1, n) + extra); int take = 0;
        for (int k = 1; k <= most; k++) { p *= sure[k - 1]; e += p; const double r = e / (cost(k + 1, n) + extra); if (r > best) { best = r; take = k; } }
        if (rate) *rate = best;
        return take;
    }
    bool worth_it() { if (skip > 0) { skip--; return false; } return true; }
    void seen(int M, int n, int words, double ms, double draft_ms) {
        one += 0.1 * (std::min(3 * one, ms / shape(M, n)) - one); if (draft_ms <= 0) return;
        draft += 0.1 * (draft_ms - draft); edge += 0.05 * (words * cost(1, n) / (ms + draft_ms) - edge); if (edge < 0.95) { skip = 24; edge = 1.1; }
    }
};
