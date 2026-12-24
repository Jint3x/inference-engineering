// cache TRACE: share of expert reads that a cache of a given size answers, for one word at a time, with different rules what to throw out
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
int main(int, char ** v) {
    std::vector<uint8_t> t; { FILE * f = fopen(v[1], "rb"); uint8_t b[432]; while (fread(b, 432, 1, f)) t.insert(t.end(), b, b + 432); fclose(f); } const int W = t.size() / 432, N = 4320, S = W / 4;   // the first quarter only warms up
    std::vector<int> seq; seq.reserve(t.size()); for (int w = 0; w < W; w++) for (int l = 0; l < 27; l++) for (int i = 0; i < 16; i++) seq.push_back(l * 160 + t[(size_t) (w * 27 + l) * 16 + i]);
    std::vector<int> nxt(seq.size()); { std::vector<int> last(N, 1 << 30); for (size_t i = seq.size(); i--;) { nxt[i] = last[seq[i]]; last[seq[i]] = i; } }
    printf("%s, %d words\ncache   last use  often+recent  fixed best  perfect\n", v[1], W); const size_t s0 = (size_t) S * 432;
    for (int pc : {10, 25, 50, 75, 90}) { const int C = N * pc / 100; double hit[4] = {}; for (int rule = 0; rule < 4; rule++) {
            std::vector<double> val(N, 0); std::vector<char> in(N, 0); int used = 0; std::vector<double> freq(N, 0), seen(N, 0); long h = 0;
            if (rule == 2) { for (size_t i = 0; i < s0; i++) freq[seq[i]]++; std::vector<int> o(N); for (int i = 0; i < N; i++) o[i] = i; std::sort(o.begin(), o.end(), [&](int a, int b) { return freq[a] > freq[b]; }); for (int i = 0; i < C; i++) in[o[i]] = 1; }
            for (size_t i = 0; i < seq.size(); i++) { const int e = seq[i]; if (i >= s0) h += in[e]; if (rule == 2) continue;
                if (rule == 1) { const double half = 432 * 128; freq[e] = freq[e] * std::exp2((seen[e] - i) / half) + 1; seen[e] = i; }
                val[e] = rule == 0 ? i : rule == 1 ? std::log2(freq[e]) + i / (432. * 128) : -(double) nxt[i];
                if (!in[e]) { if (used == C) { int w = -1; for (int k = 0; k < N; k++) if (in[k] && k != e && (w < 0 || val[k] < val[w])) w = k; if (rule == 3 && val[w] >= val[e]) continue; in[w] = 0; } else used++; in[e] = 1; } }
            hit[rule] = 100. * h / (seq.size() - s0); }
        printf("%3d %%  %7.1f %%  %9.1f %%  %8.1f %%  %6.1f %%\n", pc, hit[0], hit[1], hit[2], hit[3]); fflush(stdout); }
}
