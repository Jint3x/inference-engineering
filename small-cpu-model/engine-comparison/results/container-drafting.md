# Drafting with ik_llama.cpp, checked outside Kaggle (2026-12-23)

Cloud container, 4 cores, ik_llama.cpp 025ea70 built for AVX2 only, `-rtr`, 4 threads, greedy. Tokens per second from
`llama-server`, for two short prompts (a time sum, and a Python function). One run each, so small differences mean little.

| Model and drafter | Longest draft | Prompt 1 | Prompt 2 | Drafted tokens accepted |
|---|---:|---:|---:|---|
| LFM3-1.7B QAD-Q4_0, no drafter | | 22.6 | 24.6 | |
| + DFlash2 Q4_0 | 2 | 22.8 | 17.8 | 77%, 63% |
| + DFlash2 Q4_0 | 4 | 22.6 | 18.0 | 63%, 52% |
| + DFlash2 Q4_0 | 7 | 18.9 | 14.8 | 45%, 35% |
| Nanbeige4.3-3B Q4_0 + DFlash2 Q4_K_M | 4 | 7.8 | 7.6 | 52%, 52% |
| Nanbeige4.3-3B Q4_0 + DFlash2 Q4_K_M | 7 | 7.7 | 6.4 | 41%, 35% |

LFM3 answers were cut at 250 tokens and Nanbeige answers at 160. Nanbeige was not run on the server without a drafter;
`llama-bench` gives it 7.3 decode.

No clear gain for either model. What the timings show:

- One draft takes about as long as decoding a normal token: 32 ms against 44 ms for LFM3 (longest draft 2), and
  133 ms against 137 ms for Nanbeige (longest draft 7).
- LFM3 has convolution state. In the fork's source, a partly rejected draft restores a checkpoint and decodes the
  accepted tokens again. `--spec-ckpt-mode per-step` would avoid that but fails to start on this CPU build.

Speed when several tokens are processed at once (`llama-bench -p N -n 0`), which is what checking a draft relies on:

| Tokens at once | 1 | 2 | 3 | 4 | 5 | 8 | 16 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LFM3-1.7B Q4_0 | 22.9 | 36.9 | 49.8 | 64.7 | 69.1 | 92.6 | 105.3 | 111.5 | |
| Nanbeige4.3-3B Q4_0 | | | | 18.0 | | 28.9 | | | 27.6 |
