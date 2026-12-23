# ik_llama.cpp against the patched llama.cpp, outside Kaggle (2026-12-23)

Cloud container, 4 cores, all builds limited to AVX2, 4 threads, LFM3-1.7B QAD-Q4_0, 256-token prompt, 64 generated.
Tokens per second. The builds took turns, two rounds of two repeats each.

| Build | Prefill | Decode |
|---|---|---|
| llama.cpp 4ad6576 | 69.6, 71.8 | 18.0, 18.1 |
| llama.cpp 4ad6576 with `avx2-kernels.patch` (steps 1 and 2) | 110.2, 110.6 | 28.8, 28.9 |
| ik_llama.cpp 025ea70, `-rtr 1` | 112.2, 125.4 | 22.3, 20.9 |

The patched llama.cpp decodes about a third faster than the fork here. The fork is level or a little ahead on prefill.
