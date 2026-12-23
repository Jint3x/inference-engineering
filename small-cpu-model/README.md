# Fast small model on a CPU

Goal: a small, recent thinking model that is good enough for agent work, running as fast as possible
on Kaggle's CPU-only notebooks. Target: 30 to 40 tokens per second.

**Machines.** Kaggle hands out different ones, so compare numbers only within one run. Seen so far:
AMD EPYC 7B12 (Zen 2) and an Intel Xeon 2.20 GHz (Broadwell). Both have 2 physical cores with 4 threads
and AVX2, without AVX-512 or VNNI. The EPYC one has 31 GB of memory.

**Models** (score: Artificial Analysis Progress Index, read 2026-12-23)

| Model | Released | Score | Notes |
|---|---|---|---|
| Nanbeige4.3-3B | 2026-12-08 | 281 | best at 4B or less, but runs its 22 layers twice per token |
| MiniCPM5-15B-A2.5B | 2026-11-18 | 264 | sparse, about 2.5B active |
| LFM3-1.7B | 2026-10-23 | 230 | fastest; its card advises against complex coding |
| Spark-X2.6-4B | 2026-10-19 | not listed | reference |

**Best so far on Kaggle**, tokens per second:

| Model | EPYC machine, stock llama.cpp | Broadwell machine, stock | Broadwell, patched |
|---|---|---|---|
| LFM3-1.7B | 23.1 | 15.0 | 19.4 |
| MiniCPM5-15B-A2.5B | 15.3 (Q4_K_M) | 9.1 (Q4_0) | 11.2 (Q4_0) |

A later run on a slower Broadwell machine gave LFM3 12.2 stock and 14.9 patched, and MiniCPM5 7.3 (official Q4_K_M,
stock) and 8.3 (a file in the fast formats, patched, with more quality loss). The patches have not run on the EPYC
machine yet. On Broadwell, memory bandwidth alone caps LFM3 at about 23.5.

## Experiments

- `llama-cpp-baselines/`: stock llama.cpp on the models above, with and without drafters
- `avx2-kernels/`: faster Q4_0 and Q6_K kernels for CPUs that have AVX2 but not VNNI
