# Stock llama.cpp baselines

Ready-made llama.cpp b13368, 4 threads. `bench.py` is the whole Kaggle script: it prints the machine,
runs `llama-bench`, then measures real generations through `llama-server`, plain and with drafters.

AMD EPYC 7B12 (2 cores, 4 threads), tokens per second, all rows in `results-epyc-7b12.jsonl`:

| Model | Prefill 512 | Prefill 4096 | Decode 128 |
|---|---|---|---|
| LFM3-1.7B QAD-Q4_0 | 57.4 | 53.9 | 23.1 |
| MiniCPM5-15B-A2.5B Q4_K_M | 31.1 | 23.3 | 15.3 |
| Spark-X2.6-4B Q4_K_M | 23.4 | 19.7 | 9.4 |
| Nanbeige4.3-3B Q4_K_M | 14.5 | 10.6 | 6.2 |

Drafters, real generations of up to 256 tokens (agent prompt, code prompt):

| Model | Drafter | Agent | Code |
|---|---|---|---|
| LFM3-1.7B | none | 20.7 | 21.8 |
| | DFlash2 Q8_0, 4 tokens | 13.8 | 11.1 |
| | DFlash2 Q8_0, 15 tokens | 8.3 | 5.8 |
| | DSpark Q4_0, 5 tokens | 12.0 | 10.5 |
| Nanbeige4.3-3B | none | 5.3 | 6.0 |
| | DFlash2 Q8_0, 4 tokens | 2.8 | 3.0 |

So on 2 cores every drafter tried here is slower than none. In a 4-core cloud container without the AVX2 limit,
the same drafter took Nanbeige from about 5 to between 7 and 8.

Memory read bandwidth is 19 GB/s on 1 thread and 46 GB/s on 4. LFM3 reads about 1 GB per token,
so memory would allow about 46 tokens per second and computation is part of the limit.

Run it: `kaggle kernels push -p .`, or `python3 bench.py --quick` on any Linux x64 machine.
