# Stock llama.cpp baselines

Ready-made llama.cpp b13368, 4 threads. `bench.py` is the whole Kaggle script: it prints the machine,
runs `llama-bench`, then measures real generations through `llama-server`, plain and with drafters.

Results on an AMD EPYC 7B12, in tokens per second (`results-epyc-7b12.jsonl`). The run had not finished
when this was saved: MiniCPM5, Spark and the drafters are missing.

| Model | Prefill 512 | Prefill 4096 | Decode |
|---|---|---|---|
| LFM3-1.7B QAD-Q4_0 | 57.4 | 53.9 | 23.1 |
| Nanbeige4.3-3B Q4_K_M | 14.5 | 10.6 | 6.2 |

Memory read bandwidth is 19 GB/s on 1 thread and 46 GB/s on 4. LFM3 reads about 1 GB per token,
so memory would allow about 46 tokens per second and computation is part of the limit.

Run it: `kaggle kernels push -p .`, or `python3 bench.py --quick` on any Linux x64 machine.
