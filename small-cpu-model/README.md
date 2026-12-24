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

**In a cloud container** (4 cores of a Xeon with AVX-512, VNNI and AMX), one patched build, three rounds taking turns:

| Model | Prefill 512 | Decode 128 |
|---|---|---|
| LFM3-1.7B | 196 to 248 | 31 to 34 |
| MiniCPM5-15B-A2.5B | 115 to 119 | 21 to 22, later 26 to 27 with faster memory reads |
| Nanbeige4.3-3B | 42 to 45 | 8.6 to 8.8 |

MiniCPM5 was chosen on 2026-12-23 for further work, and CPU experiments moved from Kaggle to these containers.

## Experiments

- `llama-cpp-baselines/`: stock llama.cpp on the models above, with and without drafters
- `avx2-kernels/`: faster Q4_0 and Q6_K kernels for CPUs that have AVX2 but not VNNI
- `avx512-kernels/`: the same kernels for AVX-512 with VNNI, faster memory reads, and the three models side by side
- `engine-comparison/`: ik_llama.cpp, OpenVINO, ONNX Runtime and LiteRT-LM against llama.cpp, and drafting in ik_llama.cpp
- `agent-check/`: 20 agent-style tasks. Solved in two passes: MiniCPM5 36 of 40, LFM3 35, Nanbeige 31 in about three times
  the time
- `other-engines/`: MiniCPM5 on ik_llama.cpp with drafting, better attention and agent conversations, compared with OpenVINO and SGLang
- `llama-cpp-speed/`: MiniCPM5 as fast as possible in llama.cpp on AVX-512: new kernels, attention for long conversations, and
  drafting that doesn't change answers
- `custom-engine/`: an engine and quantizer written only for MiniCPM5 on AVX-512 and AMX: 33 to 42 tokens per second in good hours,
  50 to 67 with guesses on code, thinking and file edits, at slightly less quality loss than the official 4-bit file
- `library-techniques/`: 40 published techniques tried on the custom engine, how they get along with what it has, and the ten most
  interesting ones in plain language
- `new-algorithm-search-guessing/`: search for an unpublished algorithm around guessing and long conversations. None found in fifteen ideas, but a drafter that looks back over
  the newest 6,144 words only makes agent conversations about 6 to 16 % faster.
- `new-algorithm-search-weights/`: search for an unpublished algorithm around the weights the custom engine reads. None found in seven ideas,
  but exact changes that make short tool results read about a third faster
- `new-algorithm-search-ssd/`: search for an unpublished algorithm on the way from the SSD to memory. None found in nine ideas, but after a container wakes,
  writing the model file again makes reading it about 4 times faster
- `new-algorithm-search-ram/`: search for an unpublished algorithm between RAM and CPU. Thirteen ideas, one not found elsewhere: threads nap in turns until no two share a physical core.
  It brings back about 30 % in answers that are hit, on one of three containers
- `streaming-from-ram/`: can weights reach the CPU faster by order, placement or parallel reads? Hardly, each core gets about 15 GB/s in any order.
- `streaming-from-ssd/`: how fast the model gets from the SSD into memory. Loading takes 3 instead of 16 seconds with a file in the memory layout and parallel
  direct reads, and what it would cost to keep only half of the experts in memory
- `new-algorithm-search-format/`: search for a new storage format that streams faster from RAM and SSD. Fifteen ideas, no clear gain on our CPUs. Five were not found in the literature
  so far in at least one form, and one of them may suit two GPUs
- `cleaner-test/`: a second, more accurate copy that repairs what the 4-bit model remembers of the newest words, simulated on a CPU. It removes about a third of the
  quality loss in long agent runs, but about 10 % more bytes per word should do the same
