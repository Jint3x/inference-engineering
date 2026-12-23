# Qwen4-35B-A3B on Kaggle T4 x2

Goal: run [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as fast as possible on Kaggle's free machine
with two Tesla T4 GPUs (16 GB each, no BF16 or FP8 support), at a quality close to the original model.

**Chosen setup:** Q4_K_S with [NInfer-all](ninfer-all/). With the same version, its best speeds are above llama.cpp's:
153 against 81 tokens/s on code, 79 against 57 on prose, and 197 against 134 in total with 8 requests at once.
[fast_start.py](fast-start/) has its server ready about 75 seconds after a notebook starts.

Best llama.cpp results (tokens/s; single short runs, except IQ3_XXS with 1 request: median of 3):

| | Q4_K_S | IQ3_XXS |
|---|---|---|
| Prefill, 4K prompt | 1,449 (tensor split, large batches) | 1,354 (same) |
| Decode, 1 request, no drafting | 53 (tensor split) | 52 (tensor split) |
| Decode, 1 request, MTP drafting | 81 code, 57 prose (layer split) | 74 code, 56 prose (layer split) |
| Decode, 8 requests, total | 134 (tensor split) | 161 (one copy per GPU) |
| Decode, 16 requests, total | not measured | 188 (one copy per GPU or tensor split) |

## Shared rules

- Main version: [GSQ-RCO Q4_K_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), 19.4 GB on the
  GPUs. The n-gram table is kept in main memory: read from disk, it slows everything down. The llama.cpp tests use
  the IQ4_NL table (11.5 GB), because Q8_0 (21.8 GB) and the model don't fit together. The authors of GSQ-RCO advise
  against 4-bit tables for quality, so later quality tests need the Q8_0 one.
- The smaller IQ3_XXS version (14.0 GB) was tested for the highest speed.
- All engines are measured with the same client and prompts, from the client's clock: prompt speed at 512, 4K, 16K
  and 32K tokens, writing speed on a code, a prose and a chat prompt, and 1, 4 and 8 requests at once.

## Experiments

| Folder | Question | State |
|---|---|---|
| [gpu-link](gpu-link/) | How fast do the two GPUs exchange data? | done: 9.9 GB/s, 26 µs for a small copy |
| [llamacpp-build](llamacpp-build/) | llama.cpp built for the T4, with NCCL | works on two T4s |
| [llamacpp-split-modes](llamacpp-split-modes/) | Which way of splitting the model over two GPUs is fastest? | done: tensor split without drafting, layer split with MTP drafting |
| [llamacpp-one-copy-per-gpu](llamacpp-one-copy-per-gpu/) | Is one full copy per GPU better than a split? | done: yes with 2 to 8 requests at once, not with 1 or 16 |
| [ninfer-all](ninfer-all/) | How fast is NInfer-all, with which split and drafting? | done for Q4_K_S: tensor split, 70 tokens/s without drafting |
| [context-limits](context-limits/) | How much context fits, and how fast are two agents? | mostly estimated: two windows of 200,000 tokens start |
| [fast-start](fast-start/) | How can the server be ready sooner? | done: 66 to 68 s instead of 11 minutes |
| [exllamav3](exllamav3/) | How fast is ExLlamaV3? | dropped: the first try failed, the fixes are untested |

`gpu-worker/` runs several experiments in one GPU session. `bench/` holds the client and server helpers of the
NInfer-all experiments, and `tools/` those of the llama.cpp ones.
