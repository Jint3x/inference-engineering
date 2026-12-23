# Qwen4-35B-A3B on Kaggle T4 x2

Goal: run [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as fast as possible on Kaggle's free machine
with two Tesla T4 GPUs (16 GB each, no BF16 or FP8 support), at a quality close to the original model.

**Best llama.cpp results so far** (Q4_K_S, one short measurement each): prefill 1,449 tokens/s with tensor split and
large batches, decode 53 tokens/s without drafting and 57 (prose) to 81 (code) with MTP drafting and layer split.

## Shared rules

- Main version: [GSQ-RCO Q4_K_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), 19.4 GB on the
  GPUs. The n-gram table is kept in main memory: read from disk, it slows everything down. The llama.cpp tests use
  the IQ4_NL table (11.5 GB), because Q8_0 (21.8 GB) and the model don't fit together. The authors of GSQ-RCO advise
  against 4-bit tables for quality, so later quality tests need the Q8_0 one.
- The current focus is the smaller IQ3_XXS version (14.0 GB), to see the highest speed.
- All engines are measured with the same client and prompts, from the client's clock: prompt speed at 512, 4K, 16K
  and 32K tokens, writing speed on a code, a prose and a chat prompt, and 1, 4 and 8 requests at once.

## Experiments

| Folder | Question | State |
|---|---|---|
| [gpu-link](gpu-link/) | How fast do the two GPUs exchange data? | done: 9.9 GB/s, 26 µs for a small copy |
| [llamacpp-build](llamacpp-build/) | llama.cpp built for the T4, with NCCL | works on two T4s |
| [llamacpp-split-modes](llamacpp-split-modes/) | Which way of splitting the model over two GPUs is fastest? | first round done |
| [llamacpp-one-copy-per-gpu](llamacpp-one-copy-per-gpu/) | Is one full copy per GPU better than a split? | running |

`tools/` holds code that several experiments share.
