# Qwen4-35B-A3B on Kaggle T4 x2

Goal: run [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as fast as possible on Kaggle's free machine
with two Tesla T4 GPUs (16 GB each, no BF16 or FP8 support), at a quality close to the original model.

**Best result so far:** none yet. GPU runs submitted to Kaggle on 2026-12-23 stayed in its queue.

## Shared rules

- Main version: [GSQ-RCO Q4_K_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), 19.4 GB on the
  GPUs. The n-gram table (21.8 GB) stays on disk.
- All engines are measured with the same client and prompts, from the client's clock: prompt speed at 512, 4K, 16K
  and 32K tokens, writing speed on a code, a prose and a chat prompt, and 1, 4 and 8 requests at once.

## Experiments

| Folder | Question | State |
|---|---|---|
| [gpu-link](gpu-link/) | How fast do the two GPUs exchange data? | waiting for a GPU |
| [llamacpp-build](llamacpp-build/) | llama.cpp built for the T4, with NCCL | building |
| [llamacpp-split-modes](llamacpp-split-modes/) | Which way of splitting the model over two GPUs is fastest? | waiting for a GPU |
| [llamacpp-one-copy-per-gpu](llamacpp-one-copy-per-gpu/) | Is one full copy per GPU better than a split? | waiting for a GPU |

`tools/` holds code that several experiments share.
