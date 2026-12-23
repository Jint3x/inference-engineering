# Qwen4-35B-A3B on two T4s

Run names are explained in [runs.md](runs.md).

## llama.cpp silently ran on the CPU: LD_LIBRARY_PATH was overwritten

In `qwen4-p1-run1` v3 the script set `LD_LIBRARY_PATH` to llama.cpp's own folders. That hid Kaggle's folder with the GPU
driver. llama.cpp gave no error and used the CPU: 9 tokens/s prefill and 3.6 decode. The slowness was first blamed on
the n-gram table, and the session was stopped after 40 minutes.

- **Do:** append to `LD_LIBRARY_PATH`, never replace it.
- **Do:** check GPU memory after the server starts, and stop if it is empty. `tools/llamacpp.py` does both now.
- **Confirmed.** More: [split modes, run 1][split].

## The n-gram table must be in memory

Every token looks up 16 random rows in a table of 11.5 to 21.8 GB. Loading the model pushes the table out of the file
cache, because both together are larger than the 31 GB of memory. NInfer-all, tensor split, prefill in tokens/s:

| Table | 626 tokens | 4,408 | 17,403 | 35,172 |
|---|---|---|---|---|
| on disk, first server | 163 | 214 | 274 | 407 |
| in memory | 1,288 | 1,352 | 1,325 | 1,343 |

- **NInfer-all:** `--ngram-residency ram`. Starting then takes about 4 minutes.
- **llama.cpp:** put the smaller IQ4_NL table (11.5 GB) in `/dev/shm`. The Q8_0 one is too big for its 14 GB.
- **Confirmed** in `qwen4-p2-worker` v4 and v5. More: [NInfer-all][nin].

## unsloth's table file must be passed with --ple

As the model's second file it fails with "invalid split file idx", because it is numbered 0 of 1. Use `--ple FILE`.
**Confirmed** in `qwen4-p1-dry-run` v5.

## Which split is faster depends on the engine

Q4_K_S, no drafting, table in memory:

| Engine | Split | Prefill at about 4K | Decode |
|---|---|---|---|
| NInfer-all | tensor | 1,352 | **69.6** |
| NInfer-all | layers | 1,102 | 56.7 |
| llama.cpp | tensor, NCCL, `-ub 2048` | **1,449** | 52.6 |
| llama.cpp | tensor, NCCL | 1,197 | 53 |
| llama.cpp | layers | 1,414 | 50 |

The two engines used different tables (Q8_0 and IQ4_NL). llama.cpp was **measured once**. More: [NInfer-all][nin],
[split modes][split].

## NCCL is slower than copying directly

A small exchange takes 64 µs with NCCL and 26 µs as a direct copy, and NCCL reaches 4.1 GB/s against 9.9. NInfer-all
measures its options at startup and chose direct writes (15 µs up to about 30 KiB). In llama.cpp, NCCL still helps:
8 to 12% more prefill than its own way without NCCL, and nothing on decode. **Confirmed.** More: [link][link].

## Drafting: what to start from

| Engine | Setting | Code | Prose | Chat | Without drafting |
|---|---|---|---|---|---|
| NInfer-all, tensor split | MTP 3 | 130 | 79 | 93 | 70 |
| llama.cpp, layer split | MTP 1 | 69 | 57 | 60 | 50 |
| llama.cpp, layer split | MTP 3 | 81 | 43 | 57 | 50 |

- In llama.cpp, loading the MTP drafter slows prefill down by 6 to 25%.
- DFlash 2 accepts far fewer drafts in llama.cpp than in NInfer-all on the same code prompt (32% against 66%). NInfer-all
  drops drafts it is unsure of (`--draft-min-p 0.6`), llama.cpp had no such limit. A test with a limit is queued.
  **Open question.**

## What does not work together

| Combination | What happens | Seen in |
|---|---|---|
| llama.cpp b13646, tensor split, DFlash 2 | crash, failed check in `ggml-backend-meta.cpp:587` | `qwen4-p1-worker` v1 |
| NInfer-all, layer split, DFlash 2 | refuses to start: this drafter needs one GPU or tensor split | `qwen4-p2-worker` v4 |
| llama.cpp, tensor split, sampling on the GPU | falls back to the CPU with a warning | source code of b13646 |
| llama.cpp, tensor split without flash attention | error | source code of b13646 |

## Building and packing engines

- **llama.cpp with CUDA and NCCL** needs `cuda-nvml-dev`, or the build stops at `nvml.h` (`qwen4-llamacpp-build` v1).
- That build needs `libcuda.so.1` and starts only on GPU machines. Use the official release to try scripts on a CPU.
- **NInfer-all's converter** needs the Python package `gguf` for quantized files. It fails late, after the downloads
  (`qwen4-p2-iq3xxs` v1). `convert_gguf.py` installs it first.
- **ExLlamaV3** in `qwen4-p2-worker` v4: layer split failed on the read-only home folder. Tensor split did not find the
  n-gram table, probably because of an incomplete download (**guess**, the log is lost). Second try is queued.

## One copy per GPU: what fits

IQ3_XXS uses 14.0 GiB of a T4 in llama.cpp with 8K context and 14.6 GiB with MTP, so there is almost no room for longer
context. Two smaller IQ2_S copies gave the most with 8 requests at once in `qwen4-p2-worker` v4: 207 tokens/s in total,
against 155 for one Q4_K_S split over both. IQ2_S keeps about 95% of the original's benchmark average according to its
model card. The table was on disk, so expect other numbers after a repeat.

[nin]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/ninfer-all/README.md
[split]: https://github.com/Jint3x/inference-engineering/blob/99c6191/qwen4-35b-a3b/llamacpp-split-modes/README.md
[link]: https://github.com/Jint3x/inference-engineering/blob/99c6191/qwen4-35b-a3b/gpu-link/README.md
