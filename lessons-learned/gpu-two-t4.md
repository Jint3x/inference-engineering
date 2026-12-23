# Qwen4-35B-A3B on two T4s

Run names are explained in [runs.md](runs.md). The chosen setup since 2026-12-23: Q4_K_S on NInfer-all, tensor split, one
instance over both cards.

## llama.cpp silently ran on the CPU: LD_LIBRARY_PATH was overwritten

In `qwen4-p1-run1` v3 the script set `LD_LIBRARY_PATH` to llama.cpp's own folders. That hid Kaggle's folder with the GPU
driver. llama.cpp gave no error and used the CPU: 9 tokens/s prefill and 3.6 decode. The slowness was first blamed on
the n-gram table, and the session was stopped after 40 minutes.

It happened again in `qwen4-p2-worker` v6, where NInfer-all stopped because `libcuda.so.1` was missing.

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

- **NInfer-all:** `--ngram-residency ram`, which takes about 4 minutes to start. `fast_start.py` puts the table into memory
  itself and is ready after 66 to 87 seconds. Wait for its ready file: `/health` answers while part of the table is still
  missing, and the output is wrong until then. More: [fast start][fast].
- **llama.cpp:** put the smaller IQ4_NL table (11.5 GB) in `/dev/shm`. The Q8_0 one is too big for its 14 GB.
- **For quality tests** use the Q8_0 or BF16 table. The authors of GSQ-RCO and the table's page advise against 4-bit tables
  with these models. Nobody here has measured the difference.
- **Confirmed** in `qwen4-p2-worker` v4 and v5. More: [NInfer-all][nin].

## unsloth's table file must be passed with --ple

As the model's second file it fails with "invalid split file idx", because it is numbered 0 of 1. Use `--ple FILE`.
**Confirmed** in `qwen4-p1-dry-run` v5.

## Which split is faster depends on the engine

Q4_K_S, no drafting, table in memory:

| Engine | Split | Prefill at about 4K | Decode |
|---|---|---|---|
| NInfer-all | tensor | **1,474** | **69.8** |
| NInfer-all | layers | 1,128 | 56.8 |
| llama.cpp | tensor, NCCL, `-ub 2048` | 1,449 | 52.6 |
| llama.cpp | tensor, NCCL | 1,197 | 53 |
| llama.cpp | layers | 1,414 | 50 |

The two engines used different tables (Q8_0 and IQ4_NL). NInfer-all is the median of three, llama.cpp was
**measured once**. More: [NInfer-all][nin],
[split modes][split].

## NCCL is slower than copying directly

A small exchange takes 64 µs with NCCL and 26 µs as a direct copy, and NCCL reaches 4.1 GB/s against 9.9. NInfer-all
measures its options at startup and chose direct writes (15 µs up to about 30 KiB). In llama.cpp, NCCL still helps:
8 to 12% more prefill than its own way without NCCL, and nothing on decode. **Confirmed.** More: [link][link].

## Drafting: what to start from

One request, table in memory, decode in tokens/s:

| Engine | Setting | Code | Prose | Chat | Without drafting |
|---|---|---|---|---|---|
| NInfer-all, tensor split | DFlash2 6 | **153** | 74 | 77 | 70 |
| NInfer-all, tensor split | MTP 3 | 130 | **79** | **93** | 70 |
| NInfer-all, layer split | MTP 3 | 111 | 70 | 81 | 57 |
| llama.cpp, layer split | MTP 1 | 69 | 57 | 60 | 50 |
| llama.cpp, layer split | MTP 3 | 81 | 43 | 57 | 50 |

- **Drafting helps few requests, not many.** NInfer-all with MTP 3 gives 123, 163 and 189 tokens/s in total for 1, 4 and 8
  requests, and without drafting 68, 152 and 197.
- In llama.cpp, loading the MTP drafter slows prefill down by 6 to 25%.
- **A limit for unsure drafts helps DFlash 2 but not MTP in llama.cpp.** Stopping below a probability of 0.6 took DFlash 2
  from 55 to 61 on code and from 27 to 40 on prose, still behind MTP. The same limit slowed MTP down, to 17 on prose with
  tensor split. The cause was not checked. This answers the open question of the first version of this file.
- NInfer-all is the median of three, llama.cpp was **measured once**. More: [NInfer-all][nin], [split modes][split].

## Two long conversations fit, with 0.5 GiB to spare

The server starts with two windows of 200,704 tokens without drafting, or two of 180,224 with DFlash2. The fuller card
then has about 0.5 GiB left, so nothing else can use the GPUs. In main memory about 26 of 30 GiB are taken.

- The windows were reserved, not filled. Speeds beyond 35,000 tokens are only estimates.
- More: [context limits][ctx], [fast start][fast].

## A smaller file is not faster in llama.cpp

IQ3_XXS (14.0 GB) and Q4_K_S (19.4 GB) decode at the same speed with one request, and UD-Q5_K_XL (27.8 GB) too. IQ3_XXS even
reads prompts 5 to 17% slower at 4K. It only saves memory. `GGML_CUDA_GRAPH_OPT`, sampling on the GPU and the number of
CPU threads change little. **Measured once**, in `qwen4-p1-worker` v1. More: [split modes][split].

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
  n-gram table, probably because of an incomplete download (**guess**, the log is lost). It was dropped before a second try.

## One copy per GPU is for many requests

IQ3_XXS uses 14.0 GiB of a T4 in llama.cpp with 8K context and 14.6 GiB with MTP, so there is almost no room for longer
context. Two copies gave 161 tokens/s in total with 8 requests and 188 with 16, but one request alone is slower than with a
split. In the same test GPU 1 was 7 to 16% faster than GPU 0, cause unknown.

- With NInfer-all, two IQ2_S copies gave 207 with 8 requests (`qwen4-p2-worker` v4, table on disk), close to the 197 of one
  Q4_K_S split over both cards. So one better model over both cards loses little.
- **Measured once.** More: [one copy per GPU][copies], [NInfer-all][nin].

[nin]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/ninfer-all/README.md
[split]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/llamacpp-split-modes/README.md
[link]: https://github.com/Jint3x/inference-engineering/blob/99c6191/qwen4-35b-a3b/gpu-link/README.md
[fast]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/fast-start/README.md
[ctx]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/context-limits/README.md
[copies]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/llamacpp-one-copy-per-gpu/README.md
