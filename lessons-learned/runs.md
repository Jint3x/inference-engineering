# Runs

Times are UTC. Runs are named after their Kaggle notebook and version. The notebooks are private. "Project storage" is
the project's shared folder, which is not on GitHub.

## GPU runs (T4 x2)

| Run | When (2026-12-23) | What it was for | What happened | More |
|---|---|---|---|---|
| `qwen4-gpu-link` v1, v2, v3 | 08:34 to 08:54 | speed of the link between the GPUs | never started, cancelled after 6 to 9 minutes. v2 was an unwanted second copy made by our start script | [lesson][k-queue], project storage: `qwen4-35b-a3b/gpu-attempts/part1.md` |
| `qwen4-p2-ninfer` v1, v2 | 08:44 to 08:57 | first NInfer-all test | never started, cancelled after 5 to 8 minutes | [attempts][att] |
| `qwen4-p2-worker` v1, v2, v3 | 09:01 to 09:25 | same, now as a worker session. Tried an older image and no accelerator setting | never started, cancelled after 6 to 7 minutes. The settings made no difference | [attempts][att] |
| `qwen4-p1-run1` v1, v2 | 09:10 to 09:24 | first llama.cpp test | never started, cancelled after 6 to 7 minutes | project storage: `qwen4-35b-a3b/gpu-attempts/part1.md` |
| `qwen4-p2-worker` v4 | queued 09:25, ran 09:50 to about 10:40 | NInfer-all in several setups, then ExLlamaV3 | **first run to start.** NInfer-all numbers are good, but most were taken with the n-gram table on disk. The IQ3_XXS setups and all 9 ExLlamaV3 setups failed. Log came back empty | [results][nin], [saved log][ninlog], [lesson: table][g-table], [lesson: empty log][k-log] |
| `qwen4-p1-run1` v3 | queued 09:29, ran 09:54 to 10:34 | GPU link, then llama.cpp split modes | the link test is valid. llama.cpp ran on the CPU by mistake (9 tokens/s prefill), so it was stopped | [link results][link], [lesson][g-cpu], project storage: `qwen4-35b-a3b/part1-logs/` |
| `qwen4-p1-worker` v1 | queued 10:38, running since 11:05 | llama.cpp: 14 split and drafting setups, then one copy per GPU, then IQ3_XXS | 13 of 14 setups worked, `tensor-dflash7` crashed. Still running at the last update | [results][split], [lesson: crash][g-dflash] |
| `qwen4-p2-worker` v5 | queued 11:21, running since 11:42 | the best NInfer-all setups three times, IQ3_XXS copies, ExLlamaV3 again | still running at the last update. Drafting is much faster with the table in memory | [queue][p2q], [lesson][m-reverse] |

## CPU runs for the GPU work

| Run | What it was for | What happened | More |
|---|---|---|---|
| `qwen4-llamacpp-build` v1 | build llama.cpp for the T4 with NCCL | failed after 4 minutes: `nvml.h` missing | [build notes][build] |
| `qwen4-llamacpp-build` v2 | same | worked, about 45 minutes. The programs need `libcuda.so.1`, so they start only on GPU machines | [build notes][build], [lesson][g-build] |
| `qwen4-p1-dry-run` v1 | try the llama.cpp script without a GPU | failed: `nvidia-smi` does not exist on CPU machines | [lesson][k-cpu] |
| `qwen4-p1-dry-run` v2, v5 | same, fixed | worked. v5 showed that the smaller n-gram table loads with `--ple` | project storage: `qwen4-35b-a3b/part1-logs/` |
| `qwen4-p2-worker-cpu` v1 | test the worker's downloads and installs | stopped on purpose at 09:24 | [worker][worker] |
| `qwen4-p2-iq3xxs` v1 | convert IQ3_XXS for NInfer-all | failed in the converter: Python package `gguf` missing | [lesson][g-gguf] |
| `qwen4-p2-iq3xxs` v2 | same, with `gguf` installed | worked | [script][conv] |

## Small models on CPU

| Run | Machine | What it was for | What happened | More |
|---|---|---|---|---|
| `cpu-p1-baselines` v1 | EPYC 7B12 | stock llama.cpp, four models, with and without drafters | worked. LFM3 fastest at 23.1 tokens/s, every drafter slower than none | [results][base] |
| `cpu-p1-avx2-kernel` | Broadwell | first rewritten kernel (Q4_0) against stock | worked. LFM3 15.0 to 19.4 tokens/s | [results][avx] |
| `cpu-p2-engines` v1 | Broadwell | five engines on the same models | worked, except one answer check: a reused port was still blocked | [results][eng], [lesson][c-port] |
| `cpu-p1-tuned` v1, v2 | - | both rewritten kernels against stock, three models | no results: time limits of 60 and 40 seconds, set by mistake | [lesson][k-timeout] |
| `cpu-p1-tuned` v3 | Broadwell | same, with a 3-hour limit | finished. LFM3 12.2 to 14.9 tokens/s, MiniCPM5 7.3 to 8.3 with the fast file, which loses more quality than the official one | [lesson][c-fast], notebook log |
| `cpu-p2-agent-check` v1 | Broadwell | 20 agent-style tasks on three models | LFM3 solved 16 of 20 in its first round. MiniCPM5 and Nanbeige still to come at the last update | [tasks][agent], [lesson][c-coding] |

[att]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/gpu-worker/attempts.md
[nin]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/ninfer-all/README.md
[ninlog]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/ninfer-all/logs/worker-v4-first-pass.log
[p2q]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/gpu-worker/queue.txt
[worker]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/gpu-worker/README.md
[conv]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/ninfer-all/convert_gguf.py
[link]: https://github.com/Jint3x/inference-engineering/blob/99c6191/qwen4-35b-a3b/gpu-link/README.md
[split]: https://github.com/Jint3x/inference-engineering/blob/99c6191/qwen4-35b-a3b/llamacpp-split-modes/README.md
[build]: https://github.com/Jint3x/inference-engineering/blob/99c6191/qwen4-35b-a3b/llamacpp-build/README.md
[base]: https://github.com/Jint3x/inference-engineering/blob/bdd2e22/small-cpu-model/llama-cpp-baselines/README.md
[avx]: https://github.com/Jint3x/inference-engineering/blob/bdd2e22/small-cpu-model/avx2-kernels/README.md
[eng]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/engine-comparison/README.md
[agent]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/agent-check/README.md
[k-queue]: kaggle.md#t4-x2-runs-start-after-21-to-26-minutes-in-the-queue
[k-log]: kaggle.md#a-finished-run-can-have-an-empty-log
[k-cpu]: kaggle.md#what-kaggles-machines-lack
[k-timeout]: kaggle.md#cancelled-can-mean-that-the-time-limit-was-too-short
[g-table]: gpu-two-t4.md#the-n-gram-table-must-be-in-memory
[g-cpu]: gpu-two-t4.md#llamacpp-silently-ran-on-the-cpu-ld_library_path-was-overwritten
[g-dflash]: gpu-two-t4.md#what-does-not-work-together
[g-build]: gpu-two-t4.md#building-and-packing-engines
[g-gguf]: gpu-two-t4.md#building-and-packing-engines
[m-reverse]: measuring.md#one-slow-part-can-reverse-a-comparison
[c-port]: cpu-small-models.md#give-every-server-its-own-port
[c-fast]: cpu-small-models.md#the-fast-minicpm5-file-costs-quality
[c-coding]: cpu-small-models.md#lfm3-handles-tools-but-not-coding
