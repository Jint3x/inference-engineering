# Measuring speed

Run names are explained in [runs.md](runs.md).

## One slow part can reverse a comparison

NInfer-all, Q4_K_S, tensor split, decode in tokens/s:

| | Code | Prose | Chat | Run |
|---|---|---|---|---|
| no drafting, table on disk | 54.6 | 53.1 | 52.1 | `qwen4-p2-worker` v4 |
| MTP 3, table on disk | 87.6 | 46.7 | 49.0 | v4 |
| no drafting, table in memory | 69.9 | 69.7 | 69.7 | v5 |
| MTP 3, table in memory | 130.3 | 78.9 | 92.7 | v5 |

With the table on disk, drafting looked harmful for prose and chat. It isn't. The share of accepted drafts was almost the same
both times (about 84%, 37% and 52%), so only the reading from disk was different.

- **Do:** remove the known bottleneck first, then compare settings. Repeat old comparisons after fixing one.
- The DFlash 2 numbers from v4 (127 on code, about 50 on prose and chat) have the same problem.
- **Confirmed** for MTP with tensor split. More: [NInfer-all results][nin], v5's notebook log.

## The first server warms the cache for the next one

In `qwen4-p2-worker` v4 the first server read prompts at 163 to 407 tokens/s and the second at 882 to 1,440. That looked
like a win for layer split. All servers got the same prompts, so the second one probably found the table rows it needed
in the file cache.

- **Do:** keep everything in memory, or vary the order, or use new prompts per server.
- The slow first server is **confirmed**, the reason is very likely but was not tested separately.

## Kaggle hands out different CPUs, and the same CPU varies too

LFM3-1.7B with stock llama.cpp b13368 and 4 threads:

| Run | CPU | Decode, tokens/s | Memory read, 4 threads |
|---|---|---|---|
| `cpu-p1-baselines` v1 | AMD EPYC 7B12 | 23.1 | 46 GB/s |
| `cpu-p2-engines` v1 | Intel Broadwell | 15.7 | not measured |
| `cpu-p1-avx2-kernel` | Intel Broadwell | 15.0 | 25 GB/s |
| `cpu-p1-tuned` v3 | Intel Broadwell | 12.2 | 18 GB/s |

- **Do:** run the stock baseline in the same notebook, compare only within one run, and print `lscpu`. **Confirmed.**

## Our own containers promise too much

The first rewritten kernel gave LFM3 +51% decode in a cloud container and +29% on Kaggle. Both kernels together gave
+66% in a container and +22% on Kaggle (`cpu-p1-tuned` v3). The containers have newer processors, even when the build is
limited to AVX2.

- **Do:** use containers to check that something works, and Kaggle for the number. **Confirmed.**

## Accepted drafts are not speed

LFM3 with DFlash 2 accepted 52 to 63% of the drafts on ik_llama.cpp and still wasn't faster, because making a draft took
32 ms and a normal token 44 ms. Always report both. More: [drafting tests][draft].

## Compare drafting on code, prose and chat separately

Code is by far the easiest to draft. llama.cpp with 3 MTP tokens and layer split writes 81 tokens/s on code, against 50
without drafting, and only 43 on prose. One average, or a test on code only, would hide that. More:
[split modes][split].

## Small habits

- **Repeat before believing small differences.** Most numbers so far are single measurements. One decode test on
  Broadwell gave 16.5, 15.7 and 11.9 in three repeats (`cpu-p2-engines` v1).
- **Report real token counts.** The "512" prompt is 626 tokens in the shared client, and "4096" is 4,408.
- **Read both clocks.** The client measures prefill as time to first token, which includes some overhead. llama-server's
  own timings are saved beside it.
- **A tokens/s number needs its settings:** version of the model, where the table is, split, drafting, prompt type,
  requests at once.

[nin]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/ninfer-all/README.md
[split]: https://github.com/Jint3x/inference-engineering/blob/99c6191/qwen4-35b-a3b/llamacpp-split-modes/README.md
[draft]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/engine-comparison/results/container-drafting.md
