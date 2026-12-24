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
- With the table in memory, DFlash 2 reached 153 on code, 74 on prose and 77 on chat, against 70 without drafting.
- **Confirmed.** More: [NInfer-all results][nin].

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

- **Do:** measure on the machine that will do the work. For the small CPU models that is now our own container, so its
  numbers count, but they don't carry over to Kaggle. **Confirmed.**

## Our containers change speed within minutes: take variants in turns

Other users share the host. Memory speed in one container swung between 22 and 70 GB/s, and the same setup was up to 1.7
times slower a few minutes later. In another, one build got 15 to 35% faster within an hour without any change.

- **Do:** run A, B, A, B, at least twice each. One before/after pair proves nothing.
- **Do:** for differences below about 10%, use one program that switches between the variants. Two programs in turns said -6%
  and +1% about the same change, because each start gets other memory pages. Switching inside one program for 40 rounds and
  taking the median ratio had a noise of 1 to 2%. Program: `turns.cpp` in our engine's `experiments/`, in project storage.
- **Do:** note the `lscpu` line with every result. After a restart a container can sit on another processor: one had 2.30 GHz on
  2026-12-23 and 2.10 GHz with much faster memory the next day.
- **Do:** run nothing beside a benchmark. While a small Python script read file headers, ik_llama.cpp fell from about 25
  to 3.6 tokens/s. Its four threads probably wait for each other, so one busy core holds up all of them.
- **Confirmed** by three threads, the cause of the 3.6 is a **guess**. More: [other engines][other].

## Two of our four processors can share one core

The host sometimes puts two of a container's four processors on one physical core. The two then get 8 GB/s each instead of 16. All apart, the
container read 58 to 63 GB/s, with one such pair 45, and with two pairs 30 to 34. That explains one kind of slow hour, and part of why two starts of a
program differ by up to 25%.

- It mostly happens when a thread wakes up: after 20 ms of sleep in 133 of 649 cases, after 1 ms in 163 of 10,064.
- **Do:** don't let benchmark threads sleep between runs, because every wake-up can change the placement.
- **Do:** let the two slowest threads sleep in turns for 300 microseconds while the others spin, and measure again. In the next 300 ms the threads then
  shared a core for 0.7 instead of 42 ms in a good minute, and for 175 instead of 278 in a bad one. See S1-1 in [algorithm-ideas.md](algorithm-ideas.md).
- Pairs last from milliseconds in a good minute to seconds in a bad one. At 07:26 UTC two threads shared a core for 97% of 1.5 seconds.
- **Do:** measure a plain read right beside a benchmark. A value near 45 or 30 points to a pair.
- How often it happens changes from 0.1 to 86% of the wake-ups within minutes. **Never compare two runs**, only variants inside one.
- In two other containers most slow starts had another cause, probably neighbours on the host, and the nap brought nothing or cost up to 9%.
  **Do:** check for the pair itself, not only for slowness. Tool: `policy2.cpp` in project storage, next to the notes.
- **Measured** in three containers on 2026-12-24. Notes: project storage,
  `small-cpu-model/new-algorithm-search-2/searcher-1.md`.

## Measure at the context length you will use

Speeds on an empty context said little about agents, whose first prompt already has 7,300 tokens. MiniCPM5 with
llama.cpp gave 18.9 tokens/s empty and about 5 in the first agent runs. ik_llama.cpp fell from 32 to 16 at 10,700 tokens.

- **Do:** also measure decode at about 8,000 tokens (`llama-bench -d 8000`).
- **Do:** test drafting inside real agent conversations. On ik_llama.cpp short prompts gave 37 (code) and 60 (file edit)
  tokens/s, recorded agent conversations 22 to 39, which was sometimes less than without drafting.
- **Confirmed.** Cause and fix: [long contexts](cpu-small-models.md#llamacpp-slows-down-a-lot-at-agent-context-lengths).
  More: [other engines][other].

## Accepted drafts are not speed

LFM3 with DFlash 2 accepted 52 to 63% of the drafts on ik_llama.cpp and still wasn't faster, because making a draft took
32 ms and a normal token 44 ms. Always report both. More: [drafting tests][draft].

## Few accepted drafts can be a bug in the engine

ik_llama.cpp accepted 18 to 20% of DSpark's drafts for MiniCPM5 on a file edit, stock llama.cpp 89 of 89 with the same files.
ik had given the drafter the wrong position encoding.

- **Do:** first test with "return this file with one name changed". Nearly every draft should be accepted there.
- **Confirmed**, fixed in our patch. More: [other engines][other].

## Compare drafting on code, prose and chat separately

Code is by far the easiest to draft. llama.cpp with 3 MTP tokens and layer split writes 81 tokens/s on code, against 50
without drafting, and only 43 on prose. One average, or a test on code only, would hide that. More:
[split modes][split].

## Small habits

- **Repeat before believing small differences.** Many numbers so far are single measurements. One decode test on
  Broadwell gave 16.5, 15.7 and 11.9 in three repeats (`cpu-p2-engines` v1).
- **Report real token counts.** The "512" prompt is 626 tokens in the shared client, and "4096" is 4,408.
- **Test kernels with cold data of the real size.** The containers have 260 MB of L3 cache, so anything read twice looks fast.
- **Greedy text can differ with drafting on.** Reading four tokens at once rounds differently from reading one, which can
  flip a near tie in long contexts. **Likely**, not traced to the exact token.
- **Compare agent runs by tokens/s, not only by time.** For the same task the agent wrote between 692 and 2,506 tokens.
- **Read both clocks.** The client measures prefill as time to first token, which includes some overhead. llama-server's
  own timings are saved beside it.
- **A tokens/s number needs its settings:** version of the model, where the table is, split, drafting, prompt type,
  requests at once.

[nin]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/ninfer-all/README.md
[split]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/llamacpp-split-modes/README.md
[draft]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/engine-comparison/results/container-drafting.md
[other]: https://github.com/Jint3x/inference-engineering/blob/affc83a/small-cpu-model/other-engines/README.md
