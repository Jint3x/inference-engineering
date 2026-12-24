# Small models on a CPU

Run names are explained in [runs.md](runs.md). Two kinds of machine: Kaggle's has 2 cores with 4 threads and AVX2, without
AVX-512 or VNNI. Our own cloud container has 4 cores with AVX-512, VNNI and AMX, and 15 GB of memory. Since the afternoon of
2026-12-23 the work happens in the container, with MiniCPM5-15B-A2.5B as the chosen model.

## Engines tuned for newer CPUs lose on Kaggle

LFM3-1.7B decode in `cpu-p2-engines` v1: ik_llama.cpp 19.3 tokens/s, llama.cpp 15.7, ONNX Runtime 11.2, LiteRT-LM 10.4,
OpenVINO 4.9.

- **Do:** start from llama.cpp or its relatives. Use all 4 threads, since 2 or 3 were slower.
- **ik_llama.cpp needs `-rtr 1`.** Without it, decode dropped from 19.3 to 15.5 here, and below stock llama.cpp in a
  container.
- **Confirmed.** More: [engine comparison][eng].

## The kernels leave speed unused

llama.cpp's Q4_0 and Q6_K code for AVX2 without VNNI can be much faster. In `cpu-p1-tuned` v3 the rewritten kernels took
LFM3 from 34.8 to 62.8 tokens/s prefill and from 12.2 to 14.9 decode.

- Only Q4_0 and Q6_K files gain. The official MiniCPM5 Q4_K_M went from 7.3 to only 7.6.
- Huge memory pages changed nothing for LFM3.
- Build with gcc and OpenMP. A clang build without OpenMP was 2 to 3 times slower with drafters.
- **Confirmed.** More: [kernels][avx].

## Drafting makes small models slower on 2 cores

All drafters tried in `cpu-p1-baselines` v1 were slower than none: LFM3 fell from 21 to at most 14 tokens/s, Nanbeige
from 5 to 6 down to 3. ik_llama.cpp showed no clear gain in a container either. LFM3 has a second problem: part of its
state can't be rolled back, so a partly rejected draft makes the engine compute accepted tokens again (read in the
source, not timed). **Confirmed** for these models.

With 4 cores and faster memory it can pay off: MiniCPM5 with DSpark on our own engine writes code at 58 to 67 tokens/s
instead of 40 to 42, but gains nothing on chat and stories. In plain llama.cpp the same drafter made it slower (13 and 16
against 20 and 21). With our patch it takes a third of the time per draft, and file edits reach 45 to 53, thinking and code 22
to 30, where the undrafted speed was 14 to 20. Chat and stories gain little there too. More: [baselines][base], [drafting tests][draft].

## The fast MiniCPM5 file costs quality

A MiniCPM5 file made only of the two fast formats decodes at 8.3 tokens/s against 7.3 for the official Q4_K_M, but it
moves further away from the Q8_0 version (`cpu-p1-tuned` v3):

| File | Mean KL divergence | Same top token |
|---|---|---|
| official Q4_K_M | 0.043 | 90.9% |
| fast file | 0.080 | 87.8% |

- **Do:** weigh 13% more speed against that, and run the agent tasks on both before switching.
- **The official Q4_K_M is hard to beat.** Another Q4_K_M made with an importance matrix was worse (KL 0.066). Measure a file
  before replacing the official one.
- The same happened with LFM3's output layer in Q4_0: faster, but only 88.9% the same top token.

## MiniCPM5 solves the coding tasks, LFM3 and Nanbeige mostly don't

The same 20 tasks, two passes in our containers. Both passes together:

| | LFM3-1.7B | MiniCPM5-15B-A2.5B | Nanbeige4.3-3B |
|---|---|---|---|
| Solved | 35 of 40 | 36 of 40 | 31 of 40 |
| Coding tasks | 3 of 6 | 6 of 6 | 2 of 6 |
| Minutes, pass 1 and 2 | 29, 24 | 32, 21 | 82, 91 |

This corrects the first version of this lesson, which said after one round on Kaggle that LFM3 can't code at all (0 of 3).

- **A faster model isn't done sooner.** LFM3 decodes twice as fast as MiniCPM5 and writes twice as many tokens.
- **Do:** set a token limit for thinking models on slow machines, or one stuck task takes most of the time.
- Two later passes with the faster llama.cpp build gave 19 and 16 of 20 in 23 and 17 minutes. `parse-duration` failed in both, and
  that was [bad luck, not damage](engine-work.md#bad-luck-or-a-quality-loss).
- Twenty small tasks of our own: a gap of one or two means nothing. **Confirmed** for coding and for Nanbeige's time. More:
  [agent check][agent].

## llama.cpp slows down a lot at agent context lengths

MiniCPM5 gave 16 to 19 tokens/s on an empty context and about 5 at 7,700 tokens, seen in three containers. The cause is
llama.cpp's flash attention on the CPU. A build with rewritten attention gave 14.9 against 5.5 at 7,680 tokens, back to back.

- **Do:** build llama.cpp with the patch in [llama-cpp-speed][lspeed], or take the finished build from project storage,
  `small-cpu-model/llama-cpp-speed/bin/`. Start it with `-np 1`. On a slower container the final patch gives 12.7 to 14
  tokens/s after 8,192 tokens, against 6.0 unmodified.
- **Do:** start Nanbeige with `-fa off` (5.0 against 2.9 tokens/s at 3,000 tokens). LFM3 hardly changes.
- The slowdown is **confirmed**, the size of the gain was **measured once**. More: [agent runs][dock2], [agent check][agent].

## Memory speed is the ceiling

One MiniCPM5 token reads 1.25 to 1.5 GB of weights, and the container reads 50 to 60 GB/s in good moments. That allows about
36 to 45 tokens/s without drafting. Better arithmetic doesn't change that, reading better does:

- fetching weights 4 to 8 KB ahead and using 2 MB pages took llama.cpp from 21.7 to about 27 tokens/s,
- reading four places at once took ik_llama.cpp from 25 to 30,
- our own engine with smaller weights reaches 40 to 42 in good hours and 22 to 28 in slow ones. Its quality loss on literature
  (KL 0.0405) is no worse than the official Q4_K_M's (0.0441).

In turns on a fast morning, both with drafting, our engine wrote short code at 63 tokens/s and tuned llama.cpp at 42, and in agent
conversations 36 to 45 against 17 to 35. On a slow evening, it was 43 against 30 and 25 to 33 against 12 to 28.
So 50 is reached for code, thinking and file edits while memory is fast, and not in slow hours.

On Kaggle's Broadwell machine the same limit holds LFM3 at about 23.5 tokens/s. **Confirmed.** More:
[AVX-512 kernels][avx512], [other engines][other], [our own engine][engine].

## MiniCPM5 can send empty lists in tool calls

It writes lists the Python way, `['Mia', 'Tom']`, and llama-server's parser sometimes turned that into an empty list. Two of
nine tasks failed on it. It doesn't always happen: the run on Kaggle solved 19 of 20 with the same parser.

- **Do:** use the llama.cpp build in project storage from 16:34 UTC on 2026-12-23 or later: no empty list in 33 replays.
- openbmb also advises `--min-p 0`, because llama-server's default of 0.05 can lead to endless repetition. Not tested here.

## Running out of memory in a 15 GB container

- llama-server with `-c 32768` ran out of memory after 16 tasks with Nanbeige. Add `--cache-ram 0`.
- SGLang needs about twice the model's size while loading, so MiniCPM5 did not fit.
- ik_llama.cpp reserves the drafter's whole window. `-cd 1024` cut the time per draft from 32 to between 13 and 17 ms.
- **Confirmed.** More: [agent check][agent], [other engines][other].

## Give every server its own port

In `cpu-p2-engines` v1 a new server could not start ("couldn't bind to server socket"), because the one before it had
used the same port. The check that needed it was lost at the end of a run of more than 80 minutes. **Confirmed**, and
fixed in the script.

[eng]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/engine-comparison/README.md
[draft]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/engine-comparison/results/container-drafting.md
[agent]: https://github.com/Jint3x/inference-engineering/blob/affc83a/small-cpu-model/agent-check/README.md
[avx]: https://github.com/Jint3x/inference-engineering/blob/bdd2e22/small-cpu-model/avx2-kernels/README.md
[base]: https://github.com/Jint3x/inference-engineering/blob/bdd2e22/small-cpu-model/llama-cpp-baselines/README.md
[dock2]: https://github.com/Jint3x/inference-engineering/blob/6b2c04e/agent-harnesses/minicpm5-docker-c2/README.md
[avx512]: https://github.com/Jint3x/inference-engineering/blob/affc83a/small-cpu-model/avx512-kernels/README.md
[other]: https://github.com/Jint3x/inference-engineering/blob/affc83a/small-cpu-model/other-engines/README.md
[lspeed]: https://github.com/Jint3x/inference-engineering/blob/f56c817/small-cpu-model/llama-cpp-speed/README.md
[engine]: https://github.com/Jint3x/inference-engineering/blob/92842db/small-cpu-model/custom-engine/README.md
