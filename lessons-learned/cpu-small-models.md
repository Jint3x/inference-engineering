# Small models on Kaggle's CPU machine

Run names are explained in [runs.md](runs.md). The machine has 2 cores with 4 threads and AVX2, without AVX-512 or VNNI.

## Engines tuned for newer CPUs lose here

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
source, not timed). **Confirmed** for these models. More: [baselines][base], [drafting tests][draft].

## The fast MiniCPM5 file costs quality

A MiniCPM5 file made only of the two fast formats decodes at 8.3 tokens/s against 7.3 for the official Q4_K_M, but it
moves further away from the Q8_0 version (`cpu-p1-tuned` v3):

| File | Mean KL divergence | Same top token |
|---|---|---|
| official Q4_K_M | 0.043 | 90.9% |
| fast file | 0.080 | 87.8% |

- **Do:** weigh 13% more speed against that, and run the agent tasks on both before switching.
- The same happened with LFM3's output layer in Q4_0: faster, but only 88.9% the same top token.

## LFM3 handles tools but not coding

In the first round of `cpu-p2-agent-check` v1, LFM3-1.7B solved 16 of 20 tasks: all 4 tool calls, 8 of 9 agent tasks, all
4 reasoning tasks, and none of the 3 coding tasks. Two coding tasks ran into the 9,000-token limit and took 12 minutes
each. Its model card also advises against complex coding.

- **Do:** set a token limit for thinking models on slow machines, or one stuck task takes most of the time.
- One round only, so **measured once**. More: [agent check][agent].

## Give every server its own port

In `cpu-p2-engines` v1 a new server could not start ("couldn't bind to server socket"), because the one before it had
used the same port. The check that needed it was lost at the end of a run of more than 80 minutes. **Confirmed**, and
fixed in the script.

[eng]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/engine-comparison/README.md
[draft]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/engine-comparison/results/container-drafting.md
[agent]: https://github.com/Jint3x/inference-engineering/blob/287122f/small-cpu-model/agent-check/README.md
[avx]: https://github.com/Jint3x/inference-engineering/blob/bdd2e22/small-cpu-model/avx2-kernels/README.md
[base]: https://github.com/Jint3x/inference-engineering/blob/bdd2e22/small-cpu-model/llama-cpp-baselines/README.md
