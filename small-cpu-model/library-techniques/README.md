# 40 published techniques, tried on the custom engine

Question: which techniques from the library https://inference-optimization.lxe.co/ (998 entries) make the MiniCPM5 engine in
[`../custom-engine/`](../custom-engine/) faster without any loss of quality? The 20 most promising were tried first, then 20 more, this time
with the question how each one gets along with what the engine already has.

**Start with [TEN-MOST-INTERESTING.md](TEN-MOST-INTERESTING.md)**, which explains ten of the second 20 in plain language.

**Machine.** Cloud container, 4 threads of an Ice Lake Xeon at 2.6 GHz, no AMX, 25 to 35 GB/s of memory speed. That speed changes by 10 to 25% from minute
to minute, so variants always took turns, and an unchanged copy ran along as a control in the smaller tests. 2026-12-23, evening and night.
A word here is a token, a pass is one run through the model.

## What came out of it

| Change | Effect here | State |
|---|---|---|
| Output layer: four strips at once, exact scores only near the best rough score | 2.9 to 1.6 ms per token | in the main version |
| Reading four places in memory at once | 3 to 9% slower without it | in the main version, for 1 or 2 words per pass |
| Other conversations stay in memory | two agents taking turns: 1.6 s instead of 9 to 13 s until the first word. With AMX, at 4,500 tokens each: 0.5 s instead of about 20 s, 36 MB per 1,000 tokens | patch 1, in the main version |
| Attention over earlier text without AMX: several tokens together, queries side by side | 1.15 to 1.5x on long texts against the version of 18:23 UTC (2 rounds, all first changes together), nothing over the version of 22:30 | patch 2, needed for patch 3, not taken in |
| Exact sums: the same bits in every run and for every pass size | costs about 1% | patch 3, not taken in: the AMX path would still differ between runs |

The patches are in `patches/`, in order, on top of the main version of 2026-12-23 22:30 UTC. Patch 1 was also tested with AMX, by the thread that
owns the engine. Patches 2 and 3 were tested without AMX only.

**Speed against the version of 19:30 UTC**, before any of these changes were in it (`compare.py`, median of the ratios of 3 or 4 rounds, build with the
first gains plus exact sums):

| Request | with guesses | one word at a time |
|---|---|---|
| 0, code | 1.18x | 1.32x |
| 1, thinking | 1.21x | 1.23x |
| 2, chat | 1.23x | 1.23x |
| 3, story | 1.01x | 1.07x |
| 4, file edit | 0.94x | 1.07x |
| agent, 2,495 tokens | 1.02x | 1.18x |

**Against the version of 22:30 UTC**, which already contains the output layer and the four places: request 0 gives 0.99x with guesses
and 1.02x one by one, an agent request with 5,394 tokens 1.00x and 1.04x (4 rounds). So a single answer is as fast as before, and the gain of the remaining
patches is the shorter waiting and the repeatable answers.

**Quality** (KL against the original weights, lower is better):

| Texts | main version | with the changes |
|---|---|---|
| eval_a, 512 tokens | 0.0417 +- 0.0012 | 0.0418 +- 0.0012 |
| eval_d, 512 tokens | 0.0252 and 0.0262 in two runs, +- 0.0014 | 0.0263 +- 0.0014 |
| eval_c, 4,608 tokens | 0.0207 +- 0.0020 | 0.0204 +- 0.0019 |

## The first 20

| Technique | Result | With what the engine has |
|---|---|---|
| Weights decoded once for several guesses | already there | |
| 2 MB memory pages | already there | |
| Short word list for the drafter | already there | |
| Guesses copied from earlier text | already there | |
| Four places in memory at once | helps, taken over | overlaps with fetching ahead: both hide the same waiting |
| Experts with the most tokens first | 1.6 of 89 ms here, nothing on the engine's machine | overlaps with sharing out the work |
| Loading ahead while waiting | no gain | waiting is only 1.3 of 37 ms per token |
| Starting experts without a meeting point | no gain | same |
| Fewer meeting points | no gain | same |
| Loads that bypass the cache | worse: 21 against 33 GB/s | works against fetching ahead |
| One core per thread | nothing to gain | pairs of threads don't slow each other here |
| Losslessly packed scales | at most 1% fewer bytes, on paper | |
| Narrowing the output layer in more steps | no gain | the rough scores leave 60% of the strips after a quarter of the bytes |
| Tree of guesses | does not pay: the second candidate is right in 6% of places, 14% at the best kind of place, and needs about 45% | takes up the same extra words per pass as normal guessing |
| Using the rest of a rejected guess | does not pay: the next word is right in 18% of cases | |
| Going on with guesses that were not checked | 0.99 to 1.00x in the replay | |
| Better stopping rule | recalibrated chances +1% in the replay. Knowing the future would give +30% | the algorithm thread's better confidence, now in the main version, goes this way |
| On/off switch for the drafter | already there | |
| Fastest reading pattern chosen at the start | not built: four places were never slower here for 1 or 2 words | |
| Router in fewer bytes, drafter update during the pass | not built: at most 0.5% for the router, on paper | |

## The second 20

| Technique (name in the library) | Result | With what the engine has |
|---|---|---|
| Deterministic fixed-order reductions | works, about 1% slower | makes answers with and without guesses equal |
| Multi-session prefix cache | works, 6 to 8 times shorter waits for alternating agents | adds up with everything |
| Verify block length at tile stairs (cost of a pass) | the built-in table was 5 to 40% too low from 4 words on. A measured one gave 3 to 6% on agent requests with the engine of 19:30, and -5 to +4%, 0% on average, with the one of 22:30 | overlaps with the new confidence rule of the drafter |
| Slot-slab batched decode (several conversations) | 4 requests: 40 to 41 tokens/s together, 32 to 35 one after another with guesses | replaces guessing: both together give 37 to 38 |
| Mixed verify and prefill step | an answer's word is free next to 16 prompt words | cancels with the faster reading in big pieces |
| Predictive expert prefetch | 73.5% right, yet 3 to 24% slower (control: 1%) | memory is already busy |
| Hadamard Q4 and K8V4 stored text | KL 0.026 becomes 0.038 (values) or 0.066 (both), 0.099 without the rotation | breaks the quality rule |
| Suffix automaton (longest match) | 1.023x, the present way also 1.023x, on 42,689 words of 40 agent conversations | overlaps with the present copying |
| Suffix decoding across requests | 1.022 to 1.026x | same |
| Burst edit (longer copies) | up to 64 words 1.023x, up to 12 words 1.022x | same |
| Temperature-matched drafting with rejection | first guess accepted 80.3% instead of 77.4% at temperature 0.8 | small extra on top of the present way, not built |
| Hashed Gumbel noise (same dice) | 79.6% instead of 77.4% | same, and needs the exact sums |
| Cheaper exponentials in attention | +4.3 and -1.6% in two tests: no clear gain | |
| Balanced chunks of a prompt | not built. On paper it matters only with AMX, when 1 to 47 words are left over (5% of the prompts, up to 0.2 s) | |
| Fused router for several tokens | +3.1% where the control shows +0.9%: no clear gain | overlaps with the present sharing out |
| Structured output (forced words of a tool call) | not built: such words are 2.4% of what the model writes in our agent tasks | the drafter guesses most of what it could save |
| Kernels by number of tokens | from 3 or 5 words on instead of 9: 5 to 8% slower at 8 words, where the control shows -3% | the present kernels are better for few words |
| Expert cache | 44% of the experts were used by the word before, 76% by one of the 8 before, but 1.25 GB per word meet 54 MB of cache | guessing already uses this overlap |
| Chat prompt token cache | not needed: template and tokenizer take 1 to 5 ms for 8,000 tokens | |
| Thread priority | +0.6% where the control shows +0.5%: nothing | the container runs nothing else |

One extra test: keeping sines and cosines per position in a table gave +2.7 and -1.7%, so no gain.

## How it was measured

- `tools/ab.cpp` with `tools/switches.patch` (on the version of 19:30): variants inside one program, taking turns word by word. For small changes.
- `compare.py` of the engine: whole answers, programs taking turns.
- `tools/rec.cpp` and `tools/sim.py`: record eight real answers (five requests, three agent conversations) with everything the drafter
  proposed, then replay them under other guessing rules. With the engine's present rule the replay gives 1.6x, 1.4x, 1.1x, 0.9x and 1.8x on the five requests,
  the measurement 1.55x, 1.35x, 1.01x, 0.96x and 1.72x. `tools/sim2.py` uses the measured pass times.
- `tools/copies.py`: copying rules on the 40 MiniCPM5 conversations of `../agent-check/`. It assumes that the drafter makes the other words 1.2 times faster.
- `tools/two.cpp`, `tools/mix.cpp` with `tools/several-conversations.patch`: several conversations in one pass.
- `tools/two_agents.py`: two agents taking turns at the server.
- `tools/pacetest.cpp`: reads a prompt once and writes the same answer again and again with two settings in turns. Much sharper than starting two programs.
  `tools/stairs.cpp` measures the pass times, `tools/measured-pace.patch` makes the engine read them.
- `results/`: the output of all of these.

**Mistakes worth knowing.** Compiling during a measurement cut speeds to a fifth. Two runs of the engine do not fit into 15 GB of memory.
Before the exact sums, two runs of the same program wrote different answers, so comparisons compared different texts.
