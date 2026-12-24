# Search for a new algorithm: weights from RAM to the CPU

**Answer: nothing that streams faster than a well placed program does today.** Thirteen ideas, developed from measured numbers only, without looking at published methods. A separate checker searched for each idea that looked
promising. One was not found anywhere and works on one of three machines, but it only brings back speed that a bad placement takes away: 0 to 3.5 % on average there, about 30 % in the answers that are hit.

2026-12-24, MiniCPM5-15B-A2.5B on the [custom engine](../custom-engine/), cloud container with 4 cores of a Xeon with AVX-512 and AMX. Every idea with its reason, test, numbers and mistakes is in [LOG.md](LOG.md).

| Idea | Result |
|---|---|
| 1 Nap in turns until no two threads share a physical core | **not found elsewhere**, works on one container, see below |
| 2 Hot weights in the fastest pieces of memory | failed: all pieces are equally fast |
| 3 Drop used lines from the core's cache early | failed: 10 instead of 15 to 17 GB/s per core |
| 4 Fetch data over the instruction side | failed: the lines never arrive |
| 5 Weave single fetches between the loads | failed: 2 to 4 % slower in the engine |
| 6 Fetch by the clock, so that the queue never fills up | failed: 17.5 instead of 13.7 us per piece |
| 7 Read experts deeper that weigh more in this pass | too small: 3 to 5 % of a pass |
| 8 The gate of an expert says how deep each row has to be read | parts exist, the combination was not found. At best 12 to 16 % fewer bytes per pass, not built |
| 9 Words that the drafter is sure of read fewer bits | known method with a new control. Failed: 10 % fewer bits double the loss |
| 10 Let the hardware fetch on its own beyond the core's limit | failed: same queue |
| 11 Hot weights in the nearest memory lines | failed: all lines are equally far |
| 12 Let the machine search its own best reading order | failed: plain order wins, 256 others are up to 40 % slower |
| 13 Two roads into the core at once | failed: 65 instead of 71 GB/s |

## Idea 1: nap in turns
On a rented machine the four processors are virtual. After a pause the host sometimes puts two of them on one physical core. Both then share that core's queue to the RAM: 41 to 49 instead of 58 to 62 GB/s, for seconds,
because busy threads give the host no reason to move them. Such phases explain at least some of the "slow hours" seen before.
1. All threads do 25 us of arithmetic at the same moment. Two slow ones are a sign. Each then runs once more while the others are quiet: only if it gets fast, two of ours share a core.
2. The two slowest threads take turns to sleep 300 us while all others keep spinning, so the host has to place exactly that one again and sees which cores are busy. Test, and try again until all are apart.

| Container, only wake-ups with two threads on one core | Nothing | Nap in turns | Undisturbed |
|---|---|---|---|
| 1 (Xeon 2.30 GHz), GB/s | 49.2 ± 1.4 | 61.5 ± 0.4 | 62.2 |
| 1, engine, 24 passes of 5 words | 1,740 ± 41 ms | 1,369 ± 27 ms | 1,340 ms |
| 1, real answers of 64 words with drafter | 47 tokens/s | 62 tokens/s | 66 |
| 2 (Xeon 2.10 GHz), GB/s, 9 and 10 cases | 45 | 50 | about 54 |
| 3 (Xeon 2.10 GHz), GB/s, 11 and 13 cases | 55 to 57 | 53 to 55 | 56 |

- On container 1 between 0.1 and 86 % of the pauses ended this way, changing within minutes. Over all answers the gain was 48 ± 29 of 1,390 ms and 8 ± 16 of 1,280 ms.
- On containers 2 and 3 most slow moments came from other machines on the host, and useless naps cost up to 9 %. The version in `code/engine/unshare.h` therefore checks the cause, waits longer after each failure and rests for a minute after five
  failures. That version has not been measured on containers 2 and 3.
- Not a bit of the answers changes. It is not in the engine's main version.

## Where the ideas could work better
Not tested. The full list is at the end of [LOG.md](LOG.md).
- **Idea 8 on GPUs** is probably the most useful one: when experts don't fit into the GPU, the gate part stays there, and the other two parts come over PCIe only as deep as the gate says. About 33 to 39 % fewer bytes for those two parts, if a new
  quantizer reaches the numbers of the simulation. The core of this is published for other models, only the form for experts was not found. A test has to beat the published form.
- **Idea 7** fits the same case, where nearly all the time goes into loading experts: 5 to 16 %.
- **Idea 1** fits any program limited by memory on rented machines without fixed cores.

## Running the tests
Folders side by side: `ce/eng/` (a copy of [`../custom-engine/src/`](../custom-engine/src/) from 2026-12-24), `ce/lab/` (another copy with the `lab-*.patch` files applied), `ce/out/`, `ce/small/` and `ce/data/` (packed model, small files, texts), `hf/`
(original weights), `s1/` (`code/micro/`) and `emu/` (`code/original-weights/`).
- `code/micro/`: `g++ -O2 -march=native -pthread X.cpp -o X`. The first line of each program says what it does. `policy2 70` is the test of idea 1 and needs no model.
- `code/engine/`: `unshare.h` and `generate.h.patch` go into a copy of the engine, `shared.cpp` compares real answers with and without. `first-version/` holds the earlier test with bare passes and the repair without the check for the cause.
- `code/original-weights/`: ideas 8 and 9 in numpy.
