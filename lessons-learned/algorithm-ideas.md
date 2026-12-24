# Ideas for a new algorithm, and why they failed

The goal is an algorithm nobody has published that makes MiniCPM5-15B-A2.5B faster on a CPU. This file lists every idea, because the
reason for a failure often saves the next one. **Searchers who should work without ready techniques must not read it.**

## First search, 2026-12-23 to 24: 24 ideas, none new

- [Around guessing and long conversations][guess]: 15 ideas, each with its result.
- [Around the weights a pass reads][search]: 7 ideas, each with its result.
- Two more were stopped before a measurement, because new searchers took over at 05:49 UTC. One gives each block of weights as many bits as its
  effect on the token needs. Both halves of that are published. The other lets an expert that is still on the SSD arrive some layers later.
  Nobody has tested what that costs in quality.

## Second search, from 2026-12-24, 05:49 UTC

Three searchers start from measured numbers only, and a checker looks up every idea. S1 works on memory to CPU, S2 on SSD to memory, S3 on the
storage format. Their logs are in project storage, `small-cpu-model/new-algorithm-search-2/`.

| Idea | What came out | State |
|---|---|---|
| S1-1: notice when two of our four processors share one physical core, and let one sleep for 20 microseconds so that the host places it again | most pairs are gone after one to three tries. Finding such pairs is published, repairing them this way was not found | open. It wins back lost speed and doesn't beat a good placement |
| S1-2: put the most-read weights into the fastest pieces of memory | all 3,072 pieces are equally fast, and one round doesn't predict the next | failed |
| S1-3: clear used lines from the core's cache early, to free its queue | slower, 9.5 to 10.2 instead of 15.3 to 16.7 GB/s. The extra instruction takes a place in the queue itself | failed |
| S1-4: fetch data through the path for program code | 98 to 99% of the lines never arrived | failed |
| S2-1: read as many bits of each weight as the value it is multiplied with needs | up to a third fewer bytes, but only if every column decides alone. From groups of 8 on nothing is left | dropped, published |
| S2-2: round the weights again for the running conversation, from the exact ones on the SSD | not tested | dropped, published |
| S2-3: read some weights from the SSD while the cores read memory | works beside it at 3 GB/s without slowing the cores, but the bytes land in memory and must be read from there again | failed |
| S3-1: give every line of 64 bytes a price and a value, and read only what is worth it | about half of the expert bytes on paper, the biggest saving so far | dropped, published |
| S3-2: keep a small correction for the directions this conversation uses | 128 directions hold 65 to 72% of the energy | dropped, published. S2 had the same idea a minute later |
| S3-3: store ready-made mixtures of columns in spare memory | half the bytes for 4 to 8 times the space, on paper | dropped, published |

## What the searches teach

- **Send an idea to the checker before testing it.** Five of the first ten ideas of the second search were dropped within 20 minutes,
  because the checker found them published. Only then is a long test worth it.
- **Search recent work first.** Most matches were less than a year old, so knowing the classics is not enough.
- **Joining two known parts is rarely new.** Usually both parts were taken already.
- **Searchers with the same numbers find the same ideas.** Give each its own starting point and let them send ideas early.
- **Check where the data ended up.** The first version of S1-4 showed 39 GB/s from one core and looked like a breakthrough, but nothing had arrived.
- **A saving per single column vanishes in groups**, and processors work in groups of 16 or 32.
- **Memory notes load by themselves.** All three searchers were shown result lists of the first search at the start and wrote that down. Whoever
  needs a fresh mind has to start where no such notes exist.
- **Confirmed**, except where the table says "on paper".

[guess]: https://github.com/Jint3x/inference-engineering/blob/9dca414/small-cpu-model/new-algorithm-search-guessing/README.md
[search]: https://github.com/Jint3x/inference-engineering/blob/1047ab9/small-cpu-model/new-algorithm-search-weights/README.md
