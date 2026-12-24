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
| S1-5: put single fetches evenly between the loads instead of in rows of 8 | 16.4 instead of 9.8 to 12.7 GB/s in a loop of its own, but 2 to 3.6% slower in the engine | failed |
| S1-6: fetch at a fixed pace just below what memory gives | slower at every pace. Perfect overlap could win at most 11% of the expert time with 8 tokens per pass | failed. S2-6 tried the same and failed too |
| S1-7: read an expert deeper the more its weight counts | 3 to 5% of a pass are left on paper | too small, led to S1-8 |
| S1-8: read the gate first, then each unit's other two vectors only as deep as the gate asks for | about 2 instead of 4 bits on paper, 19 to 27% of a pass. The same core as S2-1 | open. Its parts are published. The test with real weights decides, because rounding errors that cancel each other today may stop doing so |
| S2-1: read as many bits of each weight as the value it is multiplied with needs | up to a third fewer bytes, but only if every column decides alone. From groups of 8 on nothing is left | dropped, published |
| S2-2: round the weights again for the running conversation, from the exact ones on the SSD | not tested | dropped, published |
| S2-3: read some weights from the SSD while the cores read memory | works beside it at 3 GB/s without slowing the cores, but the bytes land in memory and must be read from there again | failed |
| S2-4: a record per word on the SSD with the exact result of its average state | saves 0.01 to 0.10 of 4 bits | failed |
| S2-5: let words further ahead use only the experts that are loaded anyway | right in 68% of the cases, the small drafter in about 75% | failed |
| S2-7: throw out used lines so that the fixed 200 MB stay in the shared cache | halves the reading speed, a pass takes 35 to 58 instead of 16 to 23 ms | failed. S1-3 had found the same |
| S2-8: write experts back unchanged, so that the disk moves them to its fast layer | 3.0 instead of 0.67 GB/s for every later read after a wake-up | open. The principle is published for flash. Only for models that don't fit in memory |
| S3-1: give every line of 64 bytes a price and a value, and read only what is worth it | about half of the expert bytes on paper, the biggest saving so far | dropped, published |
| S3-2: keep a small correction for the directions this conversation uses | 128 directions hold 65 to 72% of the energy | dropped, published. S2 had the same idea a minute later |
| S3-3: store ready-made mixtures of columns in spare memory | half the bytes for 4 to 8 times the space, on paper | dropped, published |
| S3-4: write with coarse weights, and clean up the newest words' keys and values with exact ones every 16 to 64 words | KL 0.031 to 0.036 instead of 0.045. Half of the loss comes through the past | dropped, published in its core |
| S3-5: round the most used experts again for this conversation | worth about 0.5 bits per weight | dropped, published. The same as S2-2 |
| S3-6: two copies with opposite errors, read in turns | KL 0.042 instead of 0.045 and 0.051, worth 0.09 bits | failed, attention averages over too few words |
| S3-7: alternate experts that wait for memory with experts that wait for arithmetic | 20 to 25% faster on paper, 8 to 13% slower when built | failed, and published |

## What the searches teach

About the model and the machine:

- **Bits per weight are at the floor.** Anything that predicts a layer's input and reads fewer bits for the rest is worth at most 0.13 of 4 bits,
  because the quantizer has already moved its errors out of the strong directions.
- **A saving per single column vanishes in groups**, and processors work in groups of 16 or 32.
- **There is no spare time for work per line.** A core that streams has about 1 microsecond left per 1,632 lines. One more instruction per line
  halved the speed in two separate tests.
- **What is left:** more bytes per second, a better overlap of reading and computing (6 to 13% at most), or more words per pass.

About searching:

- **Send an idea to the checker before testing it.** Five of the first ten ideas were dropped within 20 minutes, because the checker found them
  published. Only then is a long test worth it.
- **Search recent work first.** Most matches were less than a year old, so knowing the classics is not enough.
- **Joining two known parts is rarely new.** Usually both parts were taken already.
- **Searchers with the same numbers repeat each other.** Three times two of them had the same idea, and two tests were built twice. Give each its own
  starting point, and let them read each other's newest entries before building a test.
- **Don't add up times from an artificial run.** S3-7 promised 20 to 25% that way, and the real mix could lose only 6 to 13%.
- **Compare with the real file from the start.** S3-5 looked like 0.65 bits against a quick rounding and was 0.5 against the file we use.
- **Check where the data ended up.** The first version of S1-4 showed 39 GB/s from one core and looked like a breakthrough, but nothing had arrived.
- **Memory notes load by themselves.** All three searchers were shown result lists of the first search at the start and wrote that down. Whoever
  needs a fresh mind has to start where no such notes exist.
- **Confirmed**, except where the table says "on paper".

[guess]: https://github.com/Jint3x/inference-engineering/blob/9dca414/small-cpu-model/new-algorithm-search-guessing/README.md
[search]: https://github.com/Jint3x/inference-engineering/blob/1047ab9/small-cpu-model/new-algorithm-search-weights/README.md
