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
storage format. All three finished by 08:03 UTC with 38 ideas. **No new algorithm makes the engine clearly faster.** Three ideas were not found
anywhere (S1-1, S3-6, S3-15), and each brings 3.5% or less. Write-ups: [memory to CPU][s1], [SSD][s2], [storage format][s3]. Each also says where its
ideas could work better, such as on GPUs. The logs are in project storage, `small-cpu-model/new-algorithm-search-2/`.

| Idea | What came out | State |
|---|---|---|
| **S1-1: notice when two of our four processors share one physical core, and let the two slowest threads sleep in turns for 300 microseconds, so that the host places them again** | in affected starts 61.7 instead of 47.2 tokens/s, but over all answers only 0 to 3.5%, not clearly above the noise. On two other containers little, nothing or up to 9% slower | **not found in 15 searches, small gain.** It wins back lost speed and doesn't beat a good placement |
| S1-2: put the most-read weights into the fastest pieces of memory | all 3,072 pieces are equally fast, and one round doesn't predict the next | failed |
| S1-3: clear used lines from the core's cache early, to free its queue | slower, 9.5 to 10.2 instead of 15.3 to 16.7 GB/s. The extra instruction takes a place in the queue itself | failed |
| S1-4: fetch data through the path for program code | 98 to 99% of the lines never arrived | failed |
| S1-5: put single fetches evenly between the loads instead of in rows of 8 | 16.4 instead of 9.8 to 12.7 GB/s in a loop of its own, but 2 to 3.6% slower in the engine | failed |
| S1-6: fetch at a fixed pace just below what memory gives | slower at every pace. Perfect overlap could win at most 11% of the expert time with 8 tokens per pass | failed. S2-6 tried the same and failed too |
| S1-7: read an expert deeper the more its weight counts | 3 to 5% of a pass are left on paper | too small, led to S1-8 |
| S1-8: read the gate first, then each unit's other two vectors only as deep as the gate asks for | with real weights 2.6 to 2.85 bits instead of 4.25, so 12 to 16% of a pass at best. On paper it was about 2 bits | parked. Its parts are published, and it needs a new quantizer and new kernels |
| S1-9: read words the drafter is sure of with 3 bits, doubtful ones with 4 | 10% fewer bits double the loss (KL 0.042 instead of 0.020), even if the doubt is known in advance | failed. Doubtful words look back at a past that was written coarsely |
| S1-10: touch a few lines of a page and let the hardware fetch the rest | 5 to 9% of the lines came by themselves, through the same queue | failed |
| S1-11: keep hot weights in the memory lines that lie nearest | nearly all 60,000 lines take 120 to 150 ns, and rounds don't agree on which are faster | failed |
| S1-12: let the machine search for its fastest reading order | the best of 256 random orders was also sequential, 69.9 against 66.4 GB/s. Half of them were 20% slower or worse | failed |
| S1-13: send some lines past the second cache, to use two roads at once | 64.9 instead of 71.4 GB/s. Both roads end in the same queue | failed |
| S2-1: read as many bits of each weight as the value it is multiplied with needs | up to a third fewer bytes, but only if every column decides alone. From groups of 8 on nothing is left | dropped, published |
| S2-2: round the weights again for the running conversation, from the exact ones on the SSD | not tested | dropped, published |
| S2-3: read some weights from the SSD while the cores read memory | works beside it at 3 GB/s without slowing the cores, but the bytes reach a core no faster than from memory | failed |
| S2-4: a record per word on the SSD with the exact result of its average state | saves 0.01 to 0.10 of 4 bits | failed |
| S2-5: let words further ahead use only the experts that are loaded anyway | right in 68% of the cases, the small drafter in about 75% | failed |
| S2-7: throw out used lines so that the fixed 200 MB stay in the shared cache | halves the reading speed, a pass takes 35 to 58 instead of 16 to 23 ms | failed. S1-3 had found the same |
| S2-8: write experts back unchanged, so that the disk moves them to its fast layer | waiting for the disk fell from 57 to 21 ms per token, in one replay with 40% of the experts in memory. The file stays the same to the bit | works, but its core is published for flash. Only for models that don't fit in memory, or are loaded twice |
| S2-9: let experts that are chosen together cancel each other's rounding errors | 11% less error on new text, worth 0.08 of 4 bits. With little text it only learned by heart | too small, published in part |
| S2-10: a disk that sorts itself, with extra copies of the experts this conversation uses in a faster zone | not tested, needs two drives of different speed | new use of known parts |
| S3-1: give every line of 64 bytes a price and a value, and read only what is worth it | about half of the expert bytes on paper, the biggest saving so far | dropped, published |
| S3-2: keep a small correction for the directions this conversation uses | 128 directions hold 65 to 72% of the energy | dropped, published. S2 had the same idea a minute later |
| S3-3: store ready-made mixtures of columns in spare memory | half the bytes for 4 to 8 times the space, on paper | dropped, published |
| S3-4: write with coarse weights, and clean up the newest words' keys and values with exact ones every 16 to 64 words | KL 0.031 to 0.036 instead of 0.045. Half of the loss comes through the past | dropped, published in its core |
| S3-5: round the most used experts again for this conversation | worth about 0.5 bits per weight | dropped, published. The same as S2-2 |
| S3-6: two copies with opposite errors, read in turns | KL 0.042 instead of 0.045 and 0.051, worth 0.09 bits for twice the space | failed, attention averages over too few words. Not found elsewhere after a short check |
| S3-7: alternate experts that wait for memory with experts that wait for arithmetic | 20 to 25% faster on paper, 8 to 13% slower when built | failed, and published |
| S3-8: let guessed words leave the pass half-way when they look wrong | not tested. This model decides in its last five layers, so a wrong guess shows too late | dropped, published, and measured in the first search |
| S3-9: store what experts have in common only once | the most similar rows are hardly more alike than chance | failed |
| S3-10: look up page addresses ahead of the stream | nothing waits for them, and extra look-ups cost speed | failed |
| S3-11: repair only the choice of experts | 29% of the loss goes through that choice, but the one cheap repair reads 14% more to win 5% | failed |
| S3-12: place weights by address so that the stream can't push the fixed ones out of the shared cache | the fixed part still came back at the speed of memory. The cache doesn't follow the address bits we control | failed |
| S3-13: read all weights coarsely, then more bits for the rows that matter | with a first look at 2 bits, about 2.3 bits per expert weight lost nothing (KL 0.0447 against 0.0453). That is a simulation, and layers of bits cost about 0.7 bits more in a real file | published. Still the best lead for the engine. Build a real file and repeat the test first |
| S3-14: S3-4 with coarse reading only where the next word is clear | the clean-up reads as much as the coarse words save | failed on paper |
| S3-4 on two devices: one writes with 4 bits, the other rereads each finished block with a 6-bit copy and repairs its keys and values | simulated: 28 to 39% less loss in three long agent runs, 19% in short texts. It doesn't grow with the length. A 3-bit writer with repair stays worse than plain 4 bits | **works, but other uses are better.** About 0.4 more bits per weight should give the same (interpolated), and the same copy used to check guessed words would give 85% less loss for some speed. Not found as a whole. [Test][clean] |
| S3-15: keep the rounding errors in the extra layers of bits and multiply them with the unpredictable part of the input | works, 0.10 to 0.15 bits better than plain layers, about 1% of a pass | too small. Known in audio coding, not found for model weights |

## What the searches teach

About the model and the machine:

- **Bits per weight are at the floor.** Anything that predicts a layer's input and reads fewer bits for the rest is worth at most 0.13 of 4 bits,
  because the quantizer has already moved its errors out of the strong directions.
- **A saving per single column vanishes in groups**, and processors work in groups of 16 or 32.
- **There is no spare time for work per line.** A core that streams has about 1 microsecond left per 1,632 lines. One more instruction per line
  halved the speed in two separate tests.
- **The past must be accurate.** S1-9 and S3-4 both showed that words written with fewer bits hurt later words more than themselves.
- **Errors in the past hurt, but don't add up with length.** The same 2,048 words had a KL of 0.038 after 10,000 words of history and 0.042 after 2,000.
  **Measured once**, on three agent runs with given words.
- **Plain sequential reading is already the best order.** A new layout has to keep long runs.
- **What is left:** a better overlap of reading and computing (6 to 13% at most), more words per pass, or a model that doesn't fit in memory.

About searching:

- **Send an idea to the checker before testing it.** Five of the first ten ideas were dropped within 20 minutes, because the checker found them
  published. Only then is a long test worth it.
- **Search recent work first.** Most matches were less than a year old, so knowing the classics is not enough.
- **Joining two known parts is rarely new.** Usually both parts were taken already.
- **Searchers with the same numbers repeat each other.** Three times two of them had the same idea, and two tests were built twice. Give each its own
  starting point, and let them read each other's newest entries before building a test.
- **Don't add up times from an artificial run.** S3-7 promised 20 to 25% that way, and the real mix could lose only 6 to 13%.
- **Compare with the real file from the start.** S3-5 looked like 0.65 bits against a quick rounding and was 0.5 against the file we use. S1-8 fell
  from 2 to 2.7 bits with real weights.
- **Two rows of numbers that agree to four digits mean a step did nothing.** That is how a wrongly turned matrix in S1-8 was found.
- **Put a known method into every table and check that it wins.** In the first test of S3-15 even normal rounding methods came out in the wrong
  order, so the test could show nothing.
- **Don't write an idea off for its cost too early.** S3-15 needed a table that was too big, and a second look made it 8 times smaller. S1-1 was called
  useless after a test in a good minute with the wrong nap.
- **Every repair has to be read too.** S3-11, S3-14 and S3-15 all work and cost a large part of what they save.
- **Report the average over all cases, from more than one machine.** S1-1 was announced with the gain in affected starts (21% less time) and had to be
  corrected 25 minutes later: 0 to 3.5% on average, and nothing on another container.
- **Look for the cause, not the sign.** A slow thread can share a core with ours or have a busy neighbour on the host. The repair helps only in the
  first case. Let the thread run alone for a moment: if it is fast then, the core was shared.
- **Test on words the fit hasn't seen.** Statistics from the same conversation doubled the gain of S3-15. S2-9 had almost no error on its own text and 1.4 times the old error on new text.
- **Take times from `date`.** One searcher guessed them, up to 35 minutes ahead.
- **Check where the data ended up.** The first version of S1-4 showed 39 GB/s from one core and looked like a breakthrough, but nothing had arrived.
- **Memory notes load by themselves.** All three searchers were shown result lists of the first search at the start and wrote that down. Whoever
  needs a fresh mind has to start where no such notes exist.
- **Confirmed**, except where the table says "on paper".

[guess]: https://github.com/Jint3x/inference-engineering/blob/9dca414/small-cpu-model/new-algorithm-search-guessing/README.md
[search]: https://github.com/Jint3x/inference-engineering/blob/1047ab9/small-cpu-model/new-algorithm-search-weights/README.md
[s2]: https://github.com/Jint3x/inference-engineering/blob/c124a92/small-cpu-model/new-algorithm-search-ssd/README.md
[s3]: https://github.com/Jint3x/inference-engineering/blob/d8d1896/small-cpu-model/new-algorithm-search-format/README.md
[s1]: https://github.com/Jint3x/inference-engineering/blob/3bb9487/small-cpu-model/new-algorithm-search-ram/README.md
[clean]: https://github.com/Jint3x/inference-engineering/blob/15a8d77/small-cpu-model/cleaner-test/README.md
