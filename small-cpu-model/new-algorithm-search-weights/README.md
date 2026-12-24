# Search for a new algorithm: the weights a pass reads

Question: can we devise an algorithm that nobody has published and that makes the MiniCPM5 engine in [`../custom-engine/`](../custom-engine/)
faster without losing quality? Two searches ran in the night of 2026-12-23. This one covers the weights: which of them a pass reads, how
they are fetched and unpacked, and the arithmetic. The model stays the same 4-bit file.

**Answer so far: no new algorithm.** Seven ideas were tried. Two help, but their core turned out to be published. Five cost too much
quality or guess too badly. Along the way the engine got faster with the same results to the bit.

**Machine.** Cloud container, 4 cores of a Xeon with AVX-512, VNNI and AMX, memory between 40 and 60 GB/s depending on the hour.
A word here is a token, a pass is one run through the model for one or several words, an expert is one of the 160 parts per layer
of which every word uses 16. KL is the distance to the original, unquantized model (lower is better).

## What helped (all exact)

| Change | Effect here | State |
|---|---|---|
| Fetch plan: every core lists the weights it needs next and fetches along that list, also across layers and while it waits | 11 to 14 % faster with guesses, 15 to 29 % one word at a time (on and off inside one program). On the engine's own test machine 0 to 5 % | in the main version |
| 4-bit weights stored so that unpacking takes 3 instead of 6 instructions per 128 weights | experts 1.5 to 4 % faster, attention 1 to 8 % | in the main version |
| Two rows of weights multiplied at once, so that no sum waits for its last step | attention 8 % faster with 4 words per pass, 17 % with 8; experts 3 to 5 %; nothing for one word | handed over |
| Prompt reader: finished weights looked up in a table of 256 scales x 16 levels | see below | handed over |
| Sines and cosines kept, experts chosen by all threads, output rows fetched without gaps | 2 to 5 ms of a pass with 5 words | handed over |

Reading a piece of text behind 1,000 words, two programs in turns, medians:

| Words | before | after |
|---|---|---|
| 20 | 400 ms | 241 ms |
| 50 | 524 ms | 312 ms |
| 110 (a typical tool result) | 694 ms | 453 ms |
| 340 | 1,228 ms | 971 ms |
| 1,024 | 2,977 ms | 2,810 ms |

With all changes a pass with 5 words takes 46 to 47 ms at 60 GB/s, and the memory alone needs about 42. On whole answers the last three changes
gave about 6 % where a pass has 3 words, and nothing beyond the noise where it has 1 or 2.

## Ideas for a new algorithm

| Idea | Result |
|---|---|
| 1. Fetch plan (above) | works, but its parts are published |
| 2. Weak experts later: leave them out, and add them when another word loads them anyway | KL 0.0196 to 0.0291 for 5 % of the energy, even if everything read back is exact |
| 3. Write with the top 3 of 4 bits, correct what later words read back in batches | KL 0.24 |
| 4. Shadow words: more guesses in the same pass that use only the experts loaded anyway | their best word is right in 44 to 61 % of the places, worse than the drafter |
| 5. Finished-weight tables (above) | works, but the core was published for GPUs in October 2026 |
| 6. Late delivery: idea 2 in the last layers only, repaired later in what words read back | KL 0.0276 to 0.0434 for 11 % fewer expert reads, before any repair. In the last layers the harm is in the word itself |
| 7. Settled words: in the last layers, leave out experts for words whose outcome is already sure | even with the certainty known beforehand, KL 0.0206 to 0.0237 for 0.8 % fewer experts, 0.0519 for 9 % |

Also ruled out: skipping hidden units (at most 7 % fewer bytes), stand-ins for experts (a linear map explains 6 % of an expert), more memory
requests per core (58 to 61 GB/s is the limit in 12 variants), the matrix unit for 3 to 6 words.

## What we learned

- About 90 % of the harm of a left-out expert comes from later words that read back the damaged keys and values.
- Passes are bound by the bytes they read. Only fewer bytes, or more accepted guesses per pass, can still help much.
- Leaving out 5 % of the experts' energy adds about 0.08 to KL. At that rate the usual error of 4-bit rounding, about 1 %, gives roughly the 0.02 the
  model has (an estimate, not measured). So the weights seem to have no slack for approximations.
- The 4-bit codes hold about 3.9 bits of information and the 8-bit scales about 5.4. Packing the same weights without loss saves 4.5 % at most.
- Two starts of the same program differ by up to 25 %. Compare variants inside one running program.
- Running a pass with all weights replaced by one block that stays in the cache shows wasted arithmetic that the wait for memory hides.

## Files

The programs in `tools/` need the engine's headers: `g++ -O3 -march=icelake-server -mtune=sapphirerapids -ffast-math
-fno-finite-math-only -std=c++20 -pthread -I../custom-engine/src tools/exact.cpp -o exact`.

- `patches/`: the three changes handed over, for the engine version of 2026-12-23 23:06 UTC, which is newer than the copy next door as of now.
  Apply 5, then 6, inside `src/`, with `patch -p1`.
- `exact.cpp`: checksums of the results for passes of 1 to 40 words and for the prompt reader. Two versions must print the same.
- `reader_speed.cpp`: reading speed for pieces of 20 to 1,024 words.
- `kernels.cpp`: the four ways to order the multiplication. Needs the engine version of 23:06 UTC or later.
- `memory_read.cpp`: how fast 4 cores can read. Needs nothing.
- `entropy.py`: information content of the codes and scales of a model file.
