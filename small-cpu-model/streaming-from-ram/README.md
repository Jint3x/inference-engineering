# RAM to CPU: can the weights stream faster?

**Answer: hardly.** Each core gets about 15 GB/s in any order, because it can only wait for 30 to 40 cache lines at once, and the engine already reaches 84 % of
the speed of a plain read when it writes one word at a time. Loading from the SSD is in [`../streaming-from-ssd/`](../streaming-from-ssd/).

Machine: cloud container with 4 cores of an Emerald Rapids Xeon (model 207), 260 MB of shared cache, 16 GB. 2026-12-24. A word is a token, a pass is one run through the
model for one or several words. The fetch list is `tape.h` in [`../custom-engine/`](../custom-engine/).

## Where the limit is
- Each core reads 15.5 GB/s from memory, 1 to 4 cores add up without loss (15.8, 31.2, 46.3, 59 to 62). Waiting for one line takes 126 ns alone and 132 ns while the
  other three cores read at full speed. So the memory chips and channels are not busy. The core is the limit: 15.5 GB/s x 126 ns = 30 lines of 64 bytes on the way.
  In theory a core of this kind has 48 such slots. McCalpin measured the same on Sapphire Rapids: 19 GB/s and about 40 of 48
  (https://www.ixpug.org/images/docs/ISC23/McCalpin_SPR_BW_limits_2023-05-24_final.pdf).
- That is why placement and order hardly matter. 4 cores, 9 rounds in turns, against the way the engine fetches (12 KB ahead into L2, 1 KB ahead into L1) = 1.00:
  | way of reading | |
  |---|---|
  | one stream without fetching ahead | 0.97 |
  | 2 / 4 / 8 / 16 places at once | 0.95 / 0.93 / 0.90 / 0.79 |
  | 2 / 4 / 8 places at once with fetching ahead | 0.96 / 0.97 / 0.94 |
  | backwards | 0.99 |
  | lines of a page in mixed order | 0.94 |
  | through the matrix unit | 1.02 |
  | 4 KB instead of 2 MB pages | 0.99 |
  | blocks of 16 MB instead of 1 MB | 1.01 |
  | blocks of 64 KB, scattered | 0.86 |
  | every 1 MB block shared by the 4 cores | 0.96 |
  | non-temporal | 0.58 |
  Differences up to about 0.04 are noise.
- The physical place can't be chosen in a virtual machine, and one socket's channels are interleaved by the hardware anyway.

- A second machine (same kind of processor, `results/custom-engine-machine.txt`): 13.6 GB/s per core, 28, 40 to 42 and 52 to 54 with 2, 3 and 4 cores, 180 to 190 ns, hardly more with the others reading. About 40 lines
  on the way. So the same limit, and slower only because each answer takes longer. Several places at once and far fetching bring nothing there either, scattered 64 KB blocks cost more (0.63 to 0.66). Its slow
  hours (about 30 GB/s, on another host) are not explained yet.

## The shared cache
- 200 MB of data that is read again and again comes at 95 to 109 GB/s, against 62 from memory. A pass reads 1.25 to 3 GB, so everything is pushed out before it is needed again.
- Keeping the 64, 128 or 192 MB that every word needs (dense layers) in there: they are read at 50 to 60 GB/s afterwards, as from memory, so nothing stays. Reading the rest past the cache (non-temporal) or
  throwing its lines out after use does not help either and halves the speed of the rest (pass 20 to 24 ms becomes 34 to 42).

## How close the engine is (main version of 01:15 UTC, 1,024 words of context, 24 rounds, plain read right beside each pass)
| words per pass | time | bytes | speed | time for a plain read of the same bytes |
|---|---|---|---|---|
| 1 | 25.4 ms | 1.25 GB | 49 GB/s | 21.4 ms |
| 2 | 34.6 | 1.62 | 47 | 28.2 |
| 4 | 47.9 | 2.15 | 45 | 37.0 |
| 8 | 78.9 | 2.99 | 38 | 51.3 |
- Looking further ahead on the fetch list (128 to 12,288 lines): no gain, much too far 10 to 19 % slower.
- One finding: the fetch list itself cost about as much time as the arithmetic. With weights in L2 the row kernel uses up 24 to 27 GB/s per core with it and 48 without. Asking for 8 lines at once: 42 GB/s.
  Whole passes in turns (78 rounds, control 1.002 / 1.000 / 1.003 / 0.996): 1 word 1.002, 2 words 0.998, 4 words 0.990, 8 words 0.975. Same bits in 90 of 90 passes (thread helping off). Patch: `9-cheaper-fetch-list.patch`.
  NOT taken in: on that second machine (same processor model, slower memory answers) the same patch makes whole passes 7 to 11 % slower, two repairs still 5 to 10 % (`results/fetch-eight-lines.txt`).
  The reason is not known, perhaps the bursts block the near fetch. Line by line is the safe version.
  Two shorter chains per sum on top: nothing.

## What would still help
- Fewer bytes. Lossless packing: at most 4.5 % (measured in `../new-algorithm-search-weights/`). One scale per 64 instead of 32 weights: 3 % fewer bytes, but new rounding and a quality loss (not tried).
- More cores: every further core brings another 15 GB/s until the channels are full.
- A machine whose memory answers faster.

## Files
- `tools/ram.cpp` (ways of reading), `l3.cpp` (the shared cache), `keep.cpp` (keeping weights in it) stand alone: `g++ -O3 -march=sapphirerapids -std=c++20 -pthread`.
- `gap.cpp` (pass against plain read), `knob.cpp` (settings of the fetch list), `arith.cpp` (a pass with all weights in the caches: 15 of 23 ms for 1 word, 53 of 68 for 8, the fetch list
  included) need the engine's headers. `kb3.cpp`, `turn.cpp` and `same.cpp` also need switches `CHEAP` and `T0` in `tape.h` and `CHAINS` in `kernels.h` that choose between the old and the new way.
- `results/`: raw output, one file per tool.
