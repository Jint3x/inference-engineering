# Search for a new algorithm: from the SSD into memory

Goal: an algorithm that nobody has published and that brings model weights to the CPU faster, starting from the way SSD to RAM. Ideas came from our own
measurements only, and a separate search of the literature judged each one. Tested with MiniCPM5-15B-A2.5B in 4 bits and the engine in `../custom-engine/`,
on a cloud container with 4 cores of an Emerald Rapids Xeon and 16 GB of RAM, 24 December 2026.

**Result: no completely new algorithm in nine ideas.** One of them is useful, though its core is known: on a container that has been asleep, writing slow disk
blocks back unchanged makes every later read about 4 times faster.

| Idea | Outcome |
|---|---|
| 1. Bits per weight column decided by the size of the value it is multiplied with | up to a third of the expert bytes on paper; published |
| 2. Weights in RAM rounded again for the running conversation, from the originals on the SSD | published; worth 0.05 to 0.13 of 4 bits here |
| 3. SSD as an extra memory channel for weights that are in RAM | the bytes reach a core no faster than from RAM |
| 4. One SSD record per word with exact products of the word's average state | saves 0.01 to 0.10 of 4 bits |
| 5. Guessed words that ride along and use only experts the others load | right in 68 % of the cases, the small drafter in about 75 % |
| 6. Fetches sent at the measured pace of the memory | no difference |
| 7. Throwing used lines out, so that the always-needed weights stay in the shared cache | halves the reading speed |
| 8. Writing experts from a slow disk layer back unchanged while the disk is idle | **waiting for the disk falls from 57 to 21 ms per word**; core published |
| 9. Experts that are chosen together take over each other's rounding errors | 11 % less error with 47,000 words, worth 0.08 bits; partly published |

Why it is hard: seen through the quantizer the inputs of a layer look random in all 2,048 directions, so no prediction of them saves bits. No way of asking
gets more than 14 to 16 GB/s into a core. And a core that streams has about 1 µs of 7.6 to spare per 104 KB, so nothing can be done per line.

## The disk after a container wakes

Direct reads of 1 MB, 16 at once, into 2 MB pages. Same file in rows 1 and 2.

| Blocks | Speed |
|---|---|
| written since the wake | 2.9 to 3.1 GB/s |
| from before the sleep, read once since | 0.67 to 0.69, also the third time |
| from before the sleep, never read since | 0.05 to 0.3 |

- Never-read blocks arrive in pieces of roughly 1 to 2 MB, and a single 4 KB read brings the whole piece. A fresh place takes about 120 ms, a piece near one that was
  touched before about 45. The total stays near 0.1 GB/s for 4 KB to 1 MB per read and 1 to 256 reads at once, near or far apart.
- So the first load of the 9 GB model after a wake takes 1 to 2 minutes. If the file is loaded more than once, write it again first.
- The buffer matters: normal 4 KB pages gave 0.9 to 1.2 GB/s where 2 MB pages gave 2.8 to 3.2.
- Seen after one wake of one container.

## Idea 8: the disk sorts itself

`code/promote.cpp` plays 640 words of recorded expert choices (an agent conversation) against the real weight file. 40 % of the experts fit into RAM, 23.4 are missing per
word, and computing is played by waiting 25 ms per word. After a missing expert was read, its unchanged bytes are written back in place while no read is waiting.
Milliseconds per word spent waiting for the disk:

| Words | Only reading | Writing back | Only reading, after that |
|---|---|---|---|
| 0 to 127 | 98.5 | 83.2 | 33.8 |
| 128 to 255 | 60.0 | 24.7 | 19.5 |
| 256 to 383 | 54.4 | 20.9 | 17.6 |
| 384 to 511 | 50.2 | 18.3 | 15.8 |
| 512 to 639 | 61.9 | 20.5 | 18.5 |

2,859 experts were written back. The file's checksum stayed the same. It only helps when the model does not fit into RAM or is loaded several times
per wake, and it starts again after every sleep. One run per column.

## Other numbers worth keeping

- **Bits needed if every column has its own depth** (24 words, 11,016 expert uses, ideal quantizers, same error as 4 bits): 2.67 for a layer's inputs, 3.07 for the "up"
  rows by their gate, 2.14 for the "down" columns by their product. If 8 columns share a depth: 3.64, 3.84 and 3.55.
- **Computing and reading don't overlap fully.** Time per 104 KB is the longer of "reading alone" and "computing alone + 4 µs". Every line from RAM costs the core
  about 2.5 ns of its own time. That shows from 4 words per pass on.
- **Ways to fetch** (`code/ways.cpp`), 1 core and 4 cores: plain loads 12.3 and 44.6 GB/s, prefetching 2 KB ahead 15.3 and 55.0, only asking without using the data
  13 to 14 and 48 to 49, past the caches (NTA) 7.2 and 29.6, 8 places at once 14.6 and 51.0.
- **Neighbouring words share about half of their experts:** with 3 other words in the pass, a word finds 54 % of the weight of its own experts.

## Files

`code/engine-hooks.patch` adds the hooks that `stats.cpp`, `riders.cpp` and `grab.cpp` need to the engine's `src/`. These three, `arith.cpp` and `overlap.cpp` are built inside that
folder with the flags of its `build.sh`. The other programs stand alone: `g++ -O2 -march=icelake-server -std=c++20 -pthread X.cpp`. Each file starts with its usage.

- Idea 1 `stats.cpp`; 2 and 4 `center.py`; 3 `both.cpp`; 5 `riders.cpp`; 6 `arith.cpp`, `overlap.cpp`; 7 `flush.cpp`; 8 `promote.cpp`; 9 `joint.py`
- Disk: `cold.cpp`, `spread.cpp`, `extent.cpp`. They need blocks that were not read since the wake, so every place can be used once.
- `promote.cpp` writes to the weight file. Use a copy and compare checksums afterwards.
