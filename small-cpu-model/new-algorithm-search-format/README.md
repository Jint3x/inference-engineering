# Search for a new storage format for RAM and SSD

**Answer: no new algorithm that makes streaming clearly faster.** Fifteen ideas, developed from measured numbers only, without looking at published methods. A separate checker searched for each idea that looked
promising. Seven exist already, one exists in part, and six failed on numbers. One uses a principle known from audio coding, was not found for model weights and works, but saves only about 1 % of a pass.

2026-12-24, MiniCPM5-15B-A2.5B on the [custom engine](../custom-engine/), cloud container with 4 cores of a Xeon with AVX-512 and AMX. Every idea with its reason, test, numbers and mistakes is in [LOG.md](LOG.md).

| Idea | Result |
|---|---|
| 1 Priced lines: every line of weights only as accurate as this word needs it | exists |
| 2 The prompt teaches a small correction of the weights | exists |
| 3 Spare RAM holds ready mixtures of columns | exists |
| 4 Accurate past, coarse present | exists in one form, does not pay in the other (14) |
| 5 The conversation rounds the weights again | exists |
| 6 Two coarse copies with opposite errors, in turns | failed: KL 0.0422 instead of 0.0453 for twice the space |
| 7 Reading-heavy and computing-heavy pieces take turns | exists, and 8 to 13 % slower here |
| 8 Guessed words leave the pass half-way | exists |
| 9 Store what experts have in common only once | failed: they have nothing in common |
| 10 Look up page addresses ahead of the stream | failed: 48 to 49 instead of 54.5 GB/s |
| 11 Take the loss out of the choice of experts | failed: reads 14 % more to lose 5 % less |
| 12 Keep the stream out of a part of the shared cache by the choice of addresses | failed: no effect |
| 13 Second look: a coarse look at every row, then more bits only where the output needs them | exists in its core |
| 14 Doubtful words coarse, cleaned up in bulk | failed: the clean-up reads as much as it saves |
| 15 Lower bits store the local rounding errors and multiply only what is new in the input | known principle from audio coding, **not found for model weights**, works, about 1 % |

## Worth keeping
- **Idea 13 has the largest saving, although it is not new.** In a simulation about 2.3 instead of 4 bits per expert weight gave the same loss (KL 0.0447 ± 0.0026 against 0.0453 ± 0.0030). A real file in layers will be worse, so
  test one before building it.
- **Idea 15 in one line:** $y = W_{base}\,x + r\,x'$, where $r$ are the local errors of error-cancelling rounding and $x'$ is the part of the input that the other inputs can't predict. It is 0.6 to 0.9 dB (0.10 to 0.15 bits) better than
  plain layers at every depth, and a table of 64 directions per layer is enough for $x'$.
- **Statistics for the quantizer:** 64 directions plus a diagonal gave a better 4-bit rounding than the full statistics. In the last matrix of an expert even plain rounding was better than the usual cancelling, on four experts and one
  conversation. Not yet checked in the real quantizer.
- **Where the loss comes from:** about half of it through the keys and values of earlier words, 29 % through a different choice of experts.
- **No hidden waste in a pass:** with 8 words, 52 of the 56 ms outside attention are expert pieces.

## Running the tests
The programs in `code/` were run from a folder that holds `eng/` (a copy of [`../custom-engine/src/`](../custom-engine/src/) from 2026-12-24), `hf/` (the original weights), `data/`, `out/` (the packed 4-bit file) and `lab/` (these programs).
- `an.py`, `a1.py`, `a2.py`, `b1.py`, `b2.py`, `red.py`, `collect.cpp`, `two.h`, `clean.cpp`, `ctx.cpp`, `a4err.cpp`, `route.cpp`, `look2.cpp` and `inno3.cpp` belong in `lab/`. Build with
  `g++ -O3 -march=native -ffast-math -fopenmp -std=c++20 lab/X.cpp -lmkl_rt -o lab/X`. The first line of most programs says what they do and what they need. `collect.cpp` writes the inputs that `inno3`, `ctx`, `a4err` and the
  Python programs read.
- `rhythm.cpp` and `phases.cpp` belong next to the engine and are built with its `build.sh`. `rhythm-tape.patch` changes `tape.h` for `rhythm.cpp`.
- `walk.cpp` and `colour.cpp` need nothing else. Ignore the "anywhere" waiting time of `walk.cpp`: its reads did not wait for each other.
- `load.py` reads files into memory with many large reads at once, which is needed after a container has slept.

Outputs are in `results/` (`clean_a`, `clean_b`: ideas 4 and 6, `route_a`: 11, `look2_a`: 13, `inno3_5` and `inno3_14`: 15 for layers 5 and 14). The other numbers are only in the log.
