# Search for a new algorithm: guessing and long conversations

Question: can we devise an algorithm that nobody has published and that makes the MiniCPM5 engine in [`../custom-engine/`](../custom-engine/)
faster without losing quality? Two searches ran in the night of 2026-12-23. This one covers guessing (the small drafter model and the choice of
which guesses to check), looking back over old text, and prompt reading. The other one is [`../new-algorithm-search-weights/`](../new-algorithm-search-weights/).

**Answer so far: no new algorithm.** Twelve ideas were tried. Five turned out to be published in whole or part, the others brought nothing when
measured or worked out. Three known techniques, fitted to this engine, make writing faster without touching the answers' quality.

**Machine.** Cloud container, 4 cores of a Xeon with AVX-512, VNNI and AMX (the matrix unit), memory between 22 and 75 GB/s depending on the minute.
A word here is a token. A pass is one run through the big model for one or several words. The drafter is OpenBMB's DSpark drafter: it guesses 7 words
at once, the big model checks some of them, and wrong guesses cost time but never change the answer.

## What helped

| Change | Effect | How sure |
|---|---|---|
| Better judgement of which guesses to check (`patches/4`) | 7.5 % faster with guesses, 13 % in the engine's own test | faster in 4 of 4 rounds, now in the main version |
| Light drafter: weights in a layout for the matrix unit (`patches/7`) | a draft takes 5.3 instead of 8.1 ms, writing is 3 to 6 % faster | faster in 4 of 4 rounds. The median was 6 %, but one word at a time also came out 3 % faster, which the change can't cause |
| The drafter looks back over the newest 6,144 words only (`patches/8`) | 6 % faster in agent conversations of 11,000 to 12,000 words, 10 % with corrected judgement | mean of 6 conversations, +- 3 and +- 4. Three of them were also used to fit the judgement |

All with greedy answers. Not tested: temperature 0.9, which is the server's default.

**Light drafter.** The engine's weights have one scale per row and 32 columns, so every product goes back to floats. The drafter now has one scale per row
and one per column, so 64 columns times 16 rows go into a sum with one instruction. That is rougher. Rounding the weights on recorded inputs (GPTQ) wins
the loss back. On 3,914 places of 26 answers that were not used for the rounding:

| Drafter | First guess right | Right in a row |
|---|---|---|
| 4 bits, engine's layout (before) | 0.7384 | 2.492 |
| 3 bits, engine's layout | 0.7292 | 2.425 |
| 2 bits, engine's layout | 0.6870 | 2.083 |
| 4 bits, light layout, plain rounding | 0.7154 | 2.318 |
| 4 bits, light layout, GPTQ with damping 0.02 | 0.7356 | 2.441 |
| **4 bits, light layout, GPTQ with damping 0.5** | **0.7358** | **2.479** |

**Look-back.** Real conversations of an agent with this model, 3,483 places it wrote, at 4,000 to 16,000 words:

| The drafter sees the newest | Right in a row | Computed speed |
|---|---|---|
| everything | 2.33 | 1 |
| 12,288 words | 2.40 | 1.009 |
| 8,192 | 2.60 | 1.047 |
| **6,144** | **2.56** | **1.045** |
| 4,096 | 2.50 | 1.040 |
| 3,072 | 2.45 | 1.035 |

## Ideas for a new algorithm

| Idea | Result |
|---|---|
| 1. Stop or park wrong guesses inside a pass | published in parts. This model decides in its last five layers, so at most 2 % |
| 2. Read old text in bit layers, by how much a head looks at it | published |
| 3. Blend the drafter's scores into the 4-bit scores to cancel rounding noise | blending is published. Raises the distance to the original model at every weight |
| 4. Stand-ins for weak experts, learned from the same conversation | too much noise |
| 5. Correct the drafter while it runs | first guess right 0.505 to 0.513, with a memory of states 0.521 at best |
| 6. Draw the random numbers before guessing | 0 to 2 % |
| 7. Keys, values and attention weights in 8 bits, rounding errors carried on | published. 2 to 4 % faster passes at 14,000 words once the engine fetches old text well, and a small loss of quality (`patches/3`, not taken in) |
| 8. Use the left-over words of the last draft | nothing |
| 9. Foresee from the big model's state whether a draft will pay off | published in December 2026. Under 3 % here, knowing it perfectly 12 to 16 % |
| 10. Read another conversation's prompt with the weights that are read anyway | about 10 % on paper, only with several agents at once |
| 11. Leave out heads that add nothing to a stretch of old text | only 4 to 9 % of the work can go |
| 12. Two drafts with different look-backs in one reading of the weights | their agreement tells nothing new |

Also ruled out: checking very long copies in one batch (4 % of what agents write), a tree of guesses, dropping hidden units of the drafter.

## What we learned

- A small model timed alone looks faster than it is in the engine, because its weights stay in the cache. The first light drafter took half the time
  alone and gained nothing in the engine. Empty the caches before each run, or measure in the engine.
- GPTQ with the usual small damping fits its sample too closely when a matrix has many columns. With 8,192 columns and 27,000 sample words, the error was 0.0024
  on the sample and 0.0113 on new text. With damping 0.4 to 2 it was 0.0080.
- A drafter's weights can be rough: 3 bits cost 1 % of the hits. But fewer bits don't help while arithmetic is the limit.
- What is left to win in guessing is foresight, not a cheaper drafter.

## Files

The programs need the engine's headers. Build them like the engine, for example `g++ -O3 -march=icelake-server -mtune=sapphirerapids -ffast-math
-fno-finite-math-only -std=c++20 -pthread -I../custom-engine/src tools/light-drafter/ev.cpp -o ev`. Paths in the Python files point to our working folder.

- `patches/`: 3 and 4 are for the engine of 2026-12-23 19:30 UTC, 7 for the one of 23:40 UTC, 8 goes on top of 7. Apply inside `src/` with `patch -p1`.
- `tools/light-drafter/`: `tp.cpp` records the big model's states, `record-inputs/` holds two engine headers that write down the drafter's inputs,
  `light_prep.py` rounds the weights (9 minutes), `ev.cpp` counts hits and time per draft (`FLUSH=1` empties the caches).
- `tools/agent-text/`: hits by look-back (`evx.cpp`), computed speed (`evp.py`), the judgement refitted (`cal.py`), idea 12 (`views.py`), speed in turns (`ab2.cpp`).
- `tools/ideas/`: the measurements behind ideas 3 to 9 and 11.
- `results/`: the rounds of the light drafter, hits by look-back, speed by look-back.
