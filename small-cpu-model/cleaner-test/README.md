# A cleaner for the 4-bit model: does a second, more accurate copy help?

**Answer: it works, but a second GPU has better uses.** In long agent runs a cleaner with 6-bit weights removes about a third of the quality loss of the 4-bit model (28 to 39 %), in short texts 19 %. The gain does not grow with the
length of the conversation. A 4-bit file with about 0.4 more bits per weight should do the same without a second device, at about 10 % more reading. The accurate copy alone loses 85 % less.

2026-12-24, simulated on a CPU with MiniCPM5-15B-A2.5B. All speeds for GPUs are calculated, nothing ran on a GPU.

## The idea
One device writes the answer with 4-bit weights. A second one holds a more accurate copy, reads every finished block of 16 words again and sends back its keys and values, which are what the model remembers of those words. The writer never
waits and never takes a word back. It comes from idea 4 of [`../new-algorithm-search-format/`](../new-algorithm-search-format/).

## What was compared
Several versions of the model read the same words side by side. Each one computes with its own weights, and the writer sees the cleaner's memory for older words and its own for the newest ones.
- **Writer:** the real 4-bit file of the [custom engine](../custom-engine/).
- **Cleaner:** the original weights, experts plainly rounded to 6 bits and everything else to 8, about 12 GB. Its memory replaces the writer's 8 words after the end of each block.
- **Slow helper:** blocks of 64 words, 64 words late, as for a slower or distant device.
- **Only before the answer:** the accurate copy reads everything up to the start of each answer, and nothing is repaired while the answer is written. This needs no second device at the same time.
- **3-bit writer:** the experts have the error of the 4-bit file times 2.07, which is what the quantizer measured between 3 and 4 bits. This one is simulated, not a real file.

The loss is the KL divergence from the original model. Smaller is better.

## Results
Long agent runs: three conversations of 12,288 words that MiniCPM5 had with OpenCode. Only words that the model wrote count (9,170 places). Short texts: 18 pieces of 512 words, 4,032 places.

| Version | Run 1 | Run 3 | Run 4 | Mean of the runs | Short texts |
|---|---|---|---|---|---|
| 4 bits, no cleaner | 0.0561 | 0.0195 | 0.0393 | 0.0383 | 0.0378 |
| **4 bits with cleaner** | 0.0343 (-39 %) | 0.0140 (-28 %) | 0.0260 (-34 %) | 0.0248 (-34 %) | 0.0306 (-19 %) |
| 4 bits with a slow helper | 0.0375 (-33 %) | 0.0144 (-26 %) | 0.0302 (-23 %) | 0.0273 (-27 %) | 0.0359 (-5 %) |
| 4 bits, only before the answer | not run | 0.0152 (-22 %) | 0.0346 (-12 %) | | |
| 3 bits with cleaner | 0.0708 (+26 %) | 0.0244 (+25 %) | 0.0522 (+33 %) | 0.0491 (+28 %) | 0.0802 (+112 %) |
| 3 bits, no cleaner | 0.1061 (+89 %) | | | | 0.0974 (+158 %) |
| the 6-bit copy alone | 0.0080 (-86 %) | 0.0031 (-84 %) | 0.0058 (-85 %) | 0.0056 (-85 %) | 0.0060 (-84 %) |

The error of the cleaner's percentages is 4, 7 and 2 points in the three runs and 1 point in the short texts.

**Does the gain grow in long conversations? No.** The last 2,048 words of each run were read twice, once with the whole history and once with a history that starts at word 8,192:

| The same words | Whole history (10,000 to 12,000 words) | Short history (2,000 to 4,000 words) |
|---|---|---|
| 4 bits, no cleaner | 0.0381 | 0.0417 |
| 4 bits with cleaner | 0.0277 (-26 %) | 0.0277 (-35 %) |

The loss of the plain 4-bit model does not grow with the length either, so small errors in the memory do not add up here. Agent runs gain more than the short texts, perhaps because their answers copy much from earlier text, but I did not test why.

**A 3-bit writer** reads 13 % less, but even with the cleaner it loses about a quarter to a third more than the plain 4-bit writer in agent runs, and twice as much in short texts.

## What it would mean on two GPUs (calculated)
Assumed: a T4 with 225 GB/s, which is 70 % of what the data sheet says, and only the reading of weights counts.

| Words per block | Cleaner reads | Time for a block | The writer needs for these words |
|---|---|---|---|
| 4 | 3.4 GB | 15 ms | 24 ms |
| 8 | 4.5 GB | 20 ms | 47 ms |
| **16** | 5.9 GB | 26 ms | 94 ms |
| 64 | 8.5 GB | 38 ms | 377 ms |

- The cleaner keeps up easily. It would be 4 to 5 words late, so the 8 words of the test are on the safe side. A helper with 50 GB/s needs 169 ms for 64 words and would be 29 words late.
- **The same quality without a second GPU:** between the 4-bit and the 6-bit copy each further bit divides the loss by about 2.6. A third less loss is therefore worth about 0.4 bits per weight, or 10 % more reading. This is interpolated, no such file was made.
- **The same second GPU as a checker:** the accurate copy checks the words of the 4-bit writer and takes wrong ones back. That gives the full quality of the 6-bit copy, 85 % less loss instead of a third. It costs speed at every wrong word,
  roughly 30 % by my estimate (5 % wrong words, about 8 words lost each time).
- So the cleaner fits only where the writer must not lose any speed and never wait, for example with a slow or distant helper. There it still removes about a quarter of the loss in agent runs.

## Worth keeping
- **Read the text before an answer accurately.** That alone removed 12 and 22 % of the loss in two runs. The principle is published. It needs a second copy of the weights in memory or on the SSD, and slower reading of prompts.
- **Plain rounding to 6 bits is not good everywhere.** In the attention it was worse than the 4-bit file, whose rounding cancels its errors: -36.9 against -45.7 dB for keys and values. A first cleaner with plain 6 bits everywhere had a KL of
  0.024 and hardly helped (0.0454 instead of 0.0471). With 8 bits outside the experts it was 0.006.
- **Compare only words that the model writes.** On the tool descriptions and user texts at the start of an agent run the original model itself is lost (loss of 5.3 per word), and the KL there is about 0.7. That hides everything else.

## Limits
- All versions read a text that already existed. If a small error makes the model write a different word, the conversation goes another way, and this test does not see that.
- Three agent runs with one agent program, one model. Run 1 was compared at every second word.
- The arithmetic itself adds a KL of about 0.0015 between two versions.

## Running it
`code/cleaner.cpp` needs the headers of [`../custom-engine/src/`](../custom-engine/src/) as `../eng/` and `two.h` from [`../new-algorithm-search-format/code/`](../new-algorithm-search-format/code/), the original weights and the 4-bit file:

    g++ -O3 -march=native -ffast-math -fopenmp -std=c++20 cleaner.cpp -lmkl_rt -o cleaner
    ./cleaner HF a4.mcq,last.mcq eval_a.bin 512 9216 64 2 out.f32 4 6 '4<e:16:8' '4<6:16:0' '4<6:16:8' '4<6:64:64' 3 '3<6:16:8'
    WRITTEN=talk4.mask ./cleaner HF a4.mcq,last.mcq talk4.bin 12288 12288 64 1 w-talk4.f32 4 6 '4<6:16:8' '4<6:64:64' '4<6:turn' '3<6:16:8'

The first run takes 6 minutes, a long conversation 16 to 18 on 4 cores. `talks.py` makes the word files from recorded agent runs, `read.py` and `sum.py` print the tables with paired errors. Outputs are in `results/`. The conversations themselves are not here.
