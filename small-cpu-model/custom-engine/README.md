# A custom CPU engine for MiniCPM5-15B-A2.5B

An inference engine and a quantizer written from scratch for one model and one kind of CPU: MiniCPM5-15B-A2.5B on a
4-core cloud container (Intel Xeon with AVX-512, VNNI, VBMI and BF16; AMX is used where the CPU has it).

Goal: 50 tokens per second without losing more quality than the official 4-bit file, or a measurement of the ceiling.

## Results so far

Speeds in tokens per second, greedy. The memory of these containers swings between 22 and 65 GB/s by the minute, because
other machines share the host. So programs always take turns, and good and slow hours are listed apart.

| Writing | One word at a time | With guesses |
|---|---|---|
| This engine, good hours | 40 to 42 | code 58 to 67, thinking 56, file edit 53, chat 31, story 28 |
| This engine, a slow evening, five short requests | 22 to 28 | 25 to 56 |
| llama.cpp tuned (`../llama-cpp-speed/`), same evening | 14 to 18 | 16 to 51 |
| llama.cpp unmodified, same evening | 10 to 12 | |

| Agent conversations of 2,495 to 7,341 tokens, one round, the same evening | Writes | Reads the prompt |
|---|---|---|
| This engine | 34.8, 27.0, 27.2, 31.0 | 164 to 224 |
| llama.cpp tuned, with guesses | 24.0, 17.4, 29.4, 21.1 | 112 to 132 |

These two comparisons were made before the last changes to guessing. In one run after them, on a slow machine (25 one word
at a time): code 45, thinking 35, chat 24, story 25, file edit 43.

**So 50 is reached for code, thinking and file edits in good hours, and not for free text or in slow hours.**

Quality is the KL divergence to the original BF16 model, lower is better:

| Test text | This engine | Official Q4_K_M |
|---|---|---|
| Literature, 4,590 scored tokens | 0.0405 +- 0.0012 | 0.0441 |
| General text | 0.0266 +- 0.0021 | not measured |
| Answers in agent conversations of 4,608 tokens | 0.0198 +- 0.0019 | not measured |

On literature the most likely word is the same as the original's in 91.6 % of places, and perplexity is 2.7 % higher.
Guesses don't change the greedy answer beyond rounding: every guess is checked by the model itself.

## The ceiling is memory

For every token the CPU reads the attention weights of all 28 layers and 16 of 160 experts in 27 of them. None of it is
still in the cache when the next token needs it. So without guessing

    tokens per second = memory speed / bytes per token

One token reads 1.252 GB. The engine gets about 88 % of the speed of a plain read (50 of 57 GB/s), and all of it when
the machine is slow. At 57 GB/s that is a ceiling of about 45 tokens per second, and at 25 GB/s of 20. What is left are
fewer bytes, which costs quality, and more than one word per pass, which is what the guesses do.

## How it works

- **Weights** (`qformat.h`, `kernels.h`): strips of 16 rows with 4-bit codes, and one 8-bit scale for 32 columns of a row. A code picks one of
  16 fitted levels. Layer 27 uses trellis codes instead: a weight's value depends on its own bits and on the first bits of
  the next weights in the row, 6 bits together. On real matrices that makes the output error 12 % smaller at 4 bits.
- **Quantizer** (`first-quantizer/`, `src/prep.cpp`): GPTQ, layer by layer, with several scales tried per row and group.
  `convert_v1.cpp` turns the first file format into the current one.
- **Output layer in two steps** (`head.cpp`): a 46 MB sketch of the 535 MB output layer scores all 130,560 words, then the
  exact original rows score the best few thousand. It costs 0.002 KL and saves 100 MB of reading per token.
- **Guesses** (`draft.h`, `lookup.h`, `generate.h`): OpenBMB's drafter
  [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark) guesses up to 7 words in one pass of 5
  small layers and says how sure it is of each. The engine checks as many as give the most words per second, by the measured
  time of a pass. If the last 4 tokens stood somewhere before, the text after that place is copied as a guess, up to 24
  tokens. Two words in one pass need 27 different experts per layer and not 32, eight need 63 and not 128, so checking is cheaper than writing.
- **Earlier text** (`attend.h`): keys and values in BF16 for the matrix unit (AMX), several words at once. After 7,000 tokens,
  a pass with 5 words went from 182 to 122 ms. Without AMX it falls back to 8-bit keys and values with VNNI.
- **Prompt reading** (`reader.h`): 1,024 tokens at a time, with weights unpacked to BF16 tiles for AMX. The last layer only
  stores keys and values, except for the last token.
- **Threads** spin at barriers and help slower ones, because the cores of a shared host are not equally fast.
- **Server** (`server.py` and `serve`): OpenAI-compatible, with streaming, thinking and tool calls. It keeps the common
  beginning of a prompt. MiniCPM5 writes list arguments the Python way, `['a', 'b']`. They arrive as proper JSON.

## Running it

The weights are not in this repository. `first-quantizer/` and `src/` make them from
`openbmb/MiniCPM5-15B-A2.5B` (revision 060a3266) and `openbmb/MiniCPM5-15B-A2.5B-DSpark` (revision 085c6980), in about
45 minutes on 4 cores, with 16 GB of memory and MKL for the quantizer.

    cd src && ./build.sh bench serve                                    # g++ 13, no other library, about a minute
    export MODEL=a4.mcq,last.mcq,head46.mcq SMALL=small DRAFT=draft4s.mcq
    ./bench $MODEL $SMALL speed TOKENS.bin 512 128                      # reading and writing speed
    FAST=1 ./bench $MODEL $SMALL eval eval_a 512                        # KL against NAME.hidden from the original weights
    python3 compare.py --only 0 --new 128 main=../base/bench mine=./bench    # two programs in turns
    python3 server.py --model $MODEL --weights $SMALL --drafter $DRAFT --drafter-original $SMALL/drafter.safetensors

`small/` holds the few original tensors that the engine reads, 1.2 GB (`small_weights.py` makes it). Token files are int32.

## What did not work

- **Fewer bits where they seem not to matter.** `sens.cpp` swaps groups of layers to 3 bits in the running engine and measures
  the loss, and `alloc.py` turns that into bits per matrix. The mix read 9 % less, its predicted loss was the same, but on
  literature it lost more (KL 0.0491). Data: `results/groups.txt`.
- **Measuring one matrix at a time.** Any tiny change, even rounding noise, flips a few expert choices further up, and that
  alone gives a KL of 0.002 to 0.005, as much as the matrix itself (`results/floor.txt`). Only whole groups of layers can be compared.
- **All weights in 3 bits**: KL 0.14.
- **Leaving out experts with little weight**: costs quality.
- **A 3-bit drafter**: 4.6 instead of 5.5 words per pass on code, so it stays at 4 bits.
- **Reading 2 or 4 places at once, other prefetch hints and distances**: nothing on this machine. Another container with
  slower memory did gain 3 to 9 %.
- **A sum in floating point across threads** made prompt reading give slightly different answers from run to run, because
  the order changes. Expert results are now added as whole numbers.

## Files

| Folder | What |
|---|---|
| `src/` | the engine, the server, the current quantizer and the tests of speed and quality |
| `first-quantizer/` | the quantizer of layers 0 to 26, and the converter to the current format |
| `experiments/` | small programs behind single findings |
| `results/versus-*.jsonl` | this engine and llama.cpp in turns, one line per answer |
| `results/quantize.log` | error of every matrix at 3 and 4 bits, and the loss of the whole model |
| `results/groups.txt`, `floor.txt` | loss when a group of layers goes to 3 bits, and the noise of any tiny change |

The test texts are not published, because the agent conversations are private.
