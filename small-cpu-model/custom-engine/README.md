# A custom CPU engine for MiniCPM5-15B-A2.5B

An inference engine and a quantizer written from scratch for one model and one kind of CPU: MiniCPM5-15B-A2.5B on a
4-core cloud container (Intel Xeon with AVX-512, VNNI, VBMI and BF16; AMX is used where the CPU has it).

Goal: 50 tokens per second without losing more quality than the official 4-bit file, or a measurement of the ceiling.

## Results

Speeds in tokens per second, greedy. The memory of these containers swings between 22 and 65 GB/s, because other machines
share the host. So the programs take turns, and there is a table for a fast and one for a slow time.

**Fast morning** (a plain read gets 44 to 51 GB/s, `results/versus-fast-hour.jsonl`; short requests are the mean of two rounds, conversations one round):

| Short requests | code | thinking | chat | story | file edit |
|---|---|---|---|---|---|
| **This engine, with guesses** | 63 | 51 | 40 | 35 | 64 |
| This engine, one word at a time | 34 | 34 | 34 | 34 | 33 |
| llama.cpp tuned (`../llama-cpp-speed/`), with guesses | 42 | 39 | 29 | 24 | 44 |

| Agent conversations, tokens in the prompt | 2,495 | 4,603 | 5,394 | 7,341 | 12,735 | 15,230 |
|---|---|---|---|---|---|---|
| **This engine writes** | 36 | 39 | 45 | 38 | 40 | 43 |
| llama.cpp tuned, with guesses, writes | 35 | 25 | 29 | 19 | 17 | 19 |
| **This engine reads the prompt** | 330 | 306 | 324 | 306 | 277 | 262 |
| llama.cpp tuned, with guesses, reads the prompt | 165 | 151 | 148 | 138 | 111 | 98 |

So 50 is reached for code, thinking and file edits while the memory is fast. Chats, stories and agent conversations stay
at 35 to 45, and slow hours are below 50 everywhere.

**Slow evening before** (mean of two rounds, `results/versus-final.jsonl`):

| Short requests | code | thinking | chat | story | file edit |
|---|---|---|---|---|---|
| **This engine, with guesses** | 43 | 32 | 24 | 20 | 43 |
| This engine, one word at a time | 26 | 21 | 18 | 18 | 20 |
| llama.cpp tuned (`../llama-cpp-speed/`), with guesses | 30 | 28 | 20 | 16 | 30 |
| llama.cpp tuned, one word at a time * | 17 | 17 | 16 | 16 | 16 |
| llama.cpp unmodified, one word at a time * | 10 | 10 | 9 | 10 | 9 |

| Agent conversations, tokens in the prompt | 2,495 | 4,603 | 5,394 | 7,341 | 13,021 | 13,273 | 13,793 | 14,715 |
|---|---|---|---|---|---|---|---|---|
| **This engine writes** | 33 | 28 | 28 | 32 | 28 | 28 | 29 | 25 |
| llama.cpp tuned, with guesses, writes | 28 | 19 | 18 | 14 | 16 | 13 | 12 | 15 |
| **This engine reads the prompt** | 206 | 201 | 180 | 194 | 220 | 228 | 208 | 221 |
| llama.cpp tuned, with guesses, reads the prompt | 148 | 122 | 116 | 106 | 90 | 98 | 83 | 84 |

\* From another comparison earlier that evening (`results/versus-night.jsonl`).

The four conversations from 13,021 tokens on were measured two hours later with the newest version, one round each (`results/versus-long.jsonl`).
The other numbers are from before the last changes: reading short new texts became about 20 % faster, and the server learned to keep several conversations.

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

One token reads 1.252 GB. One core gets 13.6 GB/s here and four cores get 52 to 54, whatever the order of the reads: a core
can only wait for a limited number of cache lines at once (`../streaming-from-ram/`). The engine gets about 88 % of the speed of a plain read (50 of 57 GB/s), and all of it when
the machine is slow. At 57 GB/s that is a ceiling of about 45 tokens per second, and at 25 GB/s of 20. What is left are
fewer bytes, which costs quality, and more than one word per pass, which is what the guesses do.

## How it works

- **Weights** (`qformat.h`, `kernels.h`): strips of 16 rows with 4-bit codes, and one 8-bit scale for 32 columns of a row. A code picks one of
  16 fitted levels. Loading the model puts two strips together and orders the codes so that unpacking 128 weights takes 3 instructions. Layer 27 uses trellis codes instead: a weight's value depends on its own bits and on the first bits of
  the next weights in the row, 6 bits together. On real matrices that makes the output error 12 % smaller at 4 bits.
- **Quantizer** (`first-quantizer/`, `src/prep.cpp`): GPTQ, layer by layer, with several scales tried per row and group.
  `convert_v1.cpp` turns the first file format into the current one.
- **Output layer in two steps** (`head.cpp`): a 46 MB sketch of the 535 MB output layer scores all 130,560 words, then the
  exact original rows score the words within 10 of the best one, at most 4,096. It saves 100 MB of reading per token. The best word was the
  right one in all of 6,000 places. The quality numbers above use a margin of 14, which costs 0.002 KL.
- **Guesses** (`draft.h`, `lookup.h`, `generate.h`): OpenBMB's drafter
  [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark) guesses up to 7 words in one pass of 5
  small layers and says how sure it is of each. The engine checks as many as give the most words per second, by the measured
  time of a pass. If the last 4 tokens stood somewhere before, the text after that place is copied as a guess, up to 24
  tokens. Its own confidence is too high, so the engine corrects it with the share of the best word among the drafter's
  candidates (fitted weights). That made answers with guesses 7 to 13 % faster. The drafter only looks at the newest 6,144 tokens: beyond
  about 8,000 it guesses worse. In eight agent conversations of 13,000 to 15,000 tokens, writing got 16 % faster on average (`results/drafter-look-back.txt`). Two words in one pass need 27 different experts per layer and not 32, eight need 63 and not 128, so checking is cheaper than writing.
- **Earlier text** (`attend.h`): keys and values in BF16 for the matrix unit (AMX), several words at once. After 7,000 tokens,
  a pass with 5 words went from 182 to 122 ms. The next keys and the values are fetched line by line next to the
  work, because the CPU's own prefetching stops at every 4 KB. Without AMX it falls back to 8-bit keys and values with VNNI.
- **Fetch list** (`tape.h`): every core knows which weights it reads next, across blocks, layers and barriers. One cursor asks for
  them ahead of the work, also while the core only computes or waits. It changes no result. One word per pass got 2 to 5 % faster on
  one container and 15 to 20 % on another.
- **Prompt reading** (`reader.h`): 1,024 tokens at a time, with weights unpacked to BF16 tiles for AMX. A tile row holds 32 weights
  with one scale, so a table of 256 scales times 16 levels gives them finished, without arithmetic. That matters most for
  short new texts such as tool results: 110 tokens take about 670 ms, before 830. The last layer only stores keys and values, except for the last token.
- **Starting** (`save_ready`, `load_ready` in `engine.h`): a ready file holds the weights the way they lie in memory, and 16 threads read it straight to
  its place. The weights load in 3.3 s and not 14 to 17 (`../streaming-from-ssd/`). A file from an engine with another layout is refused.
- **Threads** spin at barriers and help slower ones, because the cores of a shared host are not equally fast.
- **Server** (`server.py` and `serve`): OpenAI-compatible, with streaming, thinking and tool calls. It keeps the common
  beginning of a prompt, and keeps the keys and values of other conversations in memory (`PARK_MB`, 34 MB per 1,000 tokens).
  Two agents taking turns with 4,500 tokens each wait 0.5 s for an answer and not 20 s. `<s>` and `</s>` in a text are read and written as plain characters. As special tokens, which is
  what the tokenizer makes of them, the model can't copy an HTML tag such as `<s>`. MiniCPM5 writes list arguments the Python way, `['a', 'b']`. They arrive as proper JSON.

## Running it

The weights are not in this repository. `first-quantizer/` and `src/` make them from
`openbmb/MiniCPM5-15B-A2.5B` (revision 060a3266) and `openbmb/MiniCPM5-15B-A2.5B-DSpark` (revision 085c6980), in about
45 minutes on 4 cores, with 16 GB of memory and MKL for the quantizer.

    cd src && ./build.sh bench serve                                    # g++ 13, no other library, about a minute
    export MODEL=a4.mcq,last.mcq,head46.mcq SMALL=small DRAFT=draft4s.mcq
    ./bench $MODEL $SMALL speed TOKENS.bin 512 128                      # reading and writing speed
    ./bench $MODEL $SMALL save minicpm5.ready                           # 9 GB; then MODEL=minicpm5.ready starts in 3 s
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
- **A drafter with one scale per row and per column**, made for the matrix unit. Its pass is faster, but its guesses are a bit worse. On 40
  requests that was 2 % slower here (`results/light-drafter.txt`), and 3 to 6 % faster on a container with faster memory.
- **A fetch list that asks for 8 lines at once**: 7 to 11 % slower passes here, 0 to 2 % faster on another container (`results/fetch-eight-lines.txt`).
- **Reading 4 places in memory at once**: 4 to 6 % faster for one word per pass and 3 to 6 % slower from 3 words on. The fetch
  list does better, so it is only used without it.
- **Keys and values in 8 bits**: 2 to 4 % faster passes after 14,000 tokens. The loss is too small to see in one test, because any
  tiny change moves the KL by up to 0.001. With rounding 4 times as coarse it is clear, and scaled back by the square it
  is about 0.001 for one scale per position and 0.0005 for one per 32 numbers. Most of it comes from the keys. Keys more exact than BF16 don't help either.
- **The matrix unit for the dense matrices**: the scale of every 32 columns sends each product back to floats, which eats the gain.
- **A sum in floating point across threads** made prompt reading give slightly different answers from run to run, because
  the order changes. Expert results are now added as whole numbers.

## Files

| Folder | What |
|---|---|
| `src/` | the engine, the server, the current quantizer and the tests of speed and quality |
| `first-quantizer/` | the quantizer of layers 0 to 26, and the converter to the current format |
| `experiments/` | small programs behind single findings |
| `results/versus-*.jsonl` | this engine and llama.cpp in turns, one line per answer (`fast-hour`, `final` and `long` are the ones above) |
| `results/quantize.log` | error of every matrix at 3 and 4 bits, and the loss of the whole model |
| `results/groups.txt`, `floor.txt` | loss when a group of layers goes to 3 bits, and the noise of any tiny change |

The test texts are not published, because the agent conversations are private.
