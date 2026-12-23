# MiniCPM5-15B-A2.5B on engines other than llama.cpp

Goal: 50 tokens per second on the CPU of our cloud containers without giving up quality, or a measurement that shows
what stops it. Machine: 4 cores of a Xeon at 2.1 GHz with AVX-512, VNNI, BF16 and AMX, 15 GB of memory. Reading memory
tops out at about 60 GB/s. All numbers are from 2026-12-23, one container, 4 threads, in tokens per second.

The custom engine (`../custom-engine/`, on its own branch until merged) has since passed this setup (42 without drafting at a KL of 0.035, measured there).
What was learned here goes into that engine.

## Best so far

ik_llama.cpp with `ik-minicpm5.patch`, a 4.25-bit file, and openbmb's DSpark drafter with a short word list.

Short conversations, 160 new tokens, temperature 0. Two rounds in turns, both values are shown (`tools/try.sh`):

| Setup | Code | Thinking | Story | Chat | File edit |
|---|---|---|---|---|---|
| no drafting | 27 to 28 | 29 to 30 | 28 to 29 | 29 | 29 to 30 |
| drafts of 3 tokens | 35 to 36 | 32 to 42 | 23 to 26 | 29 to 30 | 50 to 54 |
| **up to 4, stopping where the drafter is unsure** | 35 to 37 | 47 to 48 | 28 to 31 | 26 to 35 | 50 to 60 |
| up to 7, stopping where the drafter is unsure | 32 to 35 | 45 to 48 | 25 to 32 | 31 | 63 |
| for comparison: stock llama.cpp b13656, official Q4_K_M, DSpark, drafts of 3 | 10 | 14 | 9 | 10 | 14 |

Reading a prompt of about 450 tokens runs at 179 to 251.

Inside recorded coding-agent conversations (four cut from SWE-smith trajectories, up to 200 new tokens, `tools/agentrun.sh`):

| Setup | 2,497 tokens | 4,603 | 5,396 | 7,341 |
|---|---|---|---|---|
| no drafting | 31.0 | 24.6 | 26.4 | 23.0 |
| drafts of 3, four runs between 16:21 and 17:11 | 28 to 37 | 26 to 39 | 19 to 22 | 23 to 28 |
| up to 4, stopping where the drafter is unsure | 30.5 | 30.1 | 24.4 | 28.3 |
| prompt lookup (`suffix`) in front of drafts of 3 | 30.2 | 26.2 | 18.4 | 29.6 |
| prompt lookup (`ngram-mod`) in front of drafts of 3 | 30.4 | 31.8 | 19.5 | 24.2 |

Reading runs at 132 to 229 there. Drafting helps much less than in short conversations: 356 of 633 guesses were accepted, and checking
several tokens costs more when the context is long. In the third conversation it is slower than no drafting.

Growing context, without drafting (`tools/longrun.sh`), answering / reading:

| Tokens of context | ik's attention, F16 cache | matrix units, BF16 cache | the same, final version, at a slower moment |
|---|---|---|---|
| 454 | 31.7 / 209 | 30.9 / 198 | 27.5 / 206 |
| 1,748 | 27.0 / 158 | 29.0 / 217 | 27.4 / 190 |
| 3,290 | 25.1 / 113 | 29.3 / 193 | 27.9 / 159 |
| 6,815 | 20.5 / 76 | 24.2 / 162 | 22.6 / 146 |
| 10,726 | 16.5 / 50 | 23.3 / 120 | 21.5 / 118 |

Memory gave 47 to 52 GB/s during the last column, against about 60 in the best moments.

**The same answers?** In the short conversations every run with drafting gave the same text as without, letter for letter. In
the agent conversations two of the four texts differed in some runs. Drafting itself never accepts a token the model
would not pick, but reading 4 tokens at once rounds slightly differently from reading one, which can flip a near tie.

**The machine is shared and noisy.** The same setup can be up to 1.7 times slower a few minutes later. Compare only runs
taken in turns, and more than once.

## Quality

Distance from the full-precision model, 18 chunks of 512 tokens from War and Peace (`tools/kl.sh`):

| File | Mean KL divergence | Same top token | Perplexity ratio |
|---|---|---|---|
| official Q4_K_M | 0.0441 | 90.9% | 1.033 |
| the fast llama.cpp file | 0.0790 | 87.0% | 1.038 |
| **our 4.25-bit file (IQ4_KS_R16 and IQ5_KS_R16)** | 0.0664 | 88.5% | 1.047 |
| the same, BF16 cache and matrix units, first version | 0.0668 | 88.1% | 1.047 |
| **the same, final version (the setup above)** | 0.0672 | 88.4% | |
| 4.25-bit file, leaving out up to 5% of the expert weight | 0.0688 | 88.4% | 1.043 |
| 4.25-bit file, up to 7% | 0.0736 | 87.8% | 1.046 |
| 4.25-bit file, up to 10% (test version) | 0.0808 | | |
| 4.25-bit file, 14 of 16 experts per token | 0.0728 | 87.8% | |
| 4.25-bit file, 12 of 16 experts per token | 0.1025 | 85.8% | 1.077 |

openbmb's official GPTQ weights, put into ik's format, were no closer to the original than our file (0.085 after 5
chunks, where ours stood at the same value), so they are not used.

## What the patch does (for ik_llama.cpp commit 025ea70)

1. **Drafter positions.** ik turned the DSpark drafter's position encoding the wrong way round (NORM instead of NEOX),
   so it accepted 18 to 20% of the drafts on a file edit. After the fix it accepts 89 of 89, like stock llama.cpp.
2. **Reading four places at once.** With one or two tokens per step, the speed is set by how fast weights arrive from
   memory. One thread reading one place gets 43 to 50 GB/s in total, reading four places gets 57 to 60. The kernel now
   works on four groups of 16 rows at once, and fetches 4 KB ahead, continuing into the next expert it was told about.
   Decoding went from 17.4 (stock ik) to 23 to 25 (fetching ahead) to 30.3 (four places).
3. **Asking the drafter how sure it is.** DSpark has a small layer that predicts whether each draft token will be
   accepted. ik ignored it. A draft now stops once the chance that everything up to that token is accepted falls below
   `p_min`. The prediction is honest: where it says 0.45, 0.47 was accepted; at 0.86, 0.80 (`tools/conf.py`).
4. **Smaller drafter window.** ik read the drafter's whole reserved window, even when empty. It now reads only the
   filled part.
5. **Attention on the matrix units (AMX).** This model has 16 query heads per key and value head, and one AMX tile product
   compares exactly 16 heads with 16 earlier tokens. `iqk_flash_attn_amx.cpp` does that when the cache is in BF16
   (`-ctk bf16 -ctv bf16`), the number format the model was published in. Before, ik handled each head on its own.
   It fetches the next piece of the cache from four places ahead of time. One query over 10,752 tokens takes 7.7 ms
   for all layers, four take 15.4 ms (`kernel-tests/attn.cpp`).
6. **A short word list for the drafter.** Most of a draft's time went into scoring all 130,560 tokens. The drafter now
   scores the 32,768 most used ones plus up to 4,096 that appeared in the conversation. A draft of 3 tokens takes 8.9 ms
   instead of 13.3. The model still picks from everything, so this can only cost accepted drafts, not quality.
7. **Several tokens at once.** With 5 to 8 tokens per step the kernel uses one group with reading ahead. 8 tokens take
   92 ms instead of 107.
8. **The server hands the prompt to the drafter.** ik passed an empty prompt to DSpark because it treats every such drafter
   as one for images. Without the prompt the list from point 6 misses names from the conversation (86 of 98
   accepted on the file edit instead of 89 of 89), and prompt lookup in front of the drafter finds nothing.
9. **Prompt lookup and DSpark together.** `--spec-type` can chain a lookup stage (`suffix`, `ngram-mod`) with DSpark, and the
   drafter catches up on tokens the other stage produced. In the agent conversations it saved about one step in eight.
10. **Leaving out the weakest experts.** `-ser 8,0.05` sorts a token's 16 expert weights and drops the smallest while they
    add up to less than 5% of the sum, keeping at least 8. ik had this option but it did nothing. See below.

How many tokens the short list covers, counted on answers it was not built from. Alone / with the tokens of the conversation:

| Tokens in the list | Thinking | Coding agent | Chat |
|---|---|---|---|
| 16,384 | 98.9% / 99.7% | 97.3% / 99.8% | 92.6% / 95.9% |
| **32,768** | 99.8% / 99.9% | 99.2% / 99.9% | 97.1% / 98.3% |

The counts come from OpenThoughts-114k, SWE-smith trajectories and UltraChat 200k (`tools/count_tokens.py`).

## How to run it

```
git clone https://github.com/ikawrakow/ik_llama.cpp && cd ik_llama.cpp && git checkout 025ea70
git apply ../ik-minicpm5.patch
cmake -B build -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j 4 --target llama-server llama-quantize llama-perplexity
```

The model file and the drafter are too big for the repository. `REBUILD.md` lists where the inputs come from, the commands and the
checksums. The importance matrix is bartowski's (the first version of this page wrongly called it openbmb's). Then:

```
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 llama-server -m ik-iq4ks.gguf -t 4 -c 16384 -ctk bf16 -ctv bf16 -np 1 --jinja -thp -md ds-iq5-s32768.gguf -cd 1024 --spec-type dspark:n_max=4,p_min=0.45
```

For file edits `n_max=7` is best, inside
agent conversations `n_max=3,p_min=0`. `-cd 1024` limits how far back the drafter looks. openbmb advises `--min-p 0` for this model, since the default of 0.05
can lead to endless repetition.

## Other engines

| Engine | Result | Verdict |
|---|---|---|
| ik_llama.cpp, unpatched, official Q4_K_M, `-rtr 1` | 16.8 answering, 176 reading | the best base |
| OpenVINO 2027 nightly, official int4 | 7.3 to 7.8 answering, 116 to 174 reading | too slow |
| SGLang CPU 1.0.1, official GPTQ, AMX kernels | about 10 answering, 250 reading | too slow, and see below |
| LiteRT-LM | not run | its published numbers are too low |
| qnm_chat | not run | plain Q4_0 without importance matrix, AVX2 only, reads more bytes per token |
| kt-kernel (KTransformers) | not run | does not support this model |

SGLang loads the weights twice, and the full model did not fit in 15 GB. The numbers are worked out from cuts of
7 layers (32 to 38 ms per token) and 14 layers (49 to 65 ms). It reads prompts quickly, but one token at a time is slow.

## What limits the speed

Memory bandwidth. One token reads about 1.37 GB: experts 718 MB, attention projections 376 MB, output layer 175 MB, the rest
100 MB. At 60 GB/s that is 23 ms, so about 43 tokens per second is the most this file can do without drafting. The best
measured is about 31 ms per token.

Drafting goes past that only where many guesses are right, because each guessed token needs mostly different experts: checking
one costs 9 to 13 ms more, and a draft costs about 9 ms. A step with 4 tokens inside an agent conversation takes 75 ms: experts 36,
attention 12, projections 10, threads waiting for each other 7, output layer 4, the rest 6.

## Leaving out the weakest experts

Every token uses 16 of 160 experts, each with a weight. Dropping the smallest while they add up to less than 5% of the sum
leaves 14.8 on average and costs very little quality: KL 0.0688 instead of 0.0672. It is off unless `-ser 8,0.05` is given.

| Measured in turns | without | with 5% |
|---|---|---|
| answering, `llama-bench`, three pairs | 27.4, 27.5, 27.0 | 28.5, 29.2, 26.4 |
| reading the four agent conversations, mean of two rounds | 154 | 172 |
| answering in them with drafts of 3, mean of two rounds | 25.0 | 26.7 |

Reading gains about 12%. Answering gains a few percent, which is close to the noise, and the last row compares different answers,
because leaving out experts changes the text. For more than 5% the quality loss grows faster than the gain.

## Tried, no gain

- Skipping parts of the attention cache that get almost no weight: only 3% of the blocks qualify.
- Rescaling the remaining expert weights after leaving some out: a larger loss than leaving them alone (0.0696 instead of 0.0684).
- Dropping experts below a fifth of the largest weight: 13.6 of 16 stay, but the KL is 0.162.
- Adding up in floating point instead of integers inside the kernel: only 5 to 10% faster in the kernel test, not used.

## Files

- `tools/`: `try.sh` and `ask.py` (five prompts), `agentrun.sh` and `agent.py` (recorded agent conversations), `longrun.sh` and `long.py`
  (growing context), `kl.sh` (quality), `conf.py` (is the drafter's certainty right), `opsum.py` (time per operation, needs
  `IK_PRINT_TIMING` 1 in `ggml.c`), `count_tokens.py`, `short_list.py`, `cut_conversations.py`, and the scripts for the other engines.
  Paths point to the container's work folder.
- `kernel-tests/`: `stream.cpp` and `stream2.cpp` try kernel variants on weights that are not in cache, `attn.cpp` measures the attention
  kernel and its error, `pieces.cpp` and `kern.cpp` by size of the piece, `memory_read.c` measures plain reading. Testing on small pieces
  read again and again flatters a kernel: they stay in the 260 MB cache of these machines.
- `results/`: `ask.jsonl`, `agent.jsonl` and `long.jsonl`, one line per run, without the texts.
