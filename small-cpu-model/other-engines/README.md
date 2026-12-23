# MiniCPM5-15B-A2.5B on engines other than llama.cpp

Goal: 50 tokens per second on the CPU of our cloud containers without giving up quality, or a measurement that shows
what stops it. Machine: 4 cores of a Xeon at 2.1 GHz with AVX-512, VNNI, BF16 and AMX, 15 GB of memory. Reading memory
tops out at about 60 GB/s. All numbers are from 2026-12-23, one container, 4 threads, in tokens per second.

## Best so far

ik_llama.cpp with `ik-minicpm5.patch`, a 4.25-bit file, and openbmb's DSpark drafter. 120 new tokens, temperature 0:

| Setup | Code | Thinking | Story | Chat | File edit | Reading |
|---|---|---|---|---|---|---|
| no drafting | 31.8 | 31.2 | 29.4 | 31.6 | 30.1 | 207 |
| drafts of 3 tokens | 35.8 | 47.3 | 27.2 | 27.4 | 49.1 | 207 |
| the same, stopping where the drafter is unsure | 38.7 | 46.2 | 29.6 | 30.2 | 46.5 | 198 |
| for comparison: stock llama.cpp b13656, official Q4_K_M, DSpark, drafts of 3 | 10.1 | 13.8 | 9.1 | 10.4 | 14.1 | |

Drafting does not change the answers: at temperature 0 the texts of all runs are identical, letter for letter, to the one
without drafting. Runs differ by up to 10%, so small gaps mean nothing.

The row with the stop rule comes from answers of 160 tokens, the others from 120.

Long conversations, without drafting (`tools/longrun.sh`), answering / reading:

| Tokens of context | ik's attention, F16 cache | matrix units, BF16 cache |
|---|---|---|
| 454 | 31.7 / 209 | 30.9 / 198 |
| 1,748 | 27.0 / 158 | 29.0 / 217 |
| 3,290 | 25.1 / 113 | 29.3 / 193 |
| 6,815 | 20.5 / 76 | 24.2 / 162 |
| 10,726 | 16.5 / 50 | 23.3 / 120 |

## Quality

Distance from the full-precision model, 18 chunks of 512 tokens from War and Peace (`tools/kl.sh`):

| File | Mean KL divergence | Same top token | Perplexity ratio |
|---|---|---|---|
| official Q4_K_M | 0.0441 | 90.9% | 1.033 |
| **our 4.25-bit file (IQ4_KS_R16 and IQ5_KS_R16)** | 0.0664 | 88.5% | 1.047 |
| the fast llama.cpp file | 0.0790 | 87.0% | 1.038 |
| the same, BF16 cache and matrix units | 0.0668 | 88.1% | 1.047 |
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

## How to run it

```
git clone https://github.com/ikawrakow/ik_llama.cpp && cd ik_llama.cpp && git checkout 025ea70
git apply ../ik-minicpm5.patch
cmake -B build -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j 4 --target llama-server llama-quantize llama-perplexity
```

Files, both from openbmb's full-precision (BF16) GGUFs. `imatrix.dat` is openbmb's importance matrix, converted with
`tools/imatrix_to_dat.py`, because ik cannot read the GGUF form:

```
llama-quantize --imatrix imatrix.dat --custom-q "attn_k\.weight=iq5_ks_r16,attn_v\.weight=iq5_ks_r16,_shexp\.weight=iq5_ks_r16,^output\.weight=iq5_ks_r16,token_embd\.weight=q4_0" MiniCPM5-BF16.gguf ik-iq4ks.gguf IQ4_KS_R16 4
llama-quantize --custom-q "markov_w1=f16,fc\.weight=q8_k_r16,conf_proj=f32" DSpark-BF16.gguf ds-iq5.gguf IQ5_KS_R16 4
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 llama-server -m ik-iq4ks.gguf -t 4 -c 16384 -ctk bf16 -ctv bf16 -np 1 --jinja -thp -md ds-iq5.gguf -cd 1024 --spec-type dspark:n_max=3,p_min=0.5
```

`-cd 1024` limits how far back the drafter looks. openbmb advises `--min-p 0` for this model, since the default of 0.05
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

One token reads about 1.37 GB: experts 718 MB, attention projections 376 MB, output layer 175 MB, the rest 100 MB.
At 60 GB/s that is 23 ms, so about 43 tokens per second is the most this file can do without drafting. We are at 32 ms.
Checking a drafted token costs 9 to 13 ms more, because it needs mostly different experts. A draft costs about 13 ms.

## Files

- `tools/`: `try.sh` and `ask.py` (five prompts), `longrun.sh` and `long.py` (growing context), `kl.sh` (quality), `conf.py` (is the
  drafter's certainty right), `opsum.py` (time per operation, needs `IK_PRINT_TIMING` 1 in `ggml.c`), and the scripts for the other engines.
  Paths point to the container's work folder.
- `kernel-tests/`: `stream.cpp` tries kernel variants on weights that are not in cache, `pieces.cpp` and `kern.cpp` by size of the
  piece, `memory_read.c` measures plain reading. Testing on small pieces read again and again flatters a kernel: they stay
  in the 260 MB cache of these machines.
- `results/`: `ask.jsonl` and `long.jsonl`, one line per run.
