# NInfer-all on two T4 cards

[NInfer-all](https://github.com/iamwavecut/ninfer-all) release 2026-12-23.1 has kernels for Turing
cards and can split Qwen4-35B-A3B over two GPUs in two ways:

- **layers**: the first card runs the first layers, the second card the rest.
- **tensor**: both cards work on every layer and exchange partial results.

`run.py` compares both with and without drafting (MTP and DFlash2) and with 1, 4 and 8 requests at
once. It also tests one smaller model copy per card. The main quantization is ISTA-DASLab
GSQ-RCO Q4_K_S.

## Results so far

T4 x2, 2026-12-23, one repeat each, greedy, INT8 KV cache, times measured at the client. Three repeats
of the best setups are queued. Raw numbers: `results/`. Log: `logs/worker-v4-first-pass.log`.

**Keep the n-gram table in RAM.** Tokens/s without drafting:

| Split | Table | Prefill 626 | 4,408 | 17,403 | 35,172 tokens | Decode code | prose | chat |
|---|---|---|---|---|---|---|---|---|
| tensor | on disk, first server started | 163 | 214 | 274 | 407 | 54.6 | 53.1 | 52.1 |
| tensor | in RAM | 1,288 | 1,352 | 1,325 | 1,343 | **69.5** | **69.7** | **69.6** |
| layers | on disk, second server started | 882 | 1,155 | 1,440 | 1,438 | 55.6 | 44.4 | 47.3 |
| layers | in RAM | 902 | 1,102 | 1,362 | **1,438** | 56.7 | 56.7 | 56.7 |

- With `--ngram-residency ram` the 20.8 GB table stays in memory. Starting the server then takes about
  4 minutes, instead of 8 to 16 seconds when the model file is still in the file cache.
- With the table on disk, the first server was far slower than the later ones. All setups use the same
  prompts, so later ones probably found their rows in the file cache. Rows with the table on disk are
  therefore not a fair comparison with each other, and that includes the drafting numbers below.
- Memory without drafting: 12,209 + 11,581 MiB (tensor), 11,409 + 11,481 MiB (layers).

**Drafting, table on disk (to be repeated with the table in RAM).** Decode tokens/s, with the share of
drafted tokens that was accepted:

| Setup | Prefill 4,408 | Code | Prose | Chat | GPU memory, MiB |
|---|---|---|---|---|---|
| tensor, MTP 3 | 1,371 | 87.6 (84%) | 46.7 (36%) | 49.0 (53%) | 12,757 + 11,699 |
| layers, MTP 3 | 1,000 | 101.2 (83%) | 49.0 (37%) | 51.9 (51%) | 11,485 + 12,033 |
| tensor, DFlash2 6 | 1,381 | 127.2 (66%) | 49.8 (13%) | 51.2 (15%) | 12,515 + 11,805 |
| layers, DFlash2 6 | not supported by the engine: this drafter needs one device or the tensor split | | | | |
| one IQ2_S copy per card, MTP 3 | 292 (first use of this server) | 97.7 (84%) | 47.7 (36%) | 56.6 (46%) | 14,617 each |

**Several requests at once, table on disk, no drafting.** Total tokens/s (per request in brackets):

| Setup | 1 request | 4 requests | 8 requests |
|---|---|---|---|
| tensor, Q4_K_S | 67.5 (69.2) | 119.2 (30.7) | 154.6 (20.1) |
| layers, Q4_K_S | 55.6 (56.7) | 112.2 (29.0) | 140.2 (18.2) |
| one IQ2_S copy per card | 57.4 (58.7) | 138.9 (40.8) | **207.1** (27.6) |

**How the cards exchange data (tensor split).** At startup the engine times its options and picks one per
size. It chose direct writes into the other card's memory throughout: 15 µs up to about 30 KiB, 30 µs at
about 90 KiB, 68 µs at about 280 KiB and 2.8 ms at 16 MiB (about 6 GB/s).

## IQ3_XXS (queued)

`convert_gguf.py` converts GSQ-RCO IQ3_XXS for NInfer-all on a CPU notebook, and `attach_dflash2.py`
adds the DFlash2 drafter. The
[model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) reports 100.2% of the
original model's benchmark average. We have not checked that ourselves.

At 14.03 GB on the GPU (14.52 GB with the MTP layer) it should just fit one T4. The `iq3-copies-*`
setups put one copy on each card, so nothing crosses between them. To save memory they keep the token
embedding in RAM and read prompts in smaller steps. The `iq3-tensor-*` and `iq3-layers-*` setups split
one copy over both cards.

**Which n-gram table.** These tests use the Q8_0 table (20.3 GiB), the largest that fits in Kaggle's
31 GB of RAM. The [table's page](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all)
recommends BF16 (38.2 GiB) and says never to use IQ4_NL with the GSQ-RCO models. Its own perplexity
test shows no clear difference between the three.

## Running it

The release needs glibc 2.41 and Kaggle has 2.39. The engine is therefore packed with Debian 13's
`libc6`, `libstdc++6`, `libgcc-s1` and `zlib1g`, its interpreter path is changed with `patchelf`, and
the whole bundle is unpacked to `/tmp/eng`. After that, `python run.py [setup ...] [--repeats N]`.
