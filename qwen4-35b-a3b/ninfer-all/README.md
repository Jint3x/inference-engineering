# NInfer-all on two T4 cards

[NInfer-all](https://github.com/iamwavecut/ninfer-all) release 2026-12-23.1 has kernels for Turing
cards and can split Qwen4-35B-A3B over two GPUs in two ways:

- **layers**: the first card runs the first layers, the second card the rest.
- **tensor**: both cards work on every layer and exchange partial results.

`run.py` compares both with and without drafting (MTP and DFlash2) and with 1, 4 and 8 requests at
once. It also tests one smaller model copy per card. The main quantization is ISTA-DASLab
GSQ-RCO Q4_K_S.

## Results with Q4_K_S

T4 x2, 2026-12-23, greedy, INT8 KV cache, Q8_0 n-gram table held in RAM, times measured at the client.
Tokens/s, median of three runs. Raw numbers: `results/2026-12-23-q4-three-repeats.json`.

| Setup | Prefill 626 | 4,408 | 17,403 | 35,172 tokens | Decode code | prose | chat | GPU memory, MiB |
|---|---|---|---|---|---|---|---|---|
| tensor | 1,374 | **1,474** | 1,423 | 1,371 | 69.9 | 69.7 | 69.7 | 12,209 + 11,581 |
| tensor, MTP 3 | | 1,333 | | | 130.3 | **78.9** | **92.7** | 12,757 + 11,699 |
| tensor, DFlash2 6 | | 1,380 | | | **153.4** | 73.6 | 77.4 | 12,515 + 11,805 |
| layers | 951 | 1,128 | 1,402 | **1,488** | 56.7 | 56.9 | 56.9 | 11,409 + 11,481 |
| layers, MTP 3 | | 1,008 | | | 110.7 | 69.5 | 80.5 | 11,487 + 12,033 |

- Share of drafted tokens accepted on code, prose and chat: MTP 84%, 38% and 51%; DFlash2 66%, 12%
  and 14% (tensor split).
- DFlash2 does not run with the layer split: the engine needs one device or the tensor split for it.

**Several requests at once** (one run each). Total tokens/s, per request in brackets:

| Setup | 1 request | 4 requests | 8 requests |
|---|---|---|---|
| tensor | 67.6 (68.9) | 152.0 (39.4) | **196.6** (25.7) |
| tensor, MTP 3 | **123.2** (127.9) | **163.1** (45.1) | 188.7 (24.8) |
| layers | 55.6 (56.8) | 128.9 (33.4) | 164.6 (21.6) |

The single request is the code prompt; the larger groups mix all three prompts.

**How the cards exchange data (tensor split).** At startup the engine times its options and picks one per
size. It chose direct writes into the other card's memory throughout: 15 µs up to about 30 KiB, 30 µs at
about 90 KiB, 68 µs at about 280 KiB and 2.8 ms at 16 MiB (about 6 GB/s).

## Why the n-gram table must be in RAM

First pass, one run each, no drafting:

| Split | Table | Prefill 626 | 4,408 | 17,403 | 35,172 tokens | Decode code | prose | chat |
|---|---|---|---|---|---|---|---|---|
| tensor | on disk, first server started | 163 | 214 | 274 | 407 | 54.6 | 53.1 | 52.1 |
| tensor | in RAM | 1,288 | 1,352 | 1,325 | 1,343 | 69.5 | 69.7 | 69.6 |
| layers | on disk, second server started | 882 | 1,155 | 1,440 | 1,438 | 55.6 | 44.4 | 47.3 |
| layers | in RAM | 902 | 1,102 | 1,362 | 1,438 | 56.7 | 56.7 | 56.7 |

- With `--ngram-residency ram`, starting the server takes about 4 minutes. [fast-start](../fast-start/) avoids that.
- With the table on disk, later servers were faster than the first. All setups use the same prompts, so
  they probably found their rows in the file cache. Those runs can't be compared with each other.
- One IQ2_S copy per card, table on disk: 57, 139 and 207 tokens/s in total for 1, 4 and 8 requests.

Raw numbers: the other two files in `results/`. Logs: `logs/`.

## IQ3_XXS (not measured)

`convert_gguf.py` converts GSQ-RCO IQ3_XXS for NInfer-all on a CPU notebook, and `attach_dflash2.py`
adds the DFlash2 drafter. The
[model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) reports 100.2% of the
original model's benchmark average. We have not checked that ourselves.

There are no speeds: the session read the model from Kaggle's attached folder at 20 MB/s, so no server
started within 7 minutes. Q4_K_S was chosen before the next try. The setups are still in `run.py`.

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
