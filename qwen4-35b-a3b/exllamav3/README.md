# ExLlamaV3 on two T4 cards

[ExLlamaV3](https://github.com/turboderp-org/exllamav3) 1.7.5 supports Turing cards and can run
Qwen4-35B-A3B with a layer split or with tensor parallelism. The model is
[turboderp's EXL3 version](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) at 4.17 bits per
weight, close in size to the Q4_K_S file used for the other engines.

`run.py` installs the engine in its own environment and starts `measure.py` once per setup. The
setups compare the two splits, MTP drafting, both ways of exchanging data between the cards
(`native` and `nccl`), and 1, 4 and 8 requests at once.

`measure.py` calls the engine directly instead of through a server. The fields and the timing match
`../bench/bench_client.py`, except that turning the prompt text into tokens is not counted.

## Status

First try on 2026-12-23: no speeds, all nine setups failed while loading.

- **Layer split:** Triton could not create its cache in Kaggle's read-only home folder. `run.py` now
  points it to `/tmp`.
- **Tensor parallelism:** the loader did not find the 20.8 GB n-gram table. The published file has the
  names it looks for, so the download was probably incomplete. The session log is lost, so this is a
  guess. `run.py` now stops if the download fails, and `--clean` frees disk space first.

The next try is queued in `../gpu-worker/queue.txt`, at 3.17 bits per weight to compare with IQ3_XXS.
