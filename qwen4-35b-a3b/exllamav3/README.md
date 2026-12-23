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

No results yet: waiting for a T4 x2 session.
