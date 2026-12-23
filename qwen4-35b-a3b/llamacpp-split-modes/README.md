# Ways to split the model over two T4s with llama.cpp

Compares layer split (each GPU holds half of the layers) with tensor split (each GPU computes half of every layer),
with direct GPU-to-GPU copies, larger prompt batches, MTP drafting with 1 to 3 tokens, and 8 parallel slots.
Measurements are short, to pick the settings worth a full measurement.

Run: `python sweep.py` next to `bench_client.py` and `tools/llamacpp.py`. `--quick` tries the script on a CPU.
Result: `split_modes.json` and one server log per setting.

## Runs

| Run | Machine | State |
|---|---|---|
| dry run | 4 CPU cores, no GPU | works with `layer` and `layer-mtp2`, the only two settings tried |
| 1 | T4 x2, official release b13645 (no NCCL) | running since 2026-12-23 09:58 UTC |

The dry run used one repeat of 512 prompt tokens and 32 written tokens, so its speeds only show that the script works:
3.3 tokens/s without drafting, and 2.4 to 3.9 with MTP drafting of 2 tokens (38 to 91% of the drafted tokens accepted).
