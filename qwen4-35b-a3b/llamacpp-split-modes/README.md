# Ways to split the model over two T4s with llama.cpp

Compares layer split (each GPU holds half of the layers) with tensor split (each GPU computes half of every layer),
with direct GPU-to-GPU copies, larger prompt batches, MTP drafting with 1 to 3 tokens, and 8 parallel slots.
Measurements are short, to pick the settings worth a full measurement.

Run: `python sweep.py` next to `bench_client.py` and `tools/llamacpp.py`. `--quick` tries the script on a CPU.
Result: `split_modes.json` and one server log per setting.

Results: none yet.
