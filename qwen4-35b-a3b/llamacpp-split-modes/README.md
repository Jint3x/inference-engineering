# Ways to split the model over two T4s with llama.cpp

Compares layer split (each GPU holds half of the layers) with tensor split (each GPU computes half of every layer),
with NCCL and without, with direct GPU-to-GPU copies, larger prompt batches, MTP and DFlash 2 drafting, and 8 parallel
slots. Measurements are short, to pick the settings worth a full measurement.

Run: `python sweep.py [setting ...]`. `--size quick` tries the script on a CPU, `--size full` measures longer prompts
with 3 repeats. Result: `split_modes.json` and one server log per setting.

The n-gram table is kept in memory (`/dev/shm`), as its IQ4_NL version, because the model and the Q8_0 table together
are larger than the machine's 31 GB. `--table Q8_0` uses the larger table instead.

## Runs

| Run | Machine | State |
|---|---|---|
| dry run | 4 CPU cores, no GPU | works with `layer` and `layer-mtp2`, the only two settings tried |
| 1 | T4 x2, official release b13645 (no NCCL) | stopped after 36 minutes without finishing the first setting. The script hid the folder with the GPU driver, so llama.cpp ran on the CPU (prefill 9 tok/s, decode 3.6). Fixed, and the script now stops if the model is not on the GPUs |

The dry run used one repeat of 512 prompt tokens and 32 written tokens, so its speeds only show that the script works:
3.3 tokens/s without drafting, and 2.4 to 3.9 with MTP drafting of 2 tokens (38 to 91% of the drafted tokens accepted).
