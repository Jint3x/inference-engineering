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
| dry run 2 | 4 CPU cores, no GPU | the IQ4_NL table loads with `--ple`, and `layer` and `layer-dflash7` work (drafts accepted: code 32%, prose 10%, chat 16%, from 32 tokens each) |
| 1 | T4 x2, official release b13645 (no NCCL) | stopped after 36 minutes without finishing the first setting. The script hid the folder with the GPU driver, so llama.cpp ran on the CPU (prefill 9 tok/s, decode 3.6). Fixed, and the script now stops if the model is not on the GPUs |
| 2 | T4 x2, own build b13646 with NCCL, and b13645 without | running since 2026-12-23 11:05 UTC |

## Results so far (run 2)

GSQ-RCO Q4_K_S with the IQ4_NL table in memory. Tokens/s, seen from the client. Prefill is the median of 3 prompts
(1 at 16K), decode is one answer of 256 tokens each for code, prose and chat.

| Setting | Prefill 512 / 4K / 16K | Decode code / prose / chat | Peak memory per GPU (MiB) | Mean GPU load |
|---|---|---|---|---|
| `layer` | 926 / 1,414 / 1,337 | 50.1 / 49.5 / 49.9 | 10,283 / 9,955 | 59% / 54% |
| `tensor` (NCCL) | 952 / 1,197 / 1,163 | 53.0 / 53.3 / 53.4 | 10,715 / 10,715 | 89% / 90% |
| `tensor-no-nccl` | 877 / 1,084 / 1,035 | 52.6 / 52.7 / 53.1 | 10,667 / 10,667 | 82% / 78% |

## Dry runs

The dry run used one repeat of 512 prompt tokens and 32 written tokens, so its speeds only show that the script works:
3.3 tokens/s without drafting, and 2.4 to 3.9 with MTP drafting of 2 tokens (38 to 91% of the drafted tokens accepted).
