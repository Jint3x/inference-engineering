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
| 2 | T4 x2, own build b13646 with NCCL, and b13645 without | 2026-12-23 11:05 UTC, two rounds with Q4_K_S finished, IQ3_XXS running |

## Results, first round (run 2)

GSQ-RCO Q4_K_S with the IQ4_NL table in memory, one session. Tokens/s, seen from the client. Prefill is the median of
3 prompts (1 at 16K), decode is one answer of 256 tokens each, without repeats, so differences of a few percent may be
noise.

| Setting | Prefill 512 / 4K / 16K | Decode code / prose / chat | Drafts accepted | Peak memory per GPU (MiB) | Mean GPU load |
|---|---|---|---|---|---|
| `layer` | 926 / 1,414 / 1,337 | 50.1 / 49.5 / 49.9 | - | 10,283 / 9,955 | 59% / 54% |
| `tensor` | 952 / 1,197 / 1,163 | 53.0 / 53.2 / 53.4 | - | 10,715 / 10,715 | 89% / 90% |
| `tensor-no-nccl` | 877 / 1,084 / 1,035 | 52.6 / 52.7 / 53.1 | - | 10,667 / 10,667 | 82% / 78% |
| `tensor-no-nccl-p2p` | 902 / 1,110 / 1,048 | 53.0 / 53.0 / 53.2 | - | 10,667 / 10,667 | 82% / 77% |
| `layer-mtp2` | 870 / 1,122 / 1,041 | 78.1 / 52.5 / 58.2 | 88% / 42% / 52% | 10,293 / 10,617 | 58% / 54% |
| `tensor-mtp2` | 849 / 1,067 / 1,045 | 73.0 / 48.9 / 55.9 | 86% / 38% / 50% | 11,211 / 11,211 | 73% / 72% |
| `layer-dflash7` | 906 / 1,172 / 1,074 | 54.9 / 27.5 / 29.2 | 32% / 8% / 10% | 10,559 / 10,861 | 58% / 52% |
| `layer-ub2048` | 883 / 1,337 / 1,389 | 49.5 / 49.6 / 49.3 | - | 10,743 / 10,369 | 54% / 52% |
| `tensor-ub2048` | 1,069 / 1,449 / 1,428 | 52.6 / 52.5 / 52.6 | - | 11,275 / 11,275 | 91% / 92% |
| `layer-mtp1` | 866 / 1,108 / 1,001 | 68.8 / 56.7 / 60.0 | 94% / 58% / 68% | 10,291 / 10,617 | 54% / 48% |
| `layer-mtp3` | 864 / 1,113 / 1,008 | 81.2 / 43.0 / 56.9 | 82% / 26% / 48% | 10,293 / 10,619 | 49% / 57% |
| `tensor-dflash7` | does not start: llama.cpp stops with a failed check in `ggml-backend-meta.cpp:587` | | | | |

Requests at the same time, total tokens/s for all of them:

| Setting | 1 / 4 / 8 requests | Peak memory per GPU (MiB) | Mean GPU load |
|---|---|---|---|
| `layer-8-users` | 47 / 112 / 129 | 10,513 / 10,151 | 43% / 44% |
| `tensor-8-users` | 52 / 110 / 134 | 10,915 / 10,915 | 78% / 80% |

- **Prefill:** tensor split with prompt batches of 2,048 tokens is fastest at all three lengths.
- **Decode without drafting:** tensor split is about 6% faster than layer split.
- **NCCL:** 8 to 12% faster prefill with tensor split than without it, and the same decode speed. Direct GPU-to-GPU
  copies in the build without NCCL change nothing much.
- **MTP drafting:** speeds up code most, up to 81 tokens/s with 3 drafted tokens. On prose 1 drafted token is best (57)
  and 3 are slower than none. With 2 drafted tokens, layer split is 4 to 7% faster than tensor split. Loading the
  drafter slows prefill down by 6 to 25%.
- **DFlash 2:** few of its drafts are accepted here. It is 10% faster than no drafting on code, and much slower on
  prose and chat.
- **8 requests at once:** 129 to 134 tokens/s in total, 2.6 to 2.8 times one request.

## Results, second round

Same version, table, session and measurements. `ub2048` is a prompt batch of 2,048 tokens, `gpu-sampling` is `-bs`,
and `sure` stops drafting at the first token with a probability below 0.6.

| Setting | Prefill 512 / 4K / 16K | Decode code / prose / chat | Drafts accepted | Peak memory per GPU (MiB) |
|---|---|---|---|---|
| `layer-gpu-sampling` | 887 / 1,369 / 1,291 | 51.4 / 51.2 / 51.0 | - | 10,297 / 9,967 |
| `tensor-gpu-sampling` | 970 / 1,225 / 1,175 | 52.1 / 52.4 / 52.5 | - | 10,715 / 10,715 |
| `layer-ub2048-mtp2` | 882 / 1,085 / 966 | 77.7 / 51.8 / 57.1 | 88% / 42% / 52% | 10,747 / 11,057 |
| `tensor-ub2048-mtp2` | 962 / 1,234 / 1,161 | 73.1 / 48.3 / 55.4 | 86% / 38% / 50% | 12,231 / 12,231 |
| `layer-ub2048-mtp4-sure` | 884 / 1,086 / 982 | 74.1 / 42.6 / 45.0 | 80% / 52% / 56% | 10,751 / 11,059 |
| `tensor-ub2048-mtp4-sure` | 962 / 1,201 / 1,151 | 44.5 / 17.0 / 21.0 | 85% / 41% / 63% | 12,231 / 12,231 |
| `layer-dflash7-sure` | 880 / 1,130 / 1,064 | 60.6 / 40.3 / 39.8 | 58% / 71% / 48% | 10,559 / 10,859 |

- Nothing here beats plain MTP drafting with layer split (first round) at decode.
- Larger batches help prefill with tensor split only, also with MTP on.
- Stopping unsure drafts helps DFlash 2 (code 55 to 61, prose 27 to 40), but it stays behind MTP. It makes MTP
  slower, most of all with tensor split. The cause was not checked.

## Dry runs

The dry run used one repeat of 512 prompt tokens and 32 written tokens, so its speeds only show that the script works:
3.3 tokens/s without drafting, and 2.4 to 3.9 with MTP drafting of 2 tokens (38 to 91% of the drafted tokens accepted).
