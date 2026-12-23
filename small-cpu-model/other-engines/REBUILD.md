# Rebuilding the model files

The two model files are too big for the repository. This page and the files next to it are enough to make them again: about
10 minutes of downloading and 6 minutes of quantizing on 4 cores, with about 40 GB of free disk.

| File | Size | SHA-256 |
|---|---|---|
| `ik-iq4ks.gguf`, the model | 8.12 GB | `94c08ad7cf1c659245d8f3ba272c0802f66ca4f71be61291a0dd403e75ece30d` |
| `ds-iq5-s32768.gguf`, the drafter | 0.39 GB | `10d5255f2d0334a2b5341196847d423bfcc561d7a8a5b79e28388c981cdc8701` |

They were built once. Whether a second build gives the same checksums has not been tried.

Copies of both are in the project's own storage, in the folder `models/` next to this page. The model is cut into 17 parts there, because
the storage takes files up to about 500 MB. `cat ik-iq4ks.gguf.part-* > ik-iq4ks.gguf` puts them together.

## What goes in

| Input | From | SHA-256 or size |
|---|---|---|
| `MiniCPM5-15B-A2.5B-BF16.gguf` | Hugging Face, `openbmb/MiniCPM5-15B-A2.5B-GGUF`, revision b88a7997e986 | 30,028,199,968 bytes |
| `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | the same | `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523` |
| `MiniCPM5-15B-A2.5B-DSpark.gguf` | Hugging Face, `openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF`, revision fbb7871fae0a | `13841d58795d722acfe260b30f8ef2bcd7dfa83709309287d399bb7ecd46df9e` |
| `MiniCPM5-15B-A2.5B-imatrix.gguf`, the importance matrix | Hugging Face, `bartowski/MiniCPM5-15B-A2.5B-GGUF` | `2028773b15ab6750ecae6d08be7c8ec1cf7d714b833db027c99093b2b41387b5` |
| `tokenizer.json` | Hugging Face, `openbmb/MiniCPM5-15B-A2.5B` | |
| `token-order.npy` | `tools/count_tokens.py` | 1,044,608 bytes |
| `ik-minicpm5.patch` | this folder, for ik_llama.cpp commit 025ea70 | |

The Q4_K_M file is only needed for its output layer, from which the drafter's short list is copied.

## Commands

Build ik_llama.cpp as the README says, then:

```
python tools/imatrix_to_dat.py MiniCPM5-15B-A2.5B-imatrix.gguf imatrix.dat
llama-quantize --imatrix imatrix.dat --custom-q "attn_k\.weight=iq5_ks_r16,attn_v\.weight=iq5_ks_r16,_shexp\.weight=iq5_ks_r16,^output\.weight=iq5_ks_r16,token_embd\.weight=q4_0" MiniCPM5-15B-A2.5B-BF16.gguf ik-iq4ks.gguf IQ4_KS_R16 4
python tools/short_list.py MiniCPM5-15B-A2.5B-DSpark.gguf MiniCPM5-15B-A2.5B-Q4_K_M.gguf token-order.npy tokenizer.json 32768 ds-short-bf16.gguf
llama-quantize --custom-q "markov_w1=f16,fc\.weight=q8_k_r16,conf_proj=f32" ds-short-bf16.gguf ds-iq5-s32768.gguf IQ5_KS_R16 4
```

The Python scripts need `numpy` and `gguf`.
