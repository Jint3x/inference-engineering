# One full copy per T4 with llama.cpp

Nothing crosses between the GPUs, so two independent requests should run at full speed each. The price is a smaller
version of the model: GSQ-RCO IQ3_XXS needs 14.0 GB per GPU. Its authors report 100.2% of the original model's
average over five benchmarks, against 100.6% over four for Q4_K_S.

Run: `python one_copy.py [setting ...]`. Result: `one_copy.json`, which `--show one_copy.json` prints.

## Results, first round

2026-12-23, T4 x2, llama.cpp b13646, IQ3_XXS, IQ4_NL table in memory, 8K context. Tokens/s, seen from the client.
Prefill is the median of 3 prompts, decode is one answer of 256 tokens each.

One request per copy:

| Setting | Copy | Prefill 512 / 4K | Decode code / prose / chat |
|---|---|---|---|
| plain | GPU 0 alone | 722 / 792 | 43.9 / 43.4 / 42.9 |
| | GPU 0, both busy | 668 / 732 | 42.5 / 43.0 / 43.3 |
| | GPU 1, both busy | 759 / 849 | 46.5 / 46.6 / 46.6 |
| MTP, 2 drafted tokens | GPU 0 alone | 693 / 756 | 57.0 / 39.5 / 39.1 |
| | GPU 0, both busy | 643 / 725 | 57.4 / 40.6 / 41.2 |
| | GPU 1, both busy | 734 / 827 | 65.3 / 45.4 / 45.7 |

4 requests per copy: 78.8 tokens/s in total on GPU 0 alone, and 75.3 + 85.5 = 160.8 with both copies busy.

- Two copies hardly slow each other down. Two requests at once get about 90 tokens/s in total, 8 get 161. Q4_K_S split
  over both GPUs reaches 129 to 134 with 8.
- For a single request a copy on one GPU is slower than a split: 43 to 47 against 50 to 53 tokens/s.
- MTP with 2 drafted tokens helps only on code here.
- Peak memory: 14,007 MiB per GPU, 14,591 with MTP.
- GPU 1 was 7 to 16% faster than GPU 0. The cause was not checked.
