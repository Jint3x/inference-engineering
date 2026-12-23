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

## Results, second round

Same session and measurements. The last two columns are for both copies busy at once.

| Setting | GPU 0 alone: decode code / prose / chat | GPU 0 | GPU 1 |
|---|---|---|---|
| `mtp1` | 56.9 / 45.1 / 43.2 | 56.9 / 46.1 / 45.0 | 63.0 / 50.6 / 49.0 |
| `mtp3` | 58.7 / 32.9 / 31.6 | 59.1 / 34.1 / 33.7 | 66.5 / 38.1 / 37.3 |
| `mtp4-sure` | 58.2 / 36.4 / 39.1 | 58.7 / 37.3 / 39.3 | 64.1 / 37.8 / 41.9 |

`ub2048` (prompt batches of 2,048 tokens) raises prefill at 512 / 4K from 722 / 792 to 850 / 1,009 tokens/s on GPU 0
alone, and to 791 / 924 plus 865 / 1,054 with both busy. Decode stays the same.

Total tokens/s with both copies busy:

| Setting | 2 requests | 8 requests | 16 requests |
|---|---|---|---|
| `np4` (first round) | 87 | 161 | - |
| `np8` | 86 | - | 188 |
| `np4-mtp1` | 111 | 154 | - |

- With 2 requests, one copy per GPU with MTP is the fastest llama.cpp setup so far: 111 against 78 for a split
  without drafting. Splits with drafting were not measured with 2 requests.
- With 8 requests it beats the tensor split of the same version (161 against 128). With 16 they are equal (188
  against 183 and 188).
- Drafting helps when a copy handles one request, not when it handles four.

`results/` has the speed of every run, without the answers.
