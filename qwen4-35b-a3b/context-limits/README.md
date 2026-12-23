# How much context fits on two T4 cards

Question: how many tokens of context does Q4_K_S hold in one T4 x2 container with NInfer-all, and how
does that divide over several requests? The plan is two agents per container with about 200,000 tokens each.

## Calculation

The speed tests in `../ninfer-all/` logged the memory the engine reserves. Two runs per split are enough
to separate the parts, and both give the same figure per token. INT8 KV cache, both cards together:

| Split | 1 request x 40,960 | 8 requests x 8,192 | Per request | Per 1,000 tokens |
|---|---|---|---|---|
| tensor | 575 MiB | 1,316 MiB | 62 MiB | 12.5 MiB |
| tensor, MTP | 621 MiB | 1,390 MiB | 62 MiB | 13.7 MiB |
| layers | 524 MiB | 1,234 MiB | 62 MiB | 11.3 MiB |

Each request also needs 62 MiB for a snapshot of its state. The free memory of the fuller card then gives
these estimates:

| Setup | 1 request | 2 requests | 4 requests | 8 requests |
|---|---|---|---|---|
| tensor | 450,000 | 220,000 each | 105,000 each | 48,000 each |
| tensor, DFlash2 | 400,000 | 195,000 each | 92,000 each | not calculated |
| tensor, MTP | 320,000 | 155,000 each | 72,000 each | 32,000 each |
| layers, prompts read in steps of 1,024 | 780,000 | 380,000 each | 180,000 each | not calculated |

- The model itself allows 1,048,576 tokens per request (`max_position_embeddings`).
- Every request gets a window of the same size, reserved when the server starts. NInfer-all can share one
  pool between requests (`--kv-page-budget`) only on a single GPU, according to its documentation.

## Check

`run.py` starts the server with two windows of 200,704 tokens, without drafting and with DFlash2 and MTP.
If a setup does not fit, it reads prompts in smaller steps, which needs less working memory. Then two
agents work at the same time: each reads part of Python's own library, writes a module, and rewrites it
in a second turn. It also sends requests that go past a small window. No results yet.
