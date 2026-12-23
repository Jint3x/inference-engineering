# How much context fits on two T4 cards

Question: how many tokens of context does Q4_K_S hold in one T4 x2 container with NInfer-all, and how
does that divide over several requests?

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

| Setup | 1 request | 4 requests | 8 requests |
|---|---|---|---|
| tensor | 450,000 | 105,000 each | 48,000 each |
| tensor, MTP | 320,000 | 72,000 each | 32,000 each |
| layers, prompts read in steps of 1,024 | 780,000 | 180,000 each | not calculated |

- The model itself allows 1,048,576 tokens per request (`max_position_embeddings`).
- Every request gets a window of the same size, reserved when the server starts. NInfer-all can share one
  pool between requests (`--kv-page-budget`) only on a single GPU, according to its documentation.

## Check

`run.py` looks for the largest windows that start, and sends requests that go past a small window.
No results yet.
