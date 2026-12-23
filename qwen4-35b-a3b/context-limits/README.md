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

**Checked in [fast-start](../fast-start/) without filling them:** the server starts with two windows of 200,704 tokens
without drafting (507 MiB free on the fuller card) and two of 180,224 with DFlash2 (463 MiB free). It picked
`--prefill-chunk 1024` by itself. The other sizes are only calculated.

## Expected speed with two agents

Measured with the tensor split and no drafting, short prompts: one request 68.9 tokens/s, four 39.4 each,
eight 25.7 each. The time per round grows almost evenly with the number of requests (14.5, 25.4 and
38.9 ms), which gives about 18 ms, or 55 tokens/s each, for two.

One request slowed from 71 to 67 tokens/s between 626 and 35,172 tokens of context (median of three, over
the 8 tokens written after each prompt). Carrying that on gives:

| Context already read | Each of 2 agents, no drafting | With DFlash2 |
|---|---|---|
| short | 55 tokens/s | 55 (text) to 100 (code) |
| 32,000 tokens | 50 | 50 to 90 |
| 100,000 tokens | 45 | 45 to 80 |
| 200,000 tokens | 40 | 40 to 70 |

- Measured later with two short requests: 58 tokens/s each without drafting, and 73 with DFlash2 (one code and one prose
  prompt, one run). The rows with more context are still estimates.
- Prompts are read at about 1,400 tokens/s in total, measured up to 35,172 tokens.
- The server is ready about 75 seconds after the notebook starts, with [fast_start.py](../fast-start/).
- An agent that reads 150,000 tokens and writes 50,000 needs about 20 minutes, plus the time its tools take.
  This assumes that a new turn reads only the new text (prefix reuse), which these tests had switched off.
