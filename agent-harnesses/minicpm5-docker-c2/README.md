# MiniCPM5 and OpenCode in one cloud container, agent in Docker

Question: does the whole workflow (serve a model, let a coding agent work next to it, keep the trace) give usable
data? A twin experiment ran the same setup with a bug fix instead.

- **Task:** write `summarize_ranges(numbers)` from a short description, such as `[1, 2, 3, 5, 7, 8]` to `'1-3,5,7,8'`.
  13 checks that the agent never sees run after it has stopped.
- **Model:** MiniCPM5-15B-A2.5B, the "fast file" from `small-cpu-model/avx2-kernels/`, at the temperature 1.0 and
  top-p 0.95 of its model card, thinking on, no drafting.
- **Engine:** llama.cpp b13368 with our kernels in an AVX-512 VNNI build, 4 threads, one slot, 65,536 tokens
  of context.
- **Agent:** OpenCode 1.19.6 in its own Docker container, as a normal user without root rights. It sees no variables or
  files of the host. The network is not limited.
- **Machine:** cloud container, Xeon 2.10 GHz, 4 cores, 16 GB of memory. The server takes about 13 GB.

## Results

| Run | Build | Hidden checks | Time | Tool calls | Prompt tokens | New tokens | Reading | Writing |
|---|---|---|---|---|---|---|---|---|
| `20261223-1342` | first | 13 of 13 | 353 s | 4 | 7,655 | 692 | 35.5 tokens/s | 5.2 tokens/s |
| `20261223-1355` | first | 13 of 13 | 404 s | 3 | 7,522 | 1,095 | 38.4 tokens/s | 5.3 tokens/s |
| `20261223-1421` | faster | 13 of 13 | 351 s | 6 | 8,041 | 2,506 | 52.7 tokens/s | 13.3 tokens/s |
| `20261223-1430` | faster | 13 of 13 | 258 s | 9 | 8,342 | 2,084 | 63.3 tokens/s | 17.0 tokens/s |

Every run's full name ends in `_minicpm5-15b-fast_opencode_pyfunc_c2`. "Faster" is llama.cpp b13368 with attention
rewritten for long conversations (commit 8e74e15 in `run.json`). Everything else stayed the same.

- **At the agent's conversation length the faster build writes about 2.7 times as fast.** Both builds in turn on the
  same machine, right after the last run, llama-bench with flash attention, 32 tokens:

  | Context already filled | First build | Faster build |
  |---|---|---|
  | 0 (two rounds) | 22.0 and 22.2 | 25.3 and 26.9 |
  | 2,048 (two rounds) | 14.0 and 15.9 | 21.9 and 22.4 |
  | 7,680 (one round) | 5.5 | 14.9 |

- The machine itself got faster within the hour: at 2,048 the first build gave 11.8 before. At 7,680 that hardly
  matters, 5.5 against 5.2 in the first agent run.
- **The total time fell less, because the agent wrote 2 to 3 times as many tokens.** In both later runs its first draft
  wrote two consecutive numbers as a range. It saw that in its own test and fixed it. In the first two runs the final
  code came at once. With the tokens of `20261223-1342`, the faster build would need about 160 to 200 s instead of 353 s.
- Two runs per build cannot tell whether the extra mistakes are chance (the temperature is 1.0) or come from the build.

All four passes are one easy task. They show that the workflow works and say little about how good the model is.

## Slow at agent lengths, with the first build

The speed tests promised about 20 tokens/s. In the agent run it was 5, because every new token gets more expensive as
the conversation grows, and OpenCode starts at about 7,500 tokens. llama-bench in this container, one run each:

| Context already filled | Decode, tokens/s |
|---|---|
| 0 | 18.9 |
| 2,048 | 11.4 |
| about 7,700 (agent run) | 5.2 |

Reading the first prompt slowed down in the same way, from 61 tokens/s in the first 2,048 tokens to 30 in the third
2,048. Reading took about half of each run or more (216 of 353 s and 196 of 404 s). Turning flash attention off or storing the cache as Q8_0, BF16 or F32 did
not fix it: 10 to 13.5 tokens/s at 2,048. The cause is in llama.cpp's attention code,
and the faster build fixes most of it.

**So measure decode at 8,000 tokens of context too**, not only on an empty one.

## What the trace holds

| File | Content |
|---|---|
| `TASK_a1_t1.jsonl` | events as they happen: tool calls with input and output, text, token counts, thinking |
| `TASK_a1_t1.export.json` | the whole session after it ended, same content with more details |
| `TASK_a1_t1.last-request.txt` | the last request in the model's own format, with the system prompt and tool descriptions |
| `TASK_a1_t1.files.tar` | the agent's folder at the end |
| `run.json`, `checksums.txt`, `server.log` | settings and result, SHA-256 sums, the server's timings |

- `opencode run --format json` leaves thinking out unless `--thinking` is given. The first pass ran without it.
- OpenCode's own files do not hold the system prompt or the tool descriptions. `LLAMA_SERVER_SLOTS_DEBUG=1` makes
  llama-server show the last request in `/slots`, which has both.
- OpenCode counts the thinking as normal output and reports 0 reasoning tokens.

Traces are not in this repository.

## Run it

`ca-bundle.crt` is only needed behind a proxy with its own certificate, as here. Put it and the OpenCode binary (npm
package `opencode-linux-x64`) next to the Dockerfile.

```
docker build --network host -t agent-c2 .
python3 run.py --server LLAMA_SERVER --model MODEL.gguf --runs FOLDER
```
