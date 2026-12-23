# One OpenCode agent in Docker, with MiniCPM5 next to it on a CPU

Does the whole path give usable data: serve a model, let an agent work in its own container, check its work, keep the
trace? Yes, but slowly. `run.py` does all of it for one task: fix a bug in `task/repo/dates.py` that makes a test fail.

- Machine: a cloud container with 4 threads of an Intel Xeon 2.10 GHz (AVX-512 VNNI) and 15 GB of memory. No GPU.
- Model: MiniCPM5-15B-A2.5B, the "fast file" from the small CPU model work, on llama.cpp b13368 with those kernels.
  No drafting, 65,536 tokens of context.
- Agent: OpenCode 1.19.6 as a normal user in a Docker container, able to read, write and run anything there. The model
  server runs outside, so the agent cannot stop it. It has internet access, but in
  this run HTTPS failed there for want of the machine's proxy certificates. `--ca`, added afterwards, fixes that.

Docker works in this cloud container. It does not work in Kaggle notebooks, see [container-check](../container-check/).

## Result

One run, `results/20261223-1341_minicpm5-15b-fast_opencode_pyfix_c1.json`:

| Solved | Time | Prompt tokens read | New tokens | Tool calls | Reading | Answering |
|---|---|---|---|---|---|---|
| yes, test unchanged, hidden check passed | 350 s | 8,192 | 526 | 6 | 34.5 tokens/s | 4.8 tokens/s |

- 197 of the 350 seconds went into reading OpenCode's first prompt (7,356 tokens). Later turns read only what was new.
- The agent listed the folder, read both files, ran the test, fixed the line and ran the test again.

## Answering slows down as the conversation grows

Decode in llama-bench, without server or agent, 24 tokens, one run each (`results/decode-by-context.jsonl`):

| Tokens already in the context | KV cache | Tokens/s |
|---|---|---|
| 0 | f16 | 16.0 |
| 1,024 | f16 | 15.0 |
| 3,072 | f16 | 11.2 |
| 3,072 | q8_0 | 9.0 |

The agent run, at 7,400 to 8,600 tokens, got 4.3 to 5.0. A straight line through the f16 rows would give about 7 there,
so something else may add to it. The cause is not known yet. Speeds measured with an empty context say little about
agent work, which starts at more than 7,000 tokens here.

## What a run saves

The folder is named `<UTC date-time>_<model>_<harness>_<task set>_<container>`:

| File | Content |
|---|---|
| `fix-date-parser_a1_t1.jsonl` | every finished step, written as it happens |
| `fix-date-parser_a1_t1.export.json` | the whole session, with the model's thinking and tokens per turn |
| `run.json` | settings, result, speed, tokens |
| `repo-after/` | the files as the agent left them |
| `server.log`, `checksums.txt` | timings per request, SHA-256 of every file |

The traces are kept in project storage, not here.

## Run it

```
docker build --network host --secret id=ca,src=CA_BUNDLE --build-arg https_proxy -t agent-box .
python3 run.py --server LLAMA_SERVER --model FILE.gguf --opencode OPENCODE --name minicpm5-15b-fast --out DIR --ca CA_BUNDLE
```

`OPENCODE` is the program inside the npm package `opencode-linux-x64`. `CA_BUNDLE` is only needed behind a proxy with its
own certificates, as in our cloud containers. After the run above, the agent's folder moved to `/work`.
