# Which small model gets agent-style work done, and how fast?

Tokens per second alone can mislead: a slower model may need fewer tokens or solve more. This experiment gives each
model the same 20 tasks and records what it solved and how long it took.

- 4 tool calls, 9 agent tasks with several steps and simulated tools, 3 coding tasks, 4 reasoning tasks (`tasks.py`)
- Code checks every result: the end state, unit tests or the final number. No model judges another.
- Thinking is on, with the sampling settings each model card suggests for tool use
- Limits per task: 14 turns, 9000 new tokens, 25 minutes (checked between turns)
- Engine: llama.cpp b13368 with the patches from `../avx2-kernels/` (Kaggle) or `../avx512-kernels/` (cloud container)

It is a small test written for this project. It shows big differences and is no replacement for a public benchmark.

## Run it

```
python3 test_tasks.py          # every task accepts its known solution and rejects an empty run
python3 build_notebook.py      # writes run.py, the single file Kaggle takes
kaggle kernels push -p .
```

Against any running llama-server: `python3 agent_check.py http://127.0.0.1:8080 my-model out/`

`run.py` executes code written by the models, so run it only in a throwaway container.

## Results

### Cloud container, AVX-512 build, 2026-12-23

4 cores of an Intel Xeon at 2.10 GHz, 4 threads. Two passes of the 20 tasks, each in its own container, so compare times
only within a pass. Pass 1 / pass 2:

| | LFM3-1.7B QAD-Q4_0 | MiniCPM5-15B-A2.5B, fast file | Nanbeige4.3-3B Q4_0 |
|---|---|---|---|
| Solved, of 20 | 18 / 17 | 18 / 18 | 16 / 15 |
| Time for all 20, minutes | 29 / 24 | 32 / 21 | 82 / 91 |
| New tokens per task | 2014 / 2312 | 1148 / 972 | 1244 / 1249 |
| Decode during the tasks, tokens/s | 24.1 / 32.8 | 12.6 / 16.4 | 5.4 / 6.6 |

Both passes together, by kind:

| | LFM3 | MiniCPM5 | Nanbeige |
|---|---|---|---|
| Tool calls | 8 of 8 | 8 of 8 | 6 of 8 |
| Agent tasks | 16 of 18 | 14 of 18 | 16 of 18 |
| Coding | 3 of 6 | 6 of 6 | 2 of 6 |
| Reasoning | 8 of 8 | 8 of 8 | 7 of 8 |

- MiniCPM5 and LFM3 are level on tasks and time. LFM3 decodes twice as fast but writes twice as many tokens. Coding
  separates them.
- Nanbeige takes about three to four times as long as MiniCPM5 and solves no more.
- 20 tasks and two passes are few: a gap of one or two tasks means nothing.

What to know about these runs:

- **MiniCPM5's lists.** It writes list arguments the Python way, `['Mia', 'Tom']`. With the server's own tool parser,
  two of nine tasks failed on an empty list (`results/container-avx512/minicpm5-server-parser/`, stopped by hand). Both
  passes above therefore ran the server with `--special` and the script with `--minicpm-tools`, see `minicpm_tools.py`.
- **Nanbeige and flash attention.** Its decode falls from 7.2 to 2.9 tokens/s at 3,000 tokens of context, and with
  `-fa off` only to 5.0. In pass 1 the first seven tasks ran before this was found. The other 13 (the `-rest` file)
  used `-fa off`. LFM3 (22.9 off, 23.7 on, at 3,000 tokens) and MiniCPM5 (16.7 off, 15.7 on, at 1,000) hardly change.
- **The time limit hits the slow model.** Nanbeige lost `fix-the-code` in pass 1 and `parse-duration` in pass 2 to the
  25 minutes. Pass 2 logs that one as a server error with 0 seconds. It is counted here as a miss of 25 minutes, and the
  script now records such a case as "too slow".
- **Pass 2, Nanbeige.** The server ran out of memory after 16 tasks. The four reasoning rows in `nanbeige-fast-pass2`
  are server errors, and `nanbeige-fast-rerun-pass2` (with `--cache-ram 0`) replaces them.
- **`follow-the-chain`** was missed in most runs. The tool answers `{"manager": "Suki", "office": "Osaka"}` for Emil,
  which is easy to misread as Suki's office. LFM3 and Nanbeige each solved it once, so it stays as it is.

### Kaggle version 1, Intel Xeon 2.20 GHz (Broadwell), 2026-12-23

Same patched llama.cpp with AVX2 only, and the server's own tool parser. Stopped by hand during Nanbeige, when the CPU
tests moved to the cloud containers, so there are no conversations. Rows are in `results/kaggle-broadwell-v1/`.

| | LFM3-1.7B QAD-Q4_0 | MiniCPM5-15B-A2.5B, official Q4_K_M | Nanbeige4.3-3B Q4_0 |
|---|---|---|---|
| Solved | 16 of 20 | 19 of 20 | 8 of 12 |
| Minutes | 53 | 58 | 104 |
| New tokens per task | 2195 | 992 | 1191 |
| Decode during the tasks, tokens/s | 14.4 | 6.5 | 2.5 |

The patches do not speed up most of a Q4_K_M file, so MiniCPM5's times are not its best.

### Earlier tries

- `results/container/`: first try, AVX2-patched llama.cpp 4ad6576, stopped early. LFM3 11 of 12, Nanbeige 2 of 2.
- `results/container-avx512/minicpm5-avx2-build/`: MiniCPM5 on the AVX2 build, stopped to switch builds. 11 of 12.
