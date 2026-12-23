# Which small model gets agent-style work done, and how fast?

Tokens per second alone can mislead: a slower model may need fewer tokens or solve more. This experiment gives each
model the same 20 tasks and records what it solved and how long it took.

- 4 tool calls, 9 agent tasks with several steps and simulated tools, 3 coding tasks, 4 reasoning tasks (`tasks.py`)
- Code checks every result: the end state, unit tests or the final number. No model judges another.
- Thinking is on, with the sampling settings each model card suggests for tool use
- Limits per task: 14 turns, 9000 new tokens, 25 minutes (checked between turns)
- Engine: llama.cpp b13368 with the patches from `../avx2-kernels/`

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

Kaggle: version 1 started on 2026-12-23 with LFM3-1.7B QAD-Q4_0, MiniCPM5-15B-A2.5B Q4_K_M and Nanbeige4.3-3B Q4_0.
The patches do not speed up most of a Q4_K_M file, so MiniCPM5's times are not its best.

First try in a cloud container (4 cores, llama.cpp 4ad6576 with the patches), stopped early by hand. Rows and
conversations are in `results/container/`:

- LFM3-1.7B QAD-Q4_0: 11 of the first 12 tasks solved. In the failed one it mixed up two people's offices.
- Nanbeige4.3-3B Q4_0: 2 of 2 solved. Three tasks were planned, and the time limit of the trial ended the third.
