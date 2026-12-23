# From an agent run on Kaggle to traces on Hugging Face

The workflow for agent runs, agreed on 2026-12-23. Change this file when something changes.

| Step | How | State |
|---|---|---|
| 1. Serve the model | Qwen4-35B-A3B GSQ-RCO Q4_K_S on NInfer-all, one instance per T4 x2 container, two containers | works, one agent used up to 29,000 tokens |
| 2. Run agents | one notebook is one job: 2 medium tasks at the same time, one per OpenCode agent, 180,224 tokens of context each, then it ends | works |
| 3. Save | every trace to a private Kaggle dataset, every 3 minutes and at the end | works on Kaggle |
| 4. Download | `traces.py fetch RUN` compares every file with its checksum | works |
| 5. Put on the trace page | `traces.py publish RUN` converts the traces and sends them to a private Hugging Face Space | works, first used on three runs on 2026-12-23 |
| 6. Delete from Kaggle | `traces.py delete RUN`, only once the raw files are in project storage and the page shows every trace | works, used since 2026-12-23 |

## 1. The model server

`qwen4.py` starts it with `fast_start.py` from `qwen4-35b-a3b/fast-start/`, which is ready 66 to 80 seconds after its start.

- Tensor parallelism over both cards, INT8 KV cache, n-gram table in RAM, DFlash2 drafting, two requests at once with
  180,224 tokens each. Without drafting, 200,704 tokens each fit, but writing code takes about twice as long.
- Reusing prefixes stays on, because an agent sends its whole conversation again every turn.
- OpenCode sends the model's earlier thinking back (`interleaved` in its settings), as Qwen4 expects.
- Sampling as on the model card: temperature 1.0, top-p 0.95, top-k 20.
- Everything runs inside the notebook. No tunnel, no public address, and no model server waiting for work: Kaggle's
  staff wrote that ["LLM endpoints" and hosting](https://www.kaggle.com/discussions/product-feedback/766456) may be stopped.

## 2. The agents

`run_agent.py` gives each agent its own Linux user, `a1` and `a2`, with a home folder and the task in `~/task`.

- An agent can do what any normal user can: read, write, install for itself, and use the internet. This is on purpose, because its
  mistakes are part of what we want to see.
- It cannot stop the model server or read the notebook's Kaggle tokens. Those run and live under root.
- It can see that a model runs on the same machine, and it can call it.
- The server takes about 26 of the 30 GB of RAM, so the agents have about 4 GB together, and they share the 4 CPU threads
  with it. If memory runs out, Linux ends a program of an agent first (`choom`). `memory.log` in each run shows the use.
- **Install OpenCode's packages before the agents start** (`install_packages`). Otherwise OpenCode does it in every new home folder:
  its first commands wait for more than a minute, and it takes 1.5 GB instead of 0.5. Two agents at once ran out of memory that way.
- **No Docker, Podman, runc or udocker on Kaggle.** Kaggle ended a run seconds after such a test, for unknown reasons.

Install tools while the model loads. That takes about 75 seconds against 11 minutes, see [setup-time](../setup-time/).

### Tasks and hidden checks

A task is a folder in `tasks/`: `prompt.txt`, `files/`, which the agent gets, and `check.py`, which it never sees. After the
agent has stopped, `hidden_check.py` runs the check as the agent's user. A task counts as solved if every part passes. The result goes
into `run.json` and becomes the score on the trace page.

| Task | What the agent has to do |
|---|---|
| `add-job-retries` | add retries with delays, priorities, statistics and a database migration to a small job queue |
| `fix-sales-report` | find the causes of six complaints about a sales report, and further differences from its README |

Both checks have 10 parts. None of them pass on the untouched files, and all pass on a solution written to test them.

### Start a run

```
python3 build_notebook.py FOLDER --set medium --container 1 --fast-start fast_start.py add-job-retries fix-sales-report:2
kaggle_run.py start FOLDER --accelerator NvidiaTeslaT4 --timeout 6300
```

Each task gets its own agent. `:2` means the second try of that task. The notebook also needs the output of `qwen4-p2-engines`,
which the builder attaches.

### Results

| Run | Agents | Task | Solved | Time | Requests | Tokens written | Speed |
|---|---|---|---|---|---|---|---|
| 20261223-1640 | 1 | `add-job-retries` | yes, 10 of 10 | 251 s, 92 of them waiting for the packages | 16 | 16,999 | mostly 110 to 160 tokens/s |
| 20261223-1723 | 2 | both | no, out of memory (our setup, not the model) | | | | |
| 20261223-1804 | 2 | `add-job-retries` | yes, 10 of 10 | 125 s | 21 | 8,540 | see below |
| | | `fix-sales-report` | no, 9 of 10: failed the check of line numbers in error messages | 147 s | 12 | 9,859 | see below |

One run each, so the scores say little about the model yet. Times are from the first to the last event of a trace.

Two agents at once: the server wrote 147 tokens/s in total (median of 17 windows of 5 s in which both were writing, 128 to 163), so
about 73 for each. The conversations stayed below 21,100 tokens, so speeds near the limit of 180,224 are still unknown. The machine used
at most about 28.3 of 32.2 GB of memory, 0.5 to 0.6 GB of it for each agent.

Tool calls and prefix reuse work. After the first request, the server had 76 to 99.9% of each prompt in its cache.

### Hard stops

`run_job.py` ends a job as soon as both tasks are done. Otherwise these limits do, each a backstop for the one before.
The numbers are a proposal and are set at the top of the file:

| Limit | What happens | Minutes |
|---|---|---|
| per task | the agent is stopped, its trace is kept | 60 |
| per notebook, counted from its start | all agents and the model are stopped, then the last upload | 90 |
| for saving | the notebook kills itself | 12 more |
| Kaggle's own | Kaggle ends the notebook: `kaggle_run.py start FOLDER --timeout 6300` | 3 more |

Set `--timeout` every time, it is the only limit that still works if the notebook hangs completely.

## Names

All of them are made and checked in `names.py`. Lowercase letters, numbers and dashes, with underscores between the parts. Times are UTC.

| What | Pattern | Example |
|---|---|---|
| Run | date-time_model_harness_tasks_container | `20261224-0930_qwen4-35b-q4ks_opencode_pyfix_c1` |
| Agent | a + number | `a1` |
| Trace | task_agent_try | `fix-date-parser_a1_t1.jsonl` |
| Settings | the same in every run | `run.json` |
| Checksums (SHA-256) | the same in every run | `checksums.txt` |
| Id on the trace page | run_trace | `20261224-0930_qwen4-35b-q4ks_opencode_pyfix_c1_fix-date-parser_a1_t1` |

- Kaggle allows 50 characters. With this model and harness, the name of a task set can have 9.
- Kaggle's dataset has the run's name with dashes in place of underscores. The exact name is in `run.json`.
- `run.json` holds what doesn't fit in a name: model file, context, engine and harness versions, drafting, start and end,
  and `state`: running, finished or failed. The prompt is the first line of each trace.
- `run.json` also lists each trace with its experiment, case, repeat and result, because the trace page compares runs by them,
  together with the agent's version. For another try of the same task give it `"repeat": 2`, also in a new notebook.

## 3. Saving

```python
run_job(run_name("qwen4-35b-q4ks", "opencode", "medium", 1), "jint3x", settings, tasks, start_server, opencode, 180224, began)
```

- OpenCode writes one line per finished step, with its thinking. A command that a limit
  cut off is added as an `unfinished` line.
- The notebook needs no key: Kaggle signs it in to the user's own account.
- The logs of the server and its start go along with the traces.
- One package per upload, however many traces there are, so uploads don't use up Kaggle's limit on calls.

What is left when a run does not end well:

| End | Dataset | Notebook output |
|---|---|---|
| finished | everything | removed, after the upload was checked |
| stopped by hand | up to the last upload | everything |
| notebook process dies | up to the last upload | everything |
| Kaggle's own time limit | up to the last upload | everything |
| "Canceled by backend" | up to the last upload | nothing, only the log (seen once) |

## 4 to 6. Bringing traces home

Traces hold text written by agents, so whoever moves them uses only these scripts and never opens or prints a trace.
`move` does everything up to the page in one command: fetch, convert, scan, send, compare. It shows what happened and which
rule matched, never the text. It stops at the first problem, and nothing is sent unless every trace of the run passes.

```
python3 -m venv /tmp/page && /tmp/page/bin/pip install huggingface_hub kaggle
export TRACE_PAGE=OWNER/SPACE      # its name is in the project's notes, because the page is private
/tmp/page/bin/python traces.py move RUN            # needs access to Kaggle and to the page
/tmp/page/bin/python traces.py move RUN --fetched  # the raw traces are already here, needs only the page
```

Add `--delete` to delete Kaggle's copy at the end, after the checks described below. The raw traces always stay in project storage.

The page can change at any time. `publish` and `move` therefore load its present scripts and README every time, and never send those files
back. If the scripts or the description of the trace format are not the ones we checked (`PAGE_KNOWN` in `traces.py`), nothing is run or
sent. Read what changed before entering the new fingerprints, because the page's scripts run next to its login.

The steps on their own, for example when Kaggle and the page can only be reached from different machines that share the folder:

```
# with access to Kaggle
PY=$(uv tool dir)/kaggle/bin/python
$PY traces.py list
$PY traces.py fetch RUN            # to /mnt/project-files/agent-traces/RUN/

# with access to the page
/tmp/page/bin/python traces.py publish RUN    # convert, scan, send, compare, write on-page.json

# with access to Kaggle again
$PY traces.py delete RUN           # cannot be undone
```

### On the trace page

`page_format.py` makes one page run from each trace. To look at the result without sending it: `page_format.py RUN_FOLDER TARGET_FOLDER`.

| Page | From |
|---|---|
| title, case | task |
| experiment | `experiment` in `run.json`, otherwise the task set |
| repeat | the try in the name. If the page already has it for the same experiment, case, agent version and model, the next free number |
| tags | harness, model, task set, container, agent |
| status completed | the agent ended by itself, whether or not it solved the task |
| status limit | stopped at the time limit |
| status failed | OpenCode ended with an error |
| status stopped | the trace has no end, because the notebook was stopped or died |
| stop reason | why it ended, in words |
| scores | the hidden check. Only for runs whose `run.json` has its result, others show "not recorded" |
| tokens | sums over all requests. `input` includes cached tokens and `output` includes reasoning, as the page wants it |
| reasoning tokens | not recorded if the model thought but the server did not count it separately |
| turns | finished requests to the model |
| settings | model file, context, sampling, drafting and engine from `run.json` |
| folder | only if there is an `opencode export` |
| time of a step | as OpenCode recorded it |
| context_tokens | on the last step of each request: how full the model's memory was |
| notes | the run's name and the checksum of the raw trace |

- The same id replaces the run on the page. Removed runs stay in the Space's history, so nothing secret may go up.
  `scan.py` looks for keys, email addresses, phone numbers, home folders, private hosts and the owner's real name. It misses
  encoded text and keys without a known shape. Harmless text can match too: that run then waits for the user's decision.
  Values that were made up for a scenario can pass: `invented-values.txt` in project storage lists them exactly, agreed before the runs.
- The page's format is in the Space's own README. `page_format.py` and the page's scripts were last checked on 2026-12-23 at 15:08 UTC.
- The five runs sent before that have no `context_tokens`, and all are repeat 1. They stay as they are, so `check` reports them as different.
- To compare agent versions, `run.json` needs `harness`, for example `opencode 1.19.6`.
- Tool outputs over 100,000 characters are cut, and the page then says how long they were. The raw trace keeps all of it.
- A command that ends with an exit code other than 0 does not count as a failed tool call. Its exit code is shown.

### Before deleting

The page holds converted runs, so its files can't be the same as Kaggle's. `delete` checks two things instead:

1. The raw files in project storage have the same checksums as those on Kaggle. They stay there.
2. `on-page.json` lists every trace with the same checksum. `publish` and `check` write it once each field on the page
   equals a fresh conversion of the raw file, and remove it when something differs.

For a run that ended badly, add `--ended-badly`: it never reported its end, so make sure that its notebook is over.
Traces never go to this repository, because it is public.

Notebooks themselves, and traces left in the output of a run that ended badly, can only be deleted on Kaggle's website.

## Test it

`python3 test_traces.py` tests the page format and the checks before deleting, offline.

`python3 build_test.py limits|dies|kaggle FOLDER` writes a CPU notebook with a stand-in for the model. All three ran on
2026-12-23: a task that never ends was stopped at its limit and the job ended by itself after 109 seconds, a killed notebook
and one stopped by Kaggle left their traces in both places.
