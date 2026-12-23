# From an agent run on Kaggle to traces on Hugging Face

The workflow for agent runs, agreed on 2026-12-23. Change this file when something changes.

| Step | How | State |
|---|---|---|
| 1. Serve the model | Qwen4-35B-A3B GSQ-RCO Q4_K_S on NInfer-all, one instance per T4 x2 container, two containers | speed measured; two windows of 200,000 tokens are calculated, not tried |
| 2. Run agents | one notebook is one job: 2 medium tasks at the same time, one per OpenCode agent, about 200,000 tokens of context each, then it ends | tested on CPU notebooks, not yet with Qwen4 |
| 3. Save | every trace to a private Kaggle dataset, every 3 minutes and at the end | works on Kaggle |
| 4. Download | `traces.py fetch RUN` compares every file with its checksum | works |
| 5. Upload to Hugging Face | not built, needs the dataset's name and layout | open |
| 6. Delete from Kaggle | `traces.py delete RUN --hf OWNER/DATASET`, only after Hugging Face has the same files | the checks work, but the relay does not allow the delete call yet |

## 1. The model server

- Tensor parallelism over both cards, INT8 KV cache, n-gram table in RAM. Options and speeds: `qwen4-35b-a3b/ninfer-all/`.
- **Leave out `--no-prefix-reuse`.** The speed tests used it, but an agent sends its whole conversation again every turn.
- Two windows of about 200,000 tokens should fit without drafting. With DFlash2 it is tight, with MTP they don't fit.
- Expected per agent, calculated from shorter tests: 55 tokens/s written with a short context, 40 near 200,000 tokens.
- Everything runs inside the notebook. No tunnel, no public address, and no model server waiting for work: Kaggle's
  staff wrote that ["LLM endpoints" and hosting](https://www.kaggle.com/discussions/product-feedback/766456) may be stopped.

## 2. The agents

`run_agent.py` gives each agent its own Linux user, `a1` and `a2`, with a home folder and the task in `~/task`.

- An agent can do what any normal user can: read, write, install for itself, and use the internet. This is on purpose, because its
  mistakes are part of what we want to see.
- It cannot stop the model server or read the notebook's Kaggle tokens. Those run and live under root.
- It can see that a model runs on the same machine, and it can call it.
- Agents share about 10 GB of RAM and the 4 CPU threads with the server.
- **No Docker, Podman, runc or udocker on Kaggle.** Kaggle ended a run seconds after such a test, for unknown reasons.

Install tools while the model loads. That takes about 75 seconds against 11 minutes, see [setup-time](../setup-time/).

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

- Kaggle allows 50 characters. With this model and harness, the name of a task set can have 9.
- Kaggle's dataset has the run's name with dashes in place of underscores. The exact name is in `run.json`.
- `run.json` holds what doesn't fit in a name: model file, context, engine and harness versions, drafting, start and end,
  and `state`: running, finished or failed. The prompt is the first line of each trace.

## 3. Saving

```python
run_job(run_name("qwen4-35b-q4ks", "opencode", "pyfix", 1), "jint3x", settings, tasks, start_server, opencode, 200704, began)
```

- OpenCode writes one line per finished step, with its thinking. A command that a limit
  cut off is added as an `unfinished` line.
- The notebook needs no key: Kaggle signs it in to the user's own account.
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

Use the Python that has the kaggle package:

```
PY=$(uv tool dir)/kaggle/bin/python
$PY traces.py list
$PY traces.py fetch RUN                          # to /mnt/project-files/agent-traces/RUN/
$PY traces.py delete RUN --hf OWNER/DATASET      # cannot be undone
```

`delete` expects the files in a folder named like the run on Hugging Face, and reads them back from there before it deletes.
For a run that ended badly, add `--ended-badly`: it never reported its end, so make sure that its notebook is over.
Traces never go to this repository, because it is public.

**Still needed for deleting:** the relay has to allow `/v1/datasets.DatasetApiService/DeleteDataset`. Notebooks themselves,
and traces left in the output of a run that ended badly, can only be deleted on Kaggle's website.

## Test it

`python3 build_test.py limits|dies|kaggle FOLDER` writes a CPU notebook with a stand-in for the model. All three ran on
2026-12-23: a task that never ends was stopped at its limit and the job ended by itself after 109 seconds, a killed notebook
and one stopped by Kaggle left their traces in both places.
