# Kaggle

Run names are explained in [runs.md](runs.md).

## T4 x2 runs start after 21 to 31 minutes in the queue

CPU runs start in about 4 seconds, T4 x2 runs do not. On 2026-12-23 ten runs were cancelled after 5 to 10 minutes and
none had started. All nine that were left alone started: `qwen4-p2-worker` v4 to v8, `qwen4-p1-run1` v3,
`qwen4-p1-worker` v1 and the two agent runs on Qwen4. The waits in the afternoon (27 to 31 minutes) were a little longer
than in the morning (21 to 26).

- **Do:** wait 40 minutes before calling a run stuck. Other users report hours, so this can change.
- **Don't bother with:** an older container image, or leaving out the accelerator setting. Runs with and without it
  waited equally long. Running only one GPU job at a time didn't help either.
- Kaggle shows only "Queued": no position, no reason.
- **Confirmed** for that day. More: [log of attempts][att].

## A queued run can only be cancelled on the website

The id needed to cancel is only known inside the running container. No API reply contains it, and
[Kaggle declined to add a cancel command](https://github.com/Kaggle/kaggle-cli/pull/1255).

- **Do:** print `KAGGLE_CONTAINER_NAME` as the first output of every notebook. Then it can be stopped while running.
- **Don't** submit a second copy while the first is queued. Both stay in the queue (`qwen4-gpu-link` v1 and v2).
- **Confirmed.**

## "No longer queued" does not mean "started"

The start script reported `qwen4-gpu-link` v2 as started when it had been cancelled in the queue. That led to a false
"runs start by themselves after 6 to 9 minutes", which had to be taken back.

- **Do:** believe a run has started only when its log shows output. **Confirmed**, and the script is fixed.

## "Cancelled" can mean that the time limit was too short

`cpu-p1-tuned` v1 and v2 showed `CANCEL_ACKNOWLEDGED`, and we searched for whoever had cancelled them. They had hit
their own time limits of 60 and 40 seconds. The first one cost about half an hour before anyone looked.

- **Do:** remember that `--timeout` is in seconds (3 hours is 10800), and look at a new run after a minute or two.
- **Do:** read Kaggle's reason. "Canceled by request." is a real cancel, "exceeded the max allowed execution duration"
  is the time limit. The shared script's `status` now prints it. **Confirmed.**

## One session can run many experiments

Since every T4 x2 start costs about 25 minutes of waiting, `worker.py` waits once and then runs whatever `queue.txt`
lists, including lines pushed to the branch later. A broken script can be fixed without queueing again.

- **Do:** only add lines at the end, because the worker counts lines. Give each line its own time limit.
- **Do:** save results after every step, not at the end.
- **Watch out:** the 25-hour GPU limit is checked when a run starts, not when a line is added to a running worker.
- **Do:** leave out the `stop` line after a risky test. In `qwen4-p2-worker` v8 a fix ran 5 minutes after the failure. v6
  and v7 had ended, and each fix cost another wait of about half an hour.
- **Confirmed**, used by `qwen4-p2-worker` v4 to v8 and `qwen4-p1-worker` v1. More: [worker][worker].

## A finished run can have an empty log

`qwen4-p2-worker` v4 ended after about 50 minutes with status COMPLETE, no error and an empty log. Its result files
survived. The part of the log we have was copied while it ran.

- **Do:** write the output to a file in `/kaggle/working` too, which the newer worker does.
- **Do:** delete models that are no longer needed. That session had over 100 GB in `/tmp`, and a full disk is the
  suspected cause. **Guess**, nobody has checked it.

## Which files survive the end of a run

| How the run ended | Files in `/kaggle/working` | Seen in |
|---|---|---|
| its own process was killed | kept | `agent-runs-test-dies` v1 |
| Kaggle's time limit | kept | `agent-runs-test-kaggle` v1 |
| stopped by hand | kept | `agent-harness-trial` v1 |
| "Canceled by backend" | lost, only the log was left | `agent-container-check` v1 |

- **Do:** upload results during long runs. A notebook can write to a private Kaggle dataset without a key (`kagglehub`),
  but it can't read that dataset back in the same run. List the files and compare sizes instead.
- One run each, so **measured once**. More: [agent workflow][agentruns].

## Never try Docker, Podman, runc or udocker

Kaggle ended `agent-container-check` v1 after about 100 seconds with "Canceled by backend", seconds after udocker tried
`runc`. The cause is not known, and other runs were not affected. Docker can't work there anyway, because namespaces are
blocked. It does work in our own cloud containers. More: [container check][check].

## One reader is slow, 24 are fast

Files from Hugging Face or attached to the notebook look slow when one program reads them from start to end. In
`qwen4-p2-worker` v5 the engine read the attached IQ3_XXS at 20 MB/s, and no server started within 7 minutes.

| Source, CPU machines | 1 reader | 24 readers |
|---|---|---|
| Hugging Face | 75 MB/s | 500 to 900 MB/s |
| attached notebook output or dataset | 170 to 200 MB/s | about 700 MB/s |

- **Do:** read with about 24 connections in pieces of 256 MiB. More didn't help, because the four CPU threads are busy then.
- **Do:** load into memory. `/tmp` and `/kaggle/working` take only about 220 MB/s. A memory file (`os.memfd_create`)
  isn't bound by the 14 GB of `/dev/shm`, and other programs can open it.
- `hf_xet` in its fast mode reached only 271 MB/s, and `pip install -U huggingface_hub` breaks other packages in Kaggle's
  image. `curl` needs no install.
- **Result:** Qwen4 was ready after 66 and 68 seconds instead of 11 minutes (`qwen4-p2-worker` v8).
- **Confirmed.** More: [fast start][fast].

## After an error, stop the other downloads

In `qwen4-p2-worker` v7 the engine had refused to start, but the script went on downloading the n-gram table. The machine
ran out of memory, and that crash hid the real error. The first guess about the cause was wrong, because nobody had a log.
The real one was small: NInfer-all opens only files whose name ends in `.ninfer`.

- **Do:** stop everything when one part fails, and print the server's log and the memory in use. **Confirmed.**

## Attaching a large private copy can take very long

44 GB, CPU notebooks. All this time the notebook counts as running, and none of its code runs:

| Copy | First time | Second time |
|---|---|---|
| Kaggle Model (`qwen4-fast-start-cpu` v7, v8) | 9 minutes | not after 80 minutes |
| Kaggle Dataset (`qwen4-fast-start-dataset` v1, v2) | 19 minutes | 3 seconds |

- **Do:** attach a new dataset once in a CPU notebook before a GPU run uses it. Not tried on a GPU machine yet.
- **Do:** check `kaggle kernels pull -m` after starting. A model version that Kaggle still processes is left out without
  any error (`qwen4-fast-start-cpu` v6).
- **Measured once** each. More: [fast start][fast].

## GPU hours count while the run is going

The quota read 1.79 hours at about 11:22 UTC and 2.80 at 12:02, with two sessions running in between. That matches the
running time of both, so usage shows up during a run and not only at its end. One hour on T4 x2 counts as one hour.

- **Confirmed** by adding up the running times of the four runs.

## Too many calls are refused for everyone

All sessions share one account. Checking every 5 seconds brought "429 too many requests", also for submitting: it
refused `qwen4-p1-run1` twice within two minutes.

- **Do:** check every 10 seconds at most, better every few minutes, and wait a minute or two between submissions.
- At most 5 CPU runs at once. A sixth is refused with an error and does not queue. **Confirmed.**

## Reading the log of a running notebook can hang

`logs` in the shared script should stop after 20 seconds, but it checks the time only when a new line arrives. While a
notebook prints nothing, the call hangs until the connection times out, about a minute or more.

- **Do:** wrap it in `timeout 30`. What was printed up to then still arrives. **Confirmed** on 2026-12-23.

## What Kaggle's machines lack

| What | Where it hit us | What to do |
|---|---|---|
| A writable home folder | ExLlamaV3 in `qwen4-p2-worker` v4: Triton could not create its cache | point caches to `/tmp` |
| Namespaces, mounts, systemd, `/dev/kvm` | `agent-container-check` v1 | run agents as normal Linux users. Landlock works and can limit them to one port |
| `nvidia-smi` on CPU machines | `qwen4-p1-dry-run` v1 crashed | check that it exists, so scripts can be tried without a GPU |
| A new glibc (it has 2.39) | NInfer-all needs 2.41 | bundle Debian 13's, see [NInfer-all][nin] |
| Space in `/kaggle/working` (20 GB) | - | put models in `/tmp` |
| Memory for everything (31 GB, `/dev/shm` 14 GB) | the 21.8 GB n-gram table does not fit in `/dev/shm` | see [the n-gram table](gpu-two-t4.md#the-n-gram-table-must-be-in-memory) |

Output of another notebook is mounted in a subfolder such as `/kaggle/input/notebooks/<owner>/<notebook>/`, not directly
in `/kaggle/input/`. The IQ3_XXS setups in `qwen4-p2-worker` v4 failed on that. Search with `/kaggle/input/**/<file>`.

[att]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/gpu-worker/attempts.md
[worker]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/gpu-worker/README.md
[nin]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/ninfer-all/README.md
[fast]: https://github.com/Jint3x/inference-engineering/blob/affc83a/qwen4-35b-a3b/fast-start/README.md
[check]: https://github.com/Jint3x/inference-engineering/blob/61364d7/agent-harnesses/container-check/README.md
[agentruns]: https://github.com/Jint3x/inference-engineering/blob/61364d7/agent-harnesses/agent-runs/README.md
