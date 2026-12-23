# Kaggle

Run names are explained in [runs.md](runs.md).

## T4 x2 runs start after 21 to 26 minutes in the queue

CPU runs start in about 4 seconds, T4 x2 runs do not. On 2026-12-23 ten runs were cancelled after 5 to 10 minutes and
none had started. The four that were left alone all started: `qwen4-p2-worker` v4 after 25 minutes, `qwen4-p1-run1` v3
after 24, `qwen4-p1-worker` v1 after 26 and `qwen4-p2-worker` v5 after 21.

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
- **Confirmed**, used by `qwen4-p2-worker` v4 and v5 and `qwen4-p1-worker` v1. More: [worker][worker].

## A finished run can have an empty log

`qwen4-p2-worker` v4 ended after about 50 minutes with status COMPLETE, no error and an empty log. Its result files
survived. The part of the log we have was copied while it ran.

- **Do:** write the output to a file in `/kaggle/working` too, which the newer worker does.
- **Do:** delete models that are no longer needed. That session had over 100 GB in `/tmp`, and a full disk is the
  suspected cause. **Guess**, nobody has checked it.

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
| `nvidia-smi` on CPU machines | `qwen4-p1-dry-run` v1 crashed | check that it exists, so scripts can be tried without a GPU |
| A new glibc (it has 2.39) | NInfer-all needs 2.41 | bundle Debian 13's, see [NInfer-all][nin] |
| Space in `/kaggle/working` (20 GB) | - | put models in `/tmp` |
| Memory for everything (31 GB, `/dev/shm` 14 GB) | the 21.8 GB n-gram table does not fit in `/dev/shm` | see [the n-gram table](gpu-two-t4.md#the-n-gram-table-must-be-in-memory) |

Output of another notebook is mounted in a subfolder such as `/kaggle/input/notebooks/<owner>/<notebook>/`, not directly
in `/kaggle/input/`. The IQ3_XXS setups in `qwen4-p2-worker` v4 failed on that. Search with `/kaggle/input/**/<file>`.

[att]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/gpu-worker/attempts.md
[worker]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/gpu-worker/README.md
[nin]: https://github.com/Jint3x/inference-engineering/blob/9c49ed9/qwen4-35b-a3b/ninfer-all/README.md
