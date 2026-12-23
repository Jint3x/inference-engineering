# Lessons learned

What we ran, what happened, and what to do differently because of it. Every lesson names the run it comes from and
links to where the details are.

| File | Read it |
|---|---|
| [runs.md](runs.md) | to look up a run by name: what it did, how it ended, where its data is |
| [kaggle.md](kaggle.md) | before starting anything on Kaggle |
| [measuring.md](measuring.md) | before writing a benchmark or comparing two numbers |
| [gpu-two-t4.md](gpu-two-t4.md) | before running a model on Kaggle's T4 x2 machine |
| [cpu-small-models.md](cpu-small-models.md) | before running a small model on Kaggle's CPU machine |

Last updated: 2026-12-23, 12:10 UTC.

## The ten that cost the most, or would have

1. **Wait 40 minutes for a T4 x2 machine.** Ten runs were cancelled after 5 to 10 minutes. All four that were left
   alone started, after 21 to 26 minutes. [Details](kaggle.md#t4-x2-runs-start-after-21-to-26-minutes-in-the-queue)
2. **Check that the model is on the GPU before measuring.** llama.cpp falls back to the CPU without an error, and
   that used up a 40-minute GPU session. [Details](gpu-two-t4.md#llamacpp-silently-ran-on-the-cpu-ld_library_path-was-overwritten)
3. **Keep Qwen4's n-gram table in memory.** From disk, prefill was up to 8 times slower.
   [Details](gpu-two-t4.md#the-n-gram-table-must-be-in-memory)
4. **Drafting results with the table on disk were wrong.** On prose, MTP looked slower than no drafting (47 against 53
   tokens/s). With the table in memory it is faster (79 against 70).
   [Details](measuring.md#one-slow-part-can-reverse-a-comparison)
5. **Don't reuse prompts between servers while something is read from disk.** The first server pays, the later ones
   look fast. [Details](measuring.md#the-first-server-warms-the-cache-for-the-next-one)
6. **`--timeout` is in seconds.** Two runs were given 60 and 40 seconds and produced nothing.
   [Details](kaggle.md#cancelled-can-mean-that-the-time-limit-was-too-short)
7. **Queue once, run many experiments.** A worker session takes new work while it runs.
   [Details](kaggle.md#one-session-can-run-many-experiments)
8. **Save a log file yourself, and delete models you are done with.** One session came back with an empty log.
   [Details](kaggle.md#a-finished-run-can-have-an-empty-log)
9. **Run a baseline in every CPU notebook.** The same model and engine gave 23, 15.7, 15.0 and 12.2 tokens/s in four
   runs. [Details](measuring.md#kaggle-hands-out-different-cpus-and-the-same-cpu-varies-too)
10. **Drafting is not automatically faster.** On 2 CPU cores, every drafter made things slower.
    [Details](cpu-small-models.md#drafting-makes-small-models-slower-on-2-cores)

## How sure a lesson is

- **Confirmed:** seen in a log or measured, and the cause is known.
- **Measured once:** a real number, but without repeats.
- **Guess:** fits what we saw, and nobody has checked it.

## Adding a lesson

1. Add the run to `runs.md`, with its exact notebook name and version. Failed and cancelled runs count too.
2. If something surprised you, add a lesson to the file it belongs to. The title says what happened or what to do, so
   that it makes sense in a list. Then: what happened and in which run, what to do, how sure it is, where to look.
3. If a lesson turns out to be wrong, correct it and say what changed. Don't quietly delete it.

Links point to a fixed commit, so they keep working after a branch is merged or deleted.

Leave out links to private notebooks and chats, because this repository is public. A run's name is enough to find it.
