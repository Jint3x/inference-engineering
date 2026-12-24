# Lessons learned

What we ran, what happened, and what to do differently because of it. Every lesson names the run it comes from and
links to where the details are.

| File | Read it |
|---|---|
| [runs.md](runs.md) | to look up a run by name: what it did, how it ended, where its data is |
| [kaggle.md](kaggle.md) | before starting anything on Kaggle |
| [measuring.md](measuring.md) | before writing a benchmark or comparing two numbers |
| [gpu-two-t4.md](gpu-two-t4.md) | before running a model on Kaggle's T4 x2 machine |
| [cpu-small-models.md](cpu-small-models.md) | before running a small model on a CPU |
| [engine-work.md](engine-work.md) | before changing an inference engine or testing such a change |
| [algorithm-ideas.md](algorithm-ideas.md) | to see which ideas for a new algorithm failed and why |
| [coding-agents.md](coding-agents.md) | before running OpenCode or Claude Code against our own model |

Last updated: 2026-12-24, 18:12 UTC.

## The ten that cost the most, or would have

1. **Wait 40 minutes for a T4 x2 machine.** Ten runs were cancelled after 5 to 10 minutes. All ten that were left
   alone started, after 21 to 31 minutes. [Details](kaggle.md#t4-x2-runs-start-after-21-to-31-minutes-in-the-queue)
2. **Append to `LD_LIBRARY_PATH`, and check that the model is on the GPU.** Replacing it hid the GPU driver twice. The first
   time llama.cpp ran on the CPU without an error, for a whole 40-minute session.
   [Details](gpu-two-t4.md#llamacpp-silently-ran-on-the-cpu-ld_library_path-was-overwritten)
3. **Keep Qwen4's n-gram table in memory.** From disk, prefill was up to 8 times slower.
   [Details](gpu-two-t4.md#the-n-gram-table-must-be-in-memory)
4. **Remove the bottleneck before comparing settings.** With the table on disk, drafting looked slower on prose than no
   drafting (47 against 53 tokens/s). In memory it is faster (79 against 70).
   [Details](measuring.md#one-slow-part-can-reverse-a-comparison)
5. **Load big files into memory with 24 connections.** Qwen4 was ready after 66 seconds instead of 11 minutes.
   [Details](kaggle.md#one-reader-is-slow-24-are-fast)
6. **Never try Docker, Podman, runc or udocker on Kaggle.** Kaggle ended a run seconds after such a test.
   [Details](kaggle.md#never-try-docker-podman-runc-or-udocker)
7. **Queue once, run many experiments, and keep the session alive after a risky test.** Each new GPU session costs about
   half an hour of waiting. [Details](kaggle.md#one-session-can-run-many-experiments)
8. **Measure at the context length you will use.** MiniCPM5 fell from 19 tokens/s to 5 in its first agent runs.
   [Details](measuring.md#measure-at-the-context-length-you-will-use)
9. **Take variants in turns, with a baseline in every session.** Our containers change speed by up to 1.7 times within
   minutes, and Kaggle hands out different CPUs.
   [Details](measuring.md#our-containers-change-speed-within-minutes-take-variants-in-turns)
10. **Install OpenCode's packages before starting agents.** Two agents did it themselves next to Qwen4, filled the memory
    and were killed.
    [Details](coding-agents.md#opencodes-first-start-takes-75-seconds-and-15-gb)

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
