# Getting a T4 x2 session on Kaggle (times in UTC, 2026-12-23)

CPU runs start within seconds, but T4 x2 runs stay queued. Each attempt is cancelled after a few
minutes and submitted again.

| Submitted | Run | What was different | Result |
| --- | --- | --- | --- |
| 08:44 | qwen4-p2-ninfer v1 | accelerator `NvidiaTeslaT4`, latest image | never started, cancelled 08:52 |
| 08:52 | qwen4-p2-ninfer v2 | same | never started, cancelled 08:57 |
| 09:01 | qwen4-p2-worker v1 | image that ran on 8 December | never started, cancelled 09:08 |
| 09:08 | qwen4-p2-worker v2 | no accelerator setting, only `enable_gpu` | never started, cancelled 09:15 |
| 09:18 | qwen4-p2-worker v3 | same as v2, limit raised to 6 minutes | never started, cancelled 09:25 |
| 09:25 | qwen4-p2-worker v4 | same as v3 | **started 09:50**, after 25 minutes in the queue. Ended about 10:40 without an error message and with an empty log, right after the ExLlamaV3 tests. Guess, not checked: more than 100 GB of models on the disk |
| 11:21 | qwen4-p2-worker v5 | same settings, IQ3_XXS attached | **started about 11:47**, after 26 minutes in the queue. Stopped on request at 13:41 |
| 14:10 | qwen4-p2-worker v6 | first test of `fast-start/` | **started about 14:37**. The engine didn't find the GPU driver |
| 14:49 | qwen4-p2-worker v7 | driver folder fixed | **started about 15:20**. Out of memory after an error of the engine |
| 15:23 | qwen4-p2-worker v8 | no `stop` line, so that a fix can follow in the same session | **started about 15:54**. The fix worked, stopped by hand at 16:05 |
