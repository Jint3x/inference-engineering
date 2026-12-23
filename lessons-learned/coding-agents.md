# Coding agents next to our own model

OpenCode and Claude Code, on Kaggle and in our own cloud containers. Run names are explained in [runs.md](runs.md).

## OpenCode's first start takes 75 seconds and 1.5 GB

On its first start OpenCode installs packages for about 75 seconds and uses 1.5 GB of memory. Next to Qwen4 on T4 x2, where
only about 4 GB are free, two agents starting together filled the memory. Both were killed after two answers each, and
`20261223-1723_qwen4-35b-q4ks_opencode_medium_c1` ended with 0 of 10 checks on both tasks.

- **Do:** start OpenCode once before the model loads, so that the packages are there, or start agents one after the other.
  This is a suggestion, the fix is being tested.
- **Do:** look at `run.json` before blaming the model. A result of -9 means the agent was killed.
- The kills and the full memory are **confirmed** in `memory.log`. The same installation very likely explains the 92 idle
  seconds in `20261223-1640_qwen4-35b-q4ks_opencode_medium_c1`, which took 251 seconds in total.

## Keep prefix reuse on

An agent sends its whole conversation again every turn. In the first Qwen4 agent run 97% of the prompt tokens came from the
server's cache (348,465 of 360,511). The speed tests had switched this off (`--no-prefix-reuse`), so don't copy their settings.

- Large input totals in a trace are not the size of the prompt: every turn counts the whole conversation again.
- The date, the working folder and the git state stand early in OpenCode's prompt, before the list of tools. A new day or
  folder makes most of a saved prompt useless.
- **Confirmed.** Logs: project storage, `agent-traces/`.

## The first prompt is large

OpenCode starts with about 7,300 tokens, Claude Code with 4,000 (4 tools) to 11,900 (all tools). Qwen4 reads that in 5
seconds on T4 x2, MiniCPM5 needs up to 2 minutes on a CPU. **Confirmed.** More: [first trial][trial].

## Save more than the default trace

- `opencode run --format json` leaves out the thinking unless `--thinking` is added, and never shows a command that was cut
  off. `opencode export` has both.
- Neither contains the system prompt or the tool descriptions. With llama-server, set `LLAMA_SERVER_SLOTS_DEBUG=1` and save
  `/slots` after the run: it holds the last full request.
- OpenCode 1.19.6 leaves cached tokens out of `input` and thinking out of `output`. Without the cached ones a run showed
  8,192 input tokens instead of 48,104. Add them back before comparing with other tools.
- Read the target's format before writing a converter. Ours was written without it, and two fields were wrong.
- **Confirmed.** More: [second container][dock2], [workflow][agentruns].

## Install tools while the model loads

All tools for the agents install in about 75 seconds on Kaggle. Unpacking them from a dataset takes 76, so packing is not
worth it. **Measured once.** More: [setup time][setup].

## Docker works in our containers, never on Kaggle

- Start `dockerd` by hand. Builds need `--network host`, the proxy with its certificate, and https package sources.
- Pass the certificate to the build as a secret with `mode=0444`, because apt reads it as another user.
- On Kaggle, don't try it: [why](kaggle.md#never-try-docker-podman-runc-or-udocker).
- **Confirmed.** More: [first container][dock1].

## Parallel tool results can arrive in another order

Claude Code can return the results of two parallel calls in the opposite order. The ids are right, but LFM3 mixed up the two
files and lost minutes. **Seen once.** More: [first trial][trial].

[trial]: https://github.com/Jint3x/inference-engineering/blob/61364d7/agent-harnesses/kaggle-trial/README.md
[agentruns]: https://github.com/Jint3x/inference-engineering/blob/61364d7/agent-harnesses/agent-runs/README.md
[setup]: https://github.com/Jint3x/inference-engineering/blob/61364d7/agent-harnesses/setup-time/README.md
[dock1]: https://github.com/Jint3x/inference-engineering/blob/4ec42ab/agent-harnesses/docker-trial/README.md
[dock2]: https://github.com/Jint3x/inference-engineering/blob/6b2c04e/agent-harnesses/minicpm5-docker-c2/README.md
