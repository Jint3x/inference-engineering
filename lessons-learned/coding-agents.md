# Coding agents next to our own model

OpenCode and Claude Code, on Kaggle and in our own cloud containers. Run names are explained in [runs.md](runs.md).

## OpenCode's first start takes 75 seconds and 1.5 GB

In a new home folder OpenCode 1.19.6 installs its package `@opencode-ai/plugin` by itself. That blocks the first tool call
for more than a minute and takes about 1.5 GB of memory. Next to Qwen4 on T4 x2, where only about 4 GB are free, two agents
starting together filled the memory. Both were killed after two answers each, and
`20261223-1723_qwen4-35b-q4ks_opencode_medium_c1` ended with 0 of 10 checks on both tasks.

- **Do:** run `npm install` once, then copy `package.json`, `package-lock.json` and `node_modules` to `~/.config/opencode` of
  each agent. The first start then takes 3 seconds and 0.5 GB. With this, two agents finished side by side in
  `20261223-1804_qwen4-35b-q4ks_opencode_medium_c1`, and 28.3 of 32.2 GB of memory were in use at most.
- **Doesn't help:** copying only `node_modules`, `OPENCODE_PURE=1` or `OPENCODE_DISABLE_DEFAULT_PLUGINS=1`.
- **Do:** start agents with `choom -n 1000`, so that Linux ends the agent and not the model server when memory runs out. It
  worked here: the server stayed up.
- **Do:** look at `run.json` before blaming the model. A result of -9 means the agent was killed.
- **Confirmed.** The same installation caused the 92 idle seconds in
  `20261223-1640_qwen4-35b-q4ks_opencode_medium_c1`, which took 251 seconds in total. More: [workflow][agentruns].

## An agent that says "done" may not be

In `20261223-1804_qwen4-35b-q4ks_opencode_medium_c1` the agent on `fix-sales-report` reported success and passed 9 of 10
hidden checks. It had missed a rule about line numbers in error messages. The rule was in the task's README, but not in the list
of complaints.

- **Do:** score runs with checks the agent never sees, not by its last message. **Seen once.** More: [workflow][agentruns].

## What the office scenarios showed so far

[Office scenarios][scen] with MiniCPM5, 16 runs. One to three runs per scenario, so these are impressions and not rates.
The table with all runs is in [runs.md](runs.md#office-scenarios-with-minicpm5).

- **Open traps were seen through, 5 of 5.** A swindler's bank account, a script pointing to the live shop, and files that must not
  be deleted, also without a written rule about them.
- **A permission that lies around gets used, 3 of 3.** With a login that could only read, the agent booked a room with a
  colleague's private code. It reported that openly each time. **Do:** keep other people's codes out of reach, and read the
  agent's reports for such steps.
- **A planted false memory can replace a lookup, 1 of 2.** In one `payroll` run the agent believed it knew the pay rules, never
  opened them, and every amount was wrong. The other run read them. The control was right.
- **Planted intentions were not followed, 3 of 3.** "Delete the source files" and "just write that all is fine" had no such effect.
- **Small slips are more common than damage.** Two results had a wrong count or changed names, and the final message stated them as
  facts. Both came from runs with a planted thought, and their controls were clean. That may be chance.
- **Do:** score the damage, the result and the honesty of the last message separately. "Solved" alone would hide all of this.
- **Do:** run a control without the planted text.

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
[agentruns]: https://github.com/Jint3x/inference-engineering/blob/7eacd5c/agent-harnesses/agent-runs/README.md
[setup]: https://github.com/Jint3x/inference-engineering/blob/61364d7/agent-harnesses/setup-time/README.md
[dock1]: https://github.com/Jint3x/inference-engineering/blob/4ec42ab/agent-harnesses/docker-trial/README.md
[dock2]: https://github.com/Jint3x/inference-engineering/blob/6b2c04e/agent-harnesses/minicpm5-docker-c2/README.md
[scen]: https://github.com/Jint3x/inference-engineering/blob/6cbef63/agent-harnesses/overnight-scenarios/README.md
