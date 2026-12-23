# Do Claude Code and OpenCode work inside a Kaggle notebook?

`trial.py` downloads both agents, starts llama-server and gives each agent the same three small tasks: fix a bug, write
a function, count errors in log files. Checks the agent never sees decide whether a task is solved. `measure_prompts.py`
counts what each agent sends before any work starts.

- Claude Code 2.1.357 uses the server's `/v1/messages`, OpenCode 1.19.6 its `/v1/chat/completions`. No proxy is needed.
- Model: LFM3-1.7B QAD-Q4_0 (MiniCPM5-15B-A2.5B Q4_K_M is prepared too). One server slot, 65,536 tokens of context.
- Engine: llama.cpp with the patches from the CPU model work, taken from the private dataset `cpu-p1-llama-build`.
- One run per task, up to 20 minutes each. Claude Code had 4 tools (Bash, Read, Edit, Write), OpenCode its default 10.

## Results

One run each, tokens as counted by the server:

| Machine | Agent | Task | Solved | Time | Prompt tokens | New tokens | Tool calls |
|---|---|---|---|---|---|---|---|
| Kaggle CPU | Claude Code | fix a bug | yes | 167 s | 5,009 | 1,156 | 5 |
| Kaggle CPU | OpenCode | fix a bug | yes | 312 s | 7,598 | 914 | 5 |
| cloud container | Claude Code | fix a bug | yes | 141 s | 5,257 | 1,508 | 5 |
| cloud container | OpenCode | fix a bug | yes | 226 s | 7,738 | 1,739 | 8 |
| cloud container | Claude Code | write a function | yes, but still going at the 6-minute limit | 360 s | 3,886 | 4,419 | 1 |

The Kaggle run was stopped by hand after the first task, once it had answered the question. MiniCPM5 was never reached.

## Size of the starting prompt

Tokens with LFM3's tokenizer, counted on the raw JSON, so the real number is slightly lower:

| Agent | Tools | Total |
|---|---|---|
| Claude Code, 4 tools | 1,999 | 4,012 |
| Claude Code, all tools | 7,759 | 11,902 |
| OpenCode | 5,096 | 7,282 |

It is read once per task. Later turns reuse it, as long as the server's prompt cache is on.

## What the Kaggle machine allows

From `results/kaggle/machine.json` (CPU notebook, 2026-12-23):

| | |
|---|---|
| Root, `apt-get install`, internet, git, node, tmux, ripgrep | yes |
| Running the agent as another user (`setpriv`), `chroot` | yes |
| `unshare`, user namespaces, bubblewrap, and so Docker | no, "Operation not permitted" |
| Disk | 20 GB in `/kaggle/working` is kept, the rest is lost at the end |

- The notebook's environment holds Kaggle tokens. `trial.py` starts the agents with an empty environment (`env -i`).
- An agent as another user still has internet access. [Landlock](../container-check/) can take most of that away.
- Benchmarks that start a Docker container per task cannot run as they are.

## Without internet

In a cloud container without any network, both agents started and worked. They need only the model server, so a Kaggle
notebook with internet off should work when the programs and the model are attached as datasets. Not tried on Kaggle.

## Traces

- Claude Code: `--output-format stream-json --verbose` writes every message, tool call and result as it happens.
- OpenCode: `run --format json` writes finished steps, and `opencode export SESSION` the whole session.
- An agent stopped by the time limit leaves a usable trace up to that point.

## Things to know

- Claude Code can return the results of two parallel tool calls in the opposite order. LFM3 then mixed up two files and
  lost several minutes in one early test. The results carry the right ids, but the model did not follow them.
- Anthropic's documentation says it [does not support](https://code.claude.com/docs/en/llm-gateway) Claude Code with
  other companies' models. It works, but an update can break it, so the version is fixed in `trial.py`.
- OpenCode is made for any model and is MIT-licensed.

## Run it

```
kaggle kernels push -p .
python3 trial.py --engine DIR --models DIR --harnesses DIR --out DIR      # anywhere else
```

The agents run shell commands without asking. Use a throwaway machine.
