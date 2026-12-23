# Coding agents next to a self-hosted model

Goal: run a coding agent such as Claude Code or OpenCode in the same Kaggle notebook as the model, and keep the
complete record of what the agent did.

**It works.** Both agents ran on a Kaggle CPU notebook against a model served by llama.cpp in that notebook, and
solved a small task. No agent has run on the T4 machine yet.

| Folder | Question | State |
|---|---|---|
| [kaggle-trial](kaggle-trial/) | Do both agents work there, and what does Kaggle allow? | done |
| [agent-runs](agent-runs/) | **The workflow:** how agents run, stop, save their traces and how these come home | works, waiting for Qwen4 |
| [setup-time](setup-time/) | How long do the tools take to install, and does caching help? | done |
| [container-check](container-check/) | What can be installed and run in a Kaggle container, and how can an agent be limited? | done, browser open |

## Next, not started

One OpenCode agent on Qwen4-35B-A3B, to check tool calling and reuse of earlier prompts (the speed tests ran with
`--no-prefix-reuse`). Then two at once, as described in [agent-runs](agent-runs/).
