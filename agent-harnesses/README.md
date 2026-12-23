# Coding agents next to a self-hosted model

Goal: run a coding agent such as Claude Code or OpenCode in the same Kaggle notebook as the model, and keep the
complete record of what the agent did.

**It works.** Both agents ran on a Kaggle CPU notebook against a model served by llama.cpp in that notebook, and
solved a small task. Nothing has been tried on the T4 machine yet.

| Folder | Question | State |
|---|---|---|
| [kaggle-trial](kaggle-trial/) | Do both agents work there, and what does Kaggle allow? | done |
| [container-check](container-check/) | What can be installed and run in a Kaggle container, and how can an agent be limited? | done, browser open |

## Next, not started

Serve Qwen4-35B-A3B on the T4 x2 machine and let several OpenCode agents work at once, with 32K tokens of context each.
The speed tests so far used 8K per request at 8 requests, which one OpenCode starting prompt nearly fills. They also
switched prompt reuse off (`--no-prefix-reuse` in NInfer-all, `--ctx-checkpoints 0 --cache-ram 0` in llama.cpp).
Agents need it on, because every turn sends the whole conversation again.
