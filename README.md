# Inference engineering

Experiments in hosting AI models and making them run as fast as possible.

## Layout

Each sub-project has its own folder, and each experiment has its own folder inside it:

```
<sub-project>/
  README.md            goal, current best result, list of experiments
  <experiment>/
    README.md          what was tried, how to run it, what came out
    ...                code, settings and result data
```

Names are lowercase with dashes, for example `qwen4-35b-a3b/tensor-parallel-baseline/`.
Model weights are not stored here. Link to them instead.

## Before the first commit in a clone

```
./setup.sh
```

This sets the commit identity to Jint3x and switches on the privacy check. Git does not
switch hooks on by itself, so every fresh clone needs it once.

## Privacy check

This repository is public. Before every commit and every push, `.githooks/privacy_check.py`:

1. Looks for emails, phone numbers, keys, tokens, private hostnames, home folder names and a
   wrong commit author, in the changed lines, file names and commit message.
2. Has Claude read every added line, to catch what patterns miss, such as a real name. A large
   change is split into parts, each read by a fresh Claude.

If it finds something, nothing is committed, and it lists each place to clean up. It does not
print the private value or change files by itself.

For step 2 it starts `claude` if Claude Code is signed in on that machine. In a Claude cloud
session it is not, so the hook writes a review request per part, and the session starts a
subagent to answer each. The verdicts are tied to that exact change and message.

Git hooks do not see pull requests. Write the title and description to a file outside the
repository, run `python3 .githooks/privacy_check.py pull-request FILE`, and publish exactly that
text. This does the same two steps, but accepts the link to the Claude project that Claude adds.

Limits:

- Claude is not shown encoded data, such as images inside notebooks, only told where it is.
- Compressed files, such as `.zip` and `.parquet`, cannot be searched by patterns.
- Merge commits get the pattern check only.
- Nothing forces the pull request check. Comments are not covered.
- GitHub repeats the pattern check after a push, and for the text of a pull request. By then the data is already public, so it is
  an alarm and not a barrier.

To block extra words, such as your own name, set `PRIVACY_CHECK_TERMS` to a comma-separated
list outside this repository. If a pattern is wrong about a public value, add the exact value
to `.githooks/allowed.txt`.

Tests: `python3 .githooks/tests/test_privacy_check.py`
