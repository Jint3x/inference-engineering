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
2. Has Claude read the change, to catch what patterns miss, such as a real name.

If it finds something, nothing is committed, and it lists each place to clean up. It does not
print the private value or change files by itself.

For step 2 it starts `claude` if Claude Code is signed in on that machine. In a Claude cloud
session it is not, so the hook writes a review request, and the session starts a subagent to
answer it. The verdict is tied to that exact change and message.

Limits:

- Very large files are fully checked by patterns, but Claude is shown a sample of them.
- Compressed files, such as `.zip` and `.parquet`, cannot be searched by patterns.
- Merge commits get the pattern check only.
- GitHub repeats the pattern check after a push. By then the data is already public, so it is
  an alarm and not a barrier.

To block extra words, such as your own name, set `PRIVACY_CHECK_TERMS` to a comma-separated
list outside this repository. If a pattern is wrong about a public value, add the exact value
to `.githooks/allowed.txt`.

Tests: `python3 .githooks/tests/test_privacy_check.py`
