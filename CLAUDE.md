# Working in this repository

- Run `./setup.sh` once in every fresh clone, before the first commit.
- This repository is public. Commit as Jint3x only, with no Claude co-author or session lines.
- Never use `--no-verify`, change `core.hooksPath`, or commit through the GitHub API or website,
  because each of these skips the privacy check.
- When the hook asks for a review, start a fresh subagent with "Read <file> and do what it says",
  then run the same git command again. Never record the verdict yourself.
- When the hook blocks something, remove the private value and stage the file again.
- Put work in `<sub-project>/<experiment>/`, as the README describes. Change shared files as
  little as possible, since several sessions work here at once.
- Before committing notebooks and logs, strip outputs and lines that nobody needs.
