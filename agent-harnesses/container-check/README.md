# What does a Kaggle container let an agent do?

Close to a full Linux machine: Ubuntu 24.04, root, and almost anything can be installed. Docker cannot work.
Tested on a CPU notebook on 2026-12-23. The T4 machine should have the same software, which was not checked.

**Don't try container engines there.** Version 1 also tested udocker, and Docker and Podman were next. Kaggle ended the
run after about 100 seconds with "Canceled by backend", seconds after udocker tried `runc`. The cause is not known. The
checks were removed from `check.py`.

| | Result |
|---|---|
| Writing to `/`, `/etc`, `/usr/local/bin`, `/opt`, `/root` | works |
| `apt-get install` of 13 packages, including PostgreSQL, Redis, nginx, Java, Go and Rust | works, 60 s |
| C, Go, Java, Rust, Ruby, PHP, Node with an npm package | all ran |
| Python 3.9 with Django 3.2 through `uv` | works, 4 s |
| PostgreSQL, Redis, a web server on localhost | all answered |
| Already there | Python 3.13, Node 22, gcc, cmake, git, uv, Java, R, Julia, ffmpeg, tmux, jq |
| Internet, also port 22 | open; 119 MB/s from Hugging Face |
| `strace`, `chroot` | work |
| systemd, `/dev/kvm`, `/dev/fuse`, mounting, network devices, namespaces | not available |
| A Docker image (`python:3.11-slim`) through udocker's P1, P2 and F1 modes, which need no container engine | ran, but see the warning above |
| Browser (Playwright) | not known, the run ended during its installation |

Raw output: `results/kaggle-cpu.txt`.

## Limiting an agent

`landlock.py` starts a command that can only connect to chosen local ports and only write to chosen folders. It uses
Landlock (version 7 on Kaggle), which needs no privileges:

```
setpriv --reuid 12345 --regid 12345 --clear-groups python3 landlock.py --connect 8080 --write /tmp/task --write /dev -- COMMAND
```

On Kaggle, the model's port could be reached, while Hugging Face and GitHub were refused, and writing outside the folder was
refused. DNS lookups over UDP still get out. The other user could not read the notebook's Kaggle tokens from its processes.
Neither agent has been run under it yet. For memory, `prlimit --as=` works per process.

## Run it

`python3 build.py`, then `kaggle kernels push -p .`
