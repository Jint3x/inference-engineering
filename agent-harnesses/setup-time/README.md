# How long does it take to get a notebook ready for agents?

Measured on Kaggle CPU notebooks on 2026-12-23, one run each. The T4 machine was not measured.

**The tools are not what takes long, and packing them does not help.** They need 75 seconds, and that can happen while the
model loads. The model needs about 11 minutes, and there attached data could save a few.

## Tools

Node 22, Python 3.13, gcc, git, uv and ripgrep are already on the machine. The rest, all installed at the same time:

| What | Seconds |
|---|---|
| Python 3.10, 3.11 and 3.12 | 6 |
| 19 Python packages, such as pytest, numpy, pandas, Django and FastAPI | 6 |
| OpenCode | 7 |
| 12 Node packages, such as TypeScript, Jest, ESLint and React | 34 |
| 10 system packages, such as PostgreSQL, Redis, Go, Rust, Ruby and PHP | 74 |
| **All of them** | **about 75** |
| The same from one packed file (438 MB) in an attached private dataset | 76 |

The packed file saves only the download. Most of the time goes into unpacking, which stays.

## Large files

| Source | Speed | 44 GB would take |
|---|---|---|
| attached Kaggle dataset, one reader | 230 to 245 MB/s | 3 min |
| attached Kaggle dataset, four readers | about 390 MB/s | 2 min |
| Hugging Face, eight connections | 167 MB/s | 4.5 min |
| Hugging Face, one connection | 69 MB/s | 11 min |

- The 44 GB are calculated from 6 GB reads. The model and its n-gram table took about 7 minutes in the Qwen4 runs.
- Earlier, files attached from another *notebook* were read at only 20 to 45 MB/s on the T4 machine. These here came from
  *datasets*. Which of the two made the difference is not known, so measure it on the T4 machine before relying on it.

## Run it

`install.py` measures and packs, `restore.py` reads the pack, `big_files.py` compares the sources. Each is a whole notebook.
