# Fast start on Kaggle

Question: how can the Q4_K_S server on [NInfer-all](../ninfer-all/) be ready sooner than 11 minutes after a
notebook starts?

## Where the 11 minutes went

Measured on T4 x2 in the session of 2026-12-23 (`../ninfer-all/logs/worker-v5.log`), with one connection per file:

| Step | Time |
|---|---|
| Download the model (22.5 GB) and the n-gram table (21.8 GB) to the local disk | 7 min |
| Read the model from disk onto the cards | 1 min |
| Read the n-gram table from disk into memory | 2 min 45 s |

The local disk is the main brake. It writes about 220 MB/s, and on the T4 machine it read about 240 MB/s. Both files
together don't fit in the 30 GiB of memory, so the second one always came from the disk again.

## What `fast_start.py` does

1. Fetch the model straight into a memory file with 24 connections. A memory file (`memfd_create`) isn't bound by
   the 14 GB of `/dev/shm`, and the engine opens it like a normal file.
2. Start the engine, which loads the model onto the cards from memory. Then drop the file.
3. Fetch the n-gram table into the memory that this frees. The engine reads its rows from there
   (`--ngram-residency disk`), so the table is never copied or read a second time.

## Result

T4 x2, 2026-12-23, files from Hugging Face, `load_test.py`. Raw numbers: `results/2026-12-23-t4x2-load-test.json`, log in
`logs/`.

| | Two agents, no drafting | Two agents, DFlash2 |
|---|---|---|
| Model in memory | 31 s | 32 s |
| Model on the cards | 40 s | 42 s |
| **Ready, n-gram table complete** | **66 s** | **68 s** |
| Window for each of 2 requests | 200,704 tokens | 180,224 tokens |
| GPU memory in use, free on the fuller card | 14,415 + 13,787 MiB, 507 MiB | 14,465 + 13,735 MiB, 463 MiB |
| Decode code / prose / chat | 71.8 / 71.5 / 71.0 tokens/s | 151.2 / 74.0 / 74.6 tokens/s |
| Prefill, 626 and 4,408 tokens | 1,043 and 1,348 tokens/s | 1,049 and 1,307 tokens/s |
| 2 short requests at once | 58.3 tokens/s each | 73.5 tokens/s each (code and prose mixed) |

- Speeds are single runs. Decode is the same as with `--ngram-residency ram`. Prefill is 5 to 24% lower than in the speed
  tests. Probable reason, not checked: with the large windows the engine reads prompts in steps of 1,024 tokens, not 2,048.
- Both starts found the engine already unpacked. On a fresh machine unpacking runs next to the download. The model was
  then in memory after 37 to 40 s instead of 31 to 32 s, so expect about 75 s until ready.
- Main memory: up to 26.4 GiB while loading and 25.7 GiB when ready, of 30 GiB. That includes 4 GiB for `--host-cache-mib`.

## Use

```
python fast_start.py [server options]
```

Wait for `/tmp/model-server-ready.json` before sending requests. `/health` answers earlier, while part of the table is
still missing, and the output would then be wrong.

## Where to fetch the files from

Kaggle CPU notebooks (4 CPUs), 2026-12-23. Raw numbers: `results/`.

| Source | 1 connection | 8 | 24 | How measured |
|---|---|---|---|---|
| Hugging Face, thrown away | 75 MB/s | 659 | 919 (16), 926 (32) | 12 s each |
| Hugging Face, into memory | | | 498, 639 | 16.1 GB |
| Hugging Face's own `hf_xet`, high performance mode | | | 271 | 11.5 GB into `/dev/shm`; 180 to disk |
| Kaggle notebook output | 173 | 701 | 704 | whole file of 15.7 GB, first read |
| Kaggle Dataset | 202 | 822 | 693 | 21.5 GB of a public dataset, first read |
| Kaggle Model | 83 | 557 | 1,014 | 21.0 GB of a popular public model, first read |

- Many connections matter most. The engine itself reads with one, which is why attached files looked slow before
  (20 to 45 MB/s).
- With 24 or more connections the four CPUs are the limit, for encryption, network and new memory pages.
- 24 connections with pieces of 256 MiB were best: both files in memory after 76 s. 32 with 256 MiB took as long, 16 with
  128 MiB 91 s, and 32 with 512 MiB 103 s. One run each. Speeds differ between machines: later runs took 84 to 127 s.
- Checksums of both files were correct.
- `speed_test.py` readings with 32 and 64 readers are too high: they came partly from the file cache.

## A private copy on Kaggle: a backup, not faster

Both files were uploaded as a private Kaggle Model and as a private Kaggle Dataset. `fast_start.py` uses such a copy when it
is attached. Kaggle first has to attach it. All this time the notebook counts as running, and none of its code runs.
CPU notebooks, 2026-12-23, seconds until both files were in memory:

| Copy | Wait until the notebook's code began | From the copy | From Hugging Face, same notebook |
|---|---|---|---|
| Kaggle Model, first time | 9 min | 68, again 52 | 84, again 84 |
| Kaggle Model, second time | not after 80 min | | |
| Kaggle Dataset, first time | 19 min | 93 | 84 |
| Kaggle Dataset, second time | 3 s | 98 | not recorded |

- The first start from a copy also unpacked the engine, which takes CPU time from the reading.
- **Kaggle Dataset:** slow to attach only once. After that it is about as fast as Hugging Face, so it is a good backup for
  when Hugging Face is down or limits downloads. Not tested on a GPU machine.
- **Kaggle Model:** reads faster, but the wait can't be predicted.

## Can the loading itself be cached?

Not in a way that helps. From memory, the engine is ready 8 to 9 s after its start, 4 s of that for moving 21 GiB onto the
cards. A saved state of a running server would be as large as the model, and would have to be fetched as well.

## Pitfalls

- The engine opens only files whose name ends in `.ninfer`, so each memory file gets a link with such a name.
- `LD_LIBRARY_PATH` must keep Kaggle's own value, which holds the folder of the GPU driver.
- When the server fails, the remaining downloads have to stop. Otherwise they fill the memory, and the crash hides the error.
