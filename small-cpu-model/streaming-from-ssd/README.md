# Streaming the model from the SSD

Question: can other block placement, order, parallel reads or storage formats bring the weights faster from the SSD to memory and the CPU?

2026-12-24, 04:13 to 05:00 UTC, second searcher. Machine: our cloud container, 4 cores, 15 GB of memory, one virtual disk (the real drive behind
it is not visible). Model: MiniCPM5 in 4 bits, 9.0 GB on disk with everything the engine needs. A word is a token, an expert is one of 160 parts per layer.

## In short
1. Loading took 16 s, now 2.6 to 3.1 s. The first word of the server comes 3.4 instead of 17.9 s after the start. Same answers, same writing speed afterwards.
   Patch: `ready-file.patch`, for `engine.h` and `bench.cpp` of the engine version of 2026-12-24 01:19 UTC.
2. Placing blocks closer together on the SSD brings nothing once a read has 128 KB or more. Reads in random order were as fast as reads in a row.
   What counts is big reads, several at once, past the system's file cache. Our experts are 1.7 MB each, so they are big enough.
3. While writing, nothing comes from the SSD, because the whole model is in memory. So the SSD can't make writing faster. It can make the model need less
   memory: with half of the experts in memory, agent text waits about 1 ms per word for the SSD. That is a replay, not built into the engine.

## Where the time goes
| Way | Speed |
|---|---|
| memory to CPU while writing | 40 to 60 GB/s in good hours |
| SSD, big direct reads, several at once | 3.4 to 4.0 GB/s |
| SSD, one direct reader, 128 KB / 1 MB / 4 MB per read | 1.6 / 2.4 / 3.6 GB/s |
| SSD, one reader through the file cache | 1.1 GB/s |
| parts of the disk not read since the container woke up | 0.04 to 0.16 GB/s |

So the SSD is about 15 times slower than memory. One word reads 1.25 GB, which would be 0.35 s per word from the SSD alone.

The last line is special to these containers: after a pause the disk seems to come back over the network, piece by piece, when it is first read. The speed
varied a lot. 64 readers gave 0.10 to 0.16 GB/s in most tests, one reader 0.03 to 0.06. The whole model takes about a minute this way, whatever the format.

## Size, order and number of reads (4 GB test file, direct reads)
| Read | one at a time | 16 to 64 at a time |
|---|---|---|
| 4 KB, random | 0.09 GB/s | 0.45 (0.58 with 256) |
| 16 KB, random | | 1.4 |
| 64 KB, random | | 3.1 |
| 128 KB, random | | 3.7 |
| 1 MB, random | | 4.0 |
| 1 MB, in a row | 2.4 | 3.3 to 3.4 |
| 1.7 MB (one expert), random | 2.7 | 3.1 to 3.4 |

Order and closeness matter only for small reads, such as looking up single rows of a table. There, asking for all rows at once is worth 5 to 6 times.

## Loading the model
Before: one thread reads 8,700 matrices through the file cache, copies each twice and rearranges it. Now: a "ready" file holds the weights exactly the way they
lie in memory. 16 readers fetch pieces of 4 MB straight to their final place, nothing is copied or rearranged. `bench MODEL WEIGHTS save OUT.ready` writes it
(9.04 GB, it replaces the four old files at run time, the drafter stays separate), then OUT.ready is given as the model and `-` as the weights folder.

| Loading, file cache emptied before | seconds (2 rounds) |
|---|---|
| before | 15.9, 16.0 |
| ready file, 1 reader | 4.9, 4.8 |
| 4 readers | 3.1, 3.2 |
| 8 readers | 3.1, 3.0 |
| 16 readers | 2.6, 2.6 |

Checked: the states for passes of 1 to 40 words and the prompt reader, and the scores of the output layer, are the same to the bit. Two answers of 100 words with the
drafter are the same. Writing speed in turns, three rounds: 58.2, 57.8, 58.2 against 55.8, 58.3, 56.8 tokens/s. Not checked: a CPU without AMX. The file depends
on the layout, so it has to be written again when the engine's layout changes (the first 8 bytes hold a version for that).

## Streaming experts while writing
Recorded: the experts chosen for 4,096 words of an agent conversation and of the mixed calibration text. Share of needed experts already in memory, after a
warm-up of 1,024 words, by the rule for what to throw out:

| Experts in memory | agent: last used | agent: often and recent | mixed: often and recent | agent: perfect foresight |
|---|---|---|---|---|
| 10 % (0.7 GB) | 42.4 % | 61.9 % | 67.5 % | 75.9 % |
| 25 % (1.8 GB) | 85.8 % | 87.5 % | 91.0 % | 94.3 % |
| 50 % (3.7 GB) | 99.2 % | 99.2 % | 99.7 % | 99.7 % |
| 75 % (5.5 GB) | 100 % | 100 % | 100 % | 100 % |

Played against the real disk (400 words after the warm-up), waiting per pass. Calculating a one-word pass takes 21 to 30 ms on top.

| Experts in memory | words per pass | missing experts | file cache, one after another | direct, one after another | all missing ones of a layer at once |
|---|---|---|---|---|---|
| 50 % | 1 | 1.9 | 1.7 ms | 1.2 ms | 1.1 ms |
| 50 % | 5 | 11.9 | | | 6.6 ms |
| 25 % | 1 | 40.7 | 34.8 ms | 26.1 ms | 19.6 ms |
| 25 % | 5 | 172.5 | | | 81.6 ms |

- So 3.7 GB less memory would cost about 5 % of the speed with one word per pass, and maybe 15 % with 5. Today it is not needed, since the model fits. It matters
  for a machine with 8 GB, or for a bigger model of this kind.
- Only two texts, both alike. After a jump from one to the other 7 experts per word were missing at first with half in memory, and 3 after ten words.
  A text in another language or field could need quite different experts.
- Loading can use the same fact: read the most needed half first and start writing, the rest follows. On a woken-up container that could halve the minute of waiting.
  An estimate, not built.

## Other ways to store the weights
- Lossless packing: our 4-bit weights could shrink by 4.5 % at most, so 0.1 s of loading. Not worth it.
- Fewer bits would shrink the reads in proportion, but the quality tests of last night ruled that out for MiniCPM5.
- The embeddings (0.53 GB) need not be loaded: a word needs one row of 4 KB, about 0.05 ms from the SSD. Saves 0.15 s and 0.5 GB of memory. An estimate, not built.

## What others do (numbers are theirs)
- [SSD-LLaMA](https://arxiv.org/html/2609.18110v1), September 2026: every expert in one piece, one direct read each, many at once, lossless packing unpacked on the GPU,
  cache in three levels. Runs a model with 2.8 trillion weights at over 1 word per second on a PC with an RTX 5090.
- [llama.cpp, pull request 25294](https://github.com/ggml-org/llama.cpp/pull/25294), still open when I looked: streams experts with direct reads and several readers. 2.4 times faster writing
  and 5.3 times faster reading than the way through the file cache, on a 254 GB model.
- [Edge0](https://arxiv.org/pdf/2609.18063): a model of 35 billion weights at about 20 words per second in 3 GB of memory, with training so that the experts can be predicted.
- Experts that are used together stored next to each other: one project reports 18 to 31 % fewer reads
  ([issue 1702](https://github.com/1bit-MONSTER/engine/issues/1702)), another about half the waiting ([mlx-lm 1438](https://github.com/ml-explore/mlx-lm/issues/1438)), others no gain. Our disk
  measurement says no gain for experts of 1.7 MB.
- [fastsafetensors](https://arxiv.org/html/2505.23072v1): loads models 4.8 to 7.5 times faster with parallel direct reads, the same principle as the ready file.

## Files
- `ready-file.patch`: the faster loading
- `tools/disk.cpp`: speed of a file for any size, order and number of reads. `tools/first.cpp`: the same for parts never read before
- `tools/trace.cpp`: records which experts a text needs. It needs a small addition to `engine.h`: a vector `trace` that gets the 16 chosen experts of every word and layer
- `tools/cache.cpp`, `tools/replay.cpp`: play such a recording against a cache, and against the real disk
