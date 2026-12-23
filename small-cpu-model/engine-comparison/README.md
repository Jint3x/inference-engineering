# Which CPU engine is fastest for a small model?

One Kaggle CPU notebook runs the same small models on several engines, on the same machine, because Kaggle hands out
different processors from run to run. Compare numbers only within one run.

- Models: LFM3-1.7B on every engine, Nanbeige4.3-3B on llama.cpp and ik_llama.cpp
- Engines: llama.cpp b13368, ik_llama.cpp 025ea70, OpenVINO GenAI 2027.0 nightly, ONNX Runtime 1.32.0, LiteRT-LM 0.21.0
- Prompts of 512 and 4096 tokens, one user, median of 3 repeats. Generated tokens vary by test and are in the results.
- The engines use different 4-bit files, so this compares ready-made builds and not identical weights.

## Run it

```
python3 build_notebook.py      # writes run.py, the single file Kaggle takes
kaggle kernels push -p .
```

`notebook.py` is the experiment, and the two `*_bench.py` files time OpenVINO and ONNX Runtime.

## Results on Kaggle

Notebook version 1, 2026-12-23, Intel Xeon 2.20 GHz (Broadwell, 2 cores, 4 threads, AVX2). Tokens per second, median of 3.
All values and repeats are in `results/kaggle-broadwell-v1/`.

LFM3-1.7B with 4 threads:

| Engine | Model file | Prefill 512 | Prefill 4096 | Decode 256 |
|---|---|---:|---:|---:|
| ik_llama.cpp 025ea70, `-rtr 1` | QAD-Q4_0 | 72.2 | 65.0 | 19.3 |
| llama.cpp b13368 | QAD-Q4_0 | 41.5 | 39.4 | 15.7 |
| ONNX Runtime 1.32.0 | q4 | 41.8 | 39.1 | 11.2 |
| LiteRT-LM 0.21.0 | mixed int4 | 33.4 | not run | 10.4 |
| OpenVINO 2027.0 nightly, paged attention | int4 | 37.3 | 38.4 | 4.9 |
| OpenVINO 2027.0 nightly, SDPA | int4 | 37.5 | 31.1 | 4.8 |

The llama.cpp tools time decode from an empty context, and the other three engines after the 512-token prompt.

ik_llama.cpp with other settings, LFM3-1.7B, 512-token prompt and 128 generated:

| Setting | Prefill | Decode |
|---|---:|---:|
| 4 threads, no run-time repack | 53.2 | 15.5 |
| 2 threads | 61.0 | 14.8 |
| 3 threads | 54.9 | 15.2 |
| 4 threads, Q4_K_M file | 55.8 | 17.0 |

Nanbeige4.3-3B, 512-token prompt and 64 generated:

| Engine | File | Prefill | Decode |
|---|---|---:|---:|
| llama.cpp b13368 | Q4_K_M | 9.7 | 4.2 |
| llama.cpp b13368 | Q4_0 | 9.3 | 4.5 |
| ik_llama.cpp 025ea70 | Q4_K_M | 12.3 | 4.4 |
| ik_llama.cpp 025ea70 | Q4_0 | 15.9 | 5.2 |

What this shows:

- ik_llama.cpp is the fastest ready-made engine here. It needs `-rtr 1` and all 4 threads.
- OpenVINO, ONNX Runtime and LiteRT-LM generate text more slowly than plain llama.cpp on this processor. None of them has a clear lead on prefill.
- No engine reached 30 tokens per second on this machine.

The notebook also asked two questions, a time sum and one that needs a tool call, to see if the answers make sense.
llama.cpp with LFM3 and ik_llama.cpp with Nanbeige got both right. ik_llama.cpp with LFM3 did not start, because the
port was still in use, so that pair was only seen answering in the container tests. `notebook.py` now uses one port per server.

## Checks outside Kaggle

- [Each engine on its own](results/container-smoke-test.md)
- [ik_llama.cpp against the patched llama.cpp](results/container-patched-llama-cpp.md): the patched llama.cpp decodes about a third faster
- [Drafting with ik_llama.cpp](results/container-drafting.md): no clear gain
