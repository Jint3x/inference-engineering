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

## Results

- Kaggle: version 1 started on 2026-12-23. Results are added when it finishes.
- [First check outside Kaggle](results/container-smoke-test.md)
- [Drafting with ik_llama.cpp, outside Kaggle](results/container-drafting.md): no clear gain
