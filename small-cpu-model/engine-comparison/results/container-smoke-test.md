# First check outside Kaggle (2026-12-23)

Cloud container, 4 cores of a newer Intel Xeon at 2.10 GHz (it has AVX-512 and AMX). LFM3-1.7B, 4 threads,
512-token prompt, 64 generated tokens, tokens per second. This only shows that each engine works. It does not
predict Kaggle speed, and the rows are not a fair ranking, because only the first three were limited to AVX2.

| Engine | Model file | Prefill | Decode |
|---|---|---:|---:|
| llama.cpp 4ad6576, AVX2 build | QAD-Q4_0 GGUF | 79.7 | 19.9 |
| ik_llama.cpp 025ea70, AVX2 build, `-rtr 0` | QAD-Q4_0 GGUF | 85.8 | 12.2 |
| ik_llama.cpp 025ea70, AVX2 build, `-rtr 1` | QAD-Q4_0 GGUF | 123.8 | 26.0 |
| ONNX Runtime 1.32.0 | official q4 | 112.2 | 18.0 |
| LiteRT-LM 0.21.0 (256-token prompt, 256 generated) | mixed int4 | 285.0 | 16.9 |
| OpenVINO 2027.0 nightly, paged attention | int4 | 284.4 | 11.7 |
| OpenVINO 2027.0 nightly, SDPA | int4 | 386.4 | 11.3 |

OpenVINO, ONNX Runtime: second of two runs, since the first includes warm-up. LiteRT-LM: one run after its own warm-up.
Limiting OpenVINO with `ONEDNN_MAX_CPU_ISA=AVX2` failed to load the model on this machine.
