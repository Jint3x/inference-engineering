# llama.cpp built for the T4

Builds llama.cpp b13646 (commit 15dd768) on a Kaggle machine without a GPU, which uses no GPU quota. The official
Linux release works too, but has no NCCL, which llama.cpp uses to exchange data between GPUs in tensor mode.

- CUDA 12.8, only for sm_75 (Turing), NCCL from the `nvidia-nccl-cu12` package.
- Output: `llamacpp-b13646.tar.gz` with the programs and the libraries they need.

Run: `python build.py` in a Kaggle notebook with internet access.

| Run | Result |
|---|---|
| 1 | failed after 4 minutes: `nvml.h` missing, fixed by installing `cuda-nvml-dev` |
| 2 | built in about 45 minutes, 1.06 GB. Works on two T4s, needs the GPU driver (`libcuda.so.1`) even to start |

Findings from the source of this version: `--split-mode tensor` accepts Qwen4 (it isn't on the list of
unsupported models in `llama-arch.cpp`), and it works on two T4s.
