# Link between the two T4s

Measures what splitting a model costs: copy speed between the GPUs and to main memory, the time of one all-reduce
(the exchange that tensor parallelism needs several times per layer) from 4 KiB to 256 MiB, with and without direct
GPU-to-GPU access, and the matrix multiplication speed of one T4 in FP16 and FP32.

Run: `python gpu_link.py` on Kaggle with GPU T4 x2. About 3 minutes. Result: `gpu_link.json`.

Results: none yet.
