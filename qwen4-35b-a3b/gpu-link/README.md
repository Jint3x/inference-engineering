# Link between the two T4s

Measures what splitting a model costs: copy speed between the GPUs and to main memory, the time of one all-reduce
(the exchange that tensor parallelism needs several times per layer), with and without direct GPU-to-GPU access,
and the matrix multiplication speed of one T4.

Run: `python gpu_link.py` on Kaggle with GPU T4 x2. About 3 minutes. Result: `gpu_link.json`.

## Results (2026-12-23, medians of 200 repeats up to 1 MiB and 20 above)

Two Tesla T4, driver 580.178.04, PCIe 3.0 x16 through the CPU's host bridge, no NVLink, 4 virtual CPUs (Xeon 2.0 GHz,
AVX-512), 31 GB of memory. Peer access between the GPUs works.

| | 4 KiB | 64 KiB | 1 MiB | 16 MiB | 256 MiB |
|---|---|---|---|---|---|
| GPU 0 to GPU 1 | 26 µs | 29 µs | 136 µs | 9.7 GB/s | 9.9 GB/s |
| GPU 1 to GPU 0 | 28 µs | 33 µs | 135 µs | 9.7 GB/s | 9.9 GB/s |
| within GPU 0 | 16 µs | 16 µs | 17 µs | 105 GB/s | 115 GB/s |
| main memory to GPU 0 | 20 µs | 26 µs | 108 µs | 12.1 GB/s | 12.4 GB/s |
| GPU 0 to main memory | 19 µs | 24 µs | 103 µs | 12.9 GB/s | 13.1 GB/s |
| NCCL all-reduce | 64 µs | 91 µs | 349 µs | 4.0 GB/s | 4.1 GB/s |

Times include waiting for both GPUs to finish, which alone takes most of the 16 µs in the "within GPU 0" row.
Matrix multiplication (4096 x 4096): 20.9 TFLOPS in FP16, 3.8 in FP32.

What this means:

- One all-reduce of a token's hidden state (8 to 16 KiB) costs about 65 µs with NCCL, against 26 µs for a direct
  copy. At two per layer and 40 layers, NCCL alone would add about 5 ms per generated token.
- Turning NCCL's peer access off, or forcing it on, changes little, so NCCL doesn't gain from the direct link here.
