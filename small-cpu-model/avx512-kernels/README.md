# llama.cpp kernels for AVX-512 with VNNI

Same idea as `../avx2-kernels/`, rewritten for CPUs that have AVX-512 VNNI, plus faster reading of the weights.
Measured in a cloud container: 4 cores of a Xeon at 2.1 GHz with AVX-512, VNNI and AMX, 15 GB of memory, about
55 GB/s of read bandwidth. Speeds there vary by up to 25% between runs, so compare only neighbouring runs.
`results.jsonl` holds every run except the profiling and prefetch ones, whose numbers are only in the tables below.

## Side by side

One build (this patch without the last step below), three rounds taking turns, `side_by_side.py`, tokens per second:

| Model | Prefill 512 | Decode 128 |
|---|---|---|
| LFM3-1.7B QAD-Q4_0 | 196 to 248 | 31 to 34 |
| MiniCPM5-15B-A2.5B, fast file | 115 to 119 | 21 to 22 |
| Nanbeige4.3-3B, fast file | 42 to 45 | 8.6 to 8.8 |

MiniCPM5 was chosen for further work.

## What each step gave on MiniCPM5 (decode)

| Setup | Tokens per second |
|---|---|
| official Q4_K_M, stock release build | 12.5 |
| official Q4_K_M, AVX2 patches | 14.3 |
| fast file, stock release build | 14.2 |
| fast file, AVX2 patches | 19.8 to 20.1 |
| fast file, AVX-512 kernels | 20.4 to 22.2 |
| the same, large pages | 22.4 |
| the same, weights fetched 2 KB ahead (Q6_K 4 KB) | 24.5 |
| the same, 4 KB ahead | 26.1 to 26.6 |
| the same, 6 KB ahead (Q6_K 8 KB), now the default | 27.2 |

The last four rows are from a build with timers, which gave 21.7 without large pages. The final build, without timers,
was only checked for correct results.
The 4 KB and 6 KB rows differ by less than the noise. 12 KB was no better (26.7), and fetching into L2 instead of
L1 made no difference.

## Where the time goes

`op-times.patch` adds timers. Per token, before the last three steps: experts 44%, attention projections 27%,
output layer 11%, shared experts 5%. Those layers read weights at 35 to 41 GB/s, so memory is the limit, not arithmetic.
`memory_read.c` reads 590 KB pieces in a scattered order, as the experts do: 41 GB/s without prefetching, 43 to 51
at 1 KB ahead, 54 to 58 at 2 to 4 KB. With prefetching, the experts now read at about 50 GB/s.

One MiniCPM5 token reads about 1.5 GB, so 55 GB/s allows about 36 tokens per second.

## Long contexts

All speeds above are at 512 tokens or less. Another container measured MiniCPM5 with this build at 18.9 tokens per
second with an empty context, about 11.5 at 2,048 tokens and 5.2 at 7,500 to 8,000. That matters more for agent work
than the kernels here, and is not solved yet.

## Does it still answer the same?

Fast MiniCPM5 file, 18 chunks of 512 tokens, compared with the stock release build without repacking:

| Build | Mean KL divergence | Same top token |
|---|---|---|
| stock release with AMX and repacking, its default | 0.0085 | 94.7% |
| this patch | 0.0082 | 95.4% |
| AVX2 patches | 0.0086 | 95.1% |

So the patched builds stray from stock no more than two stock setups stray from each other.

## What did not help

- Drafters: DSpark on MiniCPM5 13 and 16 against 20 and 21 without. DFlash2 on LFM3 at best 38 against 33 on one
  prompt and 30 against 34 on the other.
- `OMP_WAIT_POLICY=active`, pinned threads and `glibc.malloc.hugetlb=1` on LFM3: within the noise.
- Fewer threads: decode grows almost evenly from 1 to 4 (MiniCPM5 6.4, 12.0, 17.2, 21.9).
- An AMX build: no faster in decode, and AMX does not cover the experts.

## Ideas not tried

- At the end of a thread's part of one expert, fetch the start of its part of the next expert. The experts are known
  before the multiplication starts.
- `attn_q` as Q4_0 instead of Q6_K, which would save about 60 MB per token. Check what it loses.
- A drafter with a cheaper verification step: up to 4 tokens share one read of the weights in the dense layers.
- AMX or the 8x8 kernels for the prompt side of the experts.

## Files and build

- `avx512-kernels.patch`: everything, for llama.cpp b13368 (commit 7b923e6). It already contains both patches of
  `../avx2-kernels/`. `../avx2-kernels/test_kernels.cpp` passes with it: Q4_0 72 of 72 identical, Q6_K 36 of 36 equal to
  float rounding.
- MiniCPM5 fast file: from the BF16 file of openbmb/MiniCPM5-15B-A2.5B-GGUF with the importance matrix of bartowski's
  repository. The Kaggle notebook of `../avx2-kernels/tuned-run/` makes it:

      llama-quantize --imatrix MiniCPM5-15B-A2.5B-imatrix.gguf --tensor-type-file minicpm5-tensor-types.txt \
          --output-tensor-type q6_K --token-embedding-type q6_K MiniCPM5-15B-A2.5B-BF16.gguf OUT.gguf q4_0 4

  The speeds above used a file with the same formats that was made from a Q4_0 file, so its answers are worse.
- Nanbeige fast file: the same command with `nanbeige-tensor-types.txt` and the importance matrix of
  mradermacher/Nanbeige4.3-3B-i1-GGUF.

Build:

    git apply avx512-kernels.patch
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_SSE42=ON \
        -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX_VNNI=ON -DGGML_AVX512=ON \
        -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON \
        -DCMAKE_C_FLAGS=-mtune=sapphirerapids -DCMAKE_CXX_FLAGS=-mtune=sapphirerapids
    ninja -C build llama-bench llama-server

For Ice Lake, leave out `GGML_AVX_VNNI` and `GGML_AVX512_BF16`. The kernels need only AVX-512 F, BW, VL and VNNI.
