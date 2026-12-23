# Faster llama.cpp kernels for AVX2 without VNNI

Patches for llama.cpp b13368 (commit 7b923e6). Kaggle's CPUs have no VNNI, and llama.cpp's fast paths there
left a lot unused.

1. **Q4_0** (`avx2-kernels.patch`). The old kernel makes the weights signed, then spends an abs, a sign, a
   `vpmaddubsw` and a `vpmaddwd` on every 32 products. The new one keeps them as unsigned nibbles, adds four
   `vpmaddubsw` results in int16, where they cannot overflow, and uses one `vpmaddwd` per block.
2. **Q6_K** (same patch). llama.cpp has no repacked Q6_K for x86, so the output layer of both models, which is
   Q6_K, ran row by row. It took 27% of LFM3's decode time and 25% of MiniCPM5's.
3. **Prompts on sparse models** (`moe-prefill-draft.patch`, apply it second). Tokens that share an expert are
   computed four at a time. Draft: one speed measurement, results not checked yet.

`test_kernels.cpp` compares 1 and 2 with llama.cpp's own versions, including extreme values. Q4_0: 72 of 72 cases
give identical bits. Q6_K: 36 of 36 agree to float rounding.

## Results on Kaggle: step 1 only

Intel Xeon 2.20 GHz (Broadwell, 2 cores, 4 threads), `run.py`, all rows in `results-kaggle-broadwell.jsonl`.
Tokens per second:

| Model | Build | Prefill 512 | Decode 128 |
|---|---|---|---|
| LFM3-1.7B QAD-Q4_0 | stock | 35.3 | 15.0 |
| | step 1 | 62.9 to 64.3 | 19.2 to 19.4 |
| MiniCPM5-15B-A2.5B Q4_0 | stock | 15.9 | 9.1 |
| | step 1 | 26.3 | 11.2 |

This machine is slower than the EPYC one of the baselines: stock LFM3 decodes at 15 here and at 23 there.
The patches have not run on the EPYC machine yet.

Drafters made every model slower here too: LFM3 with DFlash2 went from 16 and 18 to 15 and 12 at best, MiniCPM5
with DSpark from 9 and 11 to 5 and 7 (agent and code prompt).

## Results in a cloud container: steps 1 to 3

Newer 4-core Xeon with the build limited to AVX2, so only a hint for Kaggle. Tokens per second:

| Model | Build | Prefill | Decode |
|---|---|---|---|
| LFM3-1.7B QAD-Q4_0 | stock kernels (clang build) | 95 | 19.5 |
| | step 1 | 169 | 29.4 |
| | steps 1 and 2 | 168 | 32.3 |
| MiniCPM5-15B-A2.5B Q4_0 | step 1 | 69 | 18.1 |
| MiniCPM5 with other tensor types | steps 1 and 2 | 79 | 20.5 |
| | steps 1 to 3 | 84 | not measured |

Prefill is over 256 tokens for LFM3 and 128 for MiniCPM5, except 512 in the last row.
"Other tensor types" is `minicpm5-tensor-types.txt`: only Q4_0 and Q6_K, the two formats that are now fast.

LFM3's output layer in other formats (step 1 only), compared with the original file on 32 KB of mixed text:

| Output layer | Decode | Mean KL divergence | Same top token |
|---|---|---|---|
| Q6_K, original | 29.4 | | |
| Q4_0 | 34.5 | 0.056 | 88.9% |
| Q8_0 | 27.2 | 0.003 | 97.2% |

Q4_0 there changes the output noticeably, which is why step 2 speeds up Q6_K instead.

## Build

Use gcc with OpenMP. A clang build without OpenMP was 2 to 3 times slower with drafters.

    git apply avx2-kernels.patch
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON \
        -DGGML_F16C=ON -DGGML_BMI2=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_C_FLAGS=-mtune=znver2 -DCMAKE_CXX_FLAGS=-mtune=znver2
    ninja -C build llama-server llama-bench
    g++ -O2 -mavx2 -mfma -mf16c -mbmi2 -std=c++17 -DGGML_USE_CPU_REPACK -Iggml/include -Iggml/src -Iggml/src/ggml-cpu \
        -Iggml/src/ggml-cpu/arch/x86 test_kernels.cpp -o test_kernels build/ggml/src/libggml-cpu.a \
        build/ggml/src/libggml-base.a -fopenmp -lpthread -ldl -Wl,--allow-multiple-definition

## Next

1. Run steps 1 and 2 on Kaggle against stock, for LFM3, MiniCPM5 and Nanbeige.
2. Make the MiniCPM5 file from the original weights, not from an already quantized one, and measure what it loses.
3. Check the results of step 3.
4. Test the best setups on agent-style tasks.
