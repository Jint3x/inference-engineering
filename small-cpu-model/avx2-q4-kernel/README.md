# Faster Q4_0 kernels for AVX2 without VNNI

llama.cpp's repacked Q4_0 kernels make the weights signed, then spend an abs, a sign, a `vpmaddubsw` and
a `vpmaddwd` on every 32 products. On Zen 2 `vpmaddubsw` has one port, at one per cycle (uops.info).

The patch keeps the weights as unsigned nibbles (weight + 8), adds four `vpmaddubsw` results in int16,
where they cannot overflow, and uses one `vpmaddwd` per block. It then subtracts 8 times the sum of the
activations.

Measured in a cloud container (Xeon, build limited to AVX2, 4 threads, LFM3-1.7B QAD-Q4_0), tokens per second:

| Build | Prefill 256 | Decode |
|---|---|---|
| llama.cpp b13368 | 94.6 | 19.5 |
| with the patch | 179.1 | 28.3 |

**Not confirmed on Kaggle yet.** Open problem: with a DFlash2 drafter this clang build drops to 7 to 9
tokens per second, while the ready-made gcc build reaches 14 to 21. The cause is not known yet.

`test_kernels.cpp` compares the new kernels with the old ones, including extreme values: 72 of 72 cases
give identical bits. From a patched and built llama.cpp folder (static, build folder `build`):

    git apply avx2-q4-kernel.patch
    clang++ -O2 -mavx2 -mfma -mf16c -mbmi2 -std=c++17 -DGGML_USE_CPU_REPACK -Iggml/include -Iggml/src \
        -Iggml/src/ggml-cpu -Iggml/src/ggml-cpu/arch/x86 test_kernels.cpp -o test_kernels \
        build/ggml/src/libggml-cpu.a build/ggml/src/libggml-base.a -lpthread -ldl -Wl,--allow-multiple-definition
