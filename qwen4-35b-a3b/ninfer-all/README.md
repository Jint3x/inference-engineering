# NInfer-all on two T4 cards

[NInfer-all](https://github.com/iamwavecut/ninfer-all) release 2026-12-23.1 has kernels for Turing
cards and can split Qwen4-35B-A3B over two GPUs in two ways:

- **layers**: the first card runs the first layers, the second card the rest.
- **tensor**: both cards work on every layer and exchange partial results.

`run.py` compares both with and without drafting (MTP and DFlash2) and with 1, 4 and 8 requests at
once. It also tests one smaller IQ2_S model copy per card. The main quantization is ISTA-DASLab
GSQ-RCO Q4_K_S.

## Status

No results yet: waiting for a T4 x2 session.

## One copy per card

`convert_gguf.py` converts GSQ-RCO IQ3_XXS for NInfer-all on a CPU notebook. Its
[model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) reports 100.2% of the
original model's benchmark average, and 14.03 GB on the GPU (14.52 GB with the MTP layer). That
should just fit one T4, so each card could hold a full copy and nothing would cross between them.

## Running it

The release needs glibc 2.41 and Kaggle has 2.39. The engine is therefore packed with Debian 13's
`libc6`, `libstdc++6`, `libgcc-s1` and `zlib1g`, its interpreter path is changed with `patchelf`, and
the whole bundle is unpacked to `/tmp/eng`. After that, `python run.py [setup ...] [--repeats N]`.
