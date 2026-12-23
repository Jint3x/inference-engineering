# One full copy per T4 with llama.cpp

Nothing crosses between the GPUs, so two independent requests should run at full speed each. The price is a smaller
version of the model: GSQ-RCO IQ3_XXS needs 14.0 GB per GPU. Its authors report 100.2% of the original model's
average over five benchmarks, against 100.6% over four for Q4_K_S.

Run: `python one_copy.py` next to `bench_client.py` and `tools/llamacpp.py`. Result: `one_copy.json`.

Results: none yet.
