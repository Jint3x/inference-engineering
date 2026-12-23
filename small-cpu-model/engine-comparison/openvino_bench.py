"""OpenVINO GenAI benchmark: openvino_bench.py MODEL_DIR THREADS PROMPT_TOKENS NEW_TOKENS REPEATS BACKEND(PA|SDPA)"""
import json, sys
import numpy as np, openvino as ov, openvino_genai as genai

folder, threads, n_prompt, n_new, repeats, backend = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6]
pipe = genai.LLMPipeline(folder, "CPU", INFERENCE_NUM_THREADS=threads, ATTENTION_BACKEND=backend)
config = genai.GenerationConfig()
config.max_new_tokens, config.ignore_eos = n_new, True
rng = np.random.default_rng(0)
for _ in range(repeats):
    ids = ov.Tensor(rng.integers(1000, 100000, (1, n_prompt)).astype(np.int64))
    m = pipe.generate(ids, config).perf_metrics
    print(json.dumps({"prefill": n_prompt / m.get_ttft().mean * 1000, "decode": 1000 / m.get_tpot().mean}), flush=True)
