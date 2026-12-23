"""ONNX Runtime greedy decode benchmark: ortb.py MODEL THREADS PROMPT_TOKENS NEW_TOKENS REPEATS"""
import json, sys, time
import numpy as np, onnxruntime as ort
path, threads, n_prompt, n_new, repeats = sys.argv[1], *map(int, sys.argv[2:6])
o = ort.SessionOptions(); o.intra_op_num_threads = threads
s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
types = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(float16)": np.float16}
inputs = {i.name: i for i in s.get_inputs()}
outs = [x.name for x in s.get_outputs()]
def empty(i):
    shape = [1 if k == 0 else (d if isinstance(d, int) else 0) for k, d in enumerate(i.shape)]
    return np.zeros(shape, types[i.type])
rng = np.random.default_rng(0)
for r in range(repeats):
    cache = {n: empty(i) for n, i in inputs.items() if n.startswith("past")}
    ids = rng.integers(1000, 100000, (1, n_prompt)); done = 0; t0 = time.perf_counter(); marks = []
    for _ in range(n_new + 1):
        total = done + ids.shape[1]
        feed = {"input_ids": ids, "attention_mask": np.ones((1, total), np.int64),
                "position_ids": np.arange(done, total)[None], "logits_to_keep": np.array(1, np.int64), **cache}
        feed = {k: v.reshape([d if isinstance(d, int) else -1 for d in inputs[k].shape]) if k == "logits_to_keep" else v
                for k, v in feed.items() if k in inputs}
        res = dict(zip(outs, s.run(None, feed))); done = total
        ids = res["logits"][:, -1].argmax(-1)[:, None].astype(np.int64)
        cache = {n: res[n.replace("past_conv", "present_conv").replace("past_key_values", "present")] for n in cache}
        marks.append(time.perf_counter())
    print(json.dumps({"prefill": n_prompt / (marks[0] - t0), "decode": n_new / (marks[-1] - marks[0])}), flush=True)
