"""Speed and answers of an OpenVINO GenAI model: ov_bench.py MODEL_DIR [new_tokens] [prompt_tokens ...]"""
import sys, time
import openvino_genai as og
import openvino as ov

model, new = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 128
sizes = [int(x) for x in sys.argv[3:]] or [512]
print("openvino", ov.__version__, flush=True)
start = time.time()
pipe = og.LLMPipeline(model, "CPU", PERFORMANCE_HINT="LATENCY", INFERENCE_NUM_THREADS=4)
print(f"load {time.time()-start:.0f} s", flush=True)
tok = pipe.get_tokenizer()
text = open("/home/user/work/eval.txt").read()
ids = tok.encode(text).input_ids.data
cfg = og.GenerationConfig(max_new_tokens=new, ignore_eos=True, do_sample=False)
for n in sizes:
    for rep in range(3):
        part = ov.Tensor(ids[:, rep * 7: rep * 7 + n].copy())
        r = pipe.generate(og.TokenizedInputs(part, ov.Tensor((part.data * 0 + 1))), cfg)
        m = r.perf_metrics
        print(f"prompt {n}: read {n / m.get_ttft().mean * 1000:.1f} tok/s, answer {1000 / m.get_tpot().mean:.2f} tok/s", flush=True)
chat = tok.apply_chat_template([{"role": "user", "content": "A train leaves at 14:35 and arrives at 17:10. How long is the trip? Think briefly."}], add_generation_prompt=True)
print(pipe.generate(chat, og.GenerationConfig(max_new_tokens=200, do_sample=False)))
