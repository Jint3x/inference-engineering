"""Speed of SGLang's server on port 8200, in seconds per token: prompt of about 500 tokens, then 48 new ones"""
import json, time, urllib.request
text = open("/home/user/work/eval.txt").read()
def ask(chars, new):
    body = {"text": text[chars:chars + 2000], "sampling_params": {"max_new_tokens": new, "temperature": 0, "ignore_eos": True}}
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8200/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300))
    return time.time() - t, r["meta_info"]["prompt_tokens"], r["text"]
ask(0, 4)
for k in range(1, 4):
    one, n, _ = ask(5000 * k, 1); more, n2, out = ask(5000 * k + 2500, 49)
    one2, n3, _ = ask(5000 * k + 100, 1)
    print(f"read {n / one:.0f} and {n3 / one2:.0f} tokens/s, answer {1000 * (more - one) / 48:.1f} ms per token = {48 / (more - one):.1f} tokens/s")
