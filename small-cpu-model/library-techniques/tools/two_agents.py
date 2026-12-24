"""Two agents take turns at the server: each sends its growing conversation (tool results of 30 to 60 lines), like two coding agents. Prints the waiting time until the answer starts."""
import json, sys, time, urllib.request
port, label = sys.argv[1], sys.argv[2]
def doc(who, k): return "\n".join(f"{who}{k}-{i}: file src/{who}/module_{(i * 7 + k) % 50}.py, line {i * 13 % 400}, function handle_{who}_{i}, status {'ok' if i % 5 else 'failed'}" for i in range(28))
talk = {w: [{"role": "user", "content": f"You are agent {w}. Read this list and say in one sentence how many entries failed.\n" + doc(w, 0)}] for w in "ab"}
for turn in range(4):
    for w in "ab":
        body = {"model": "x", "messages": talk[w], "max_tokens": 24, "temperature": 0, "stream": True, "reasoning_effort": "none", "stream_options": {"include_usage": True}}; t = time.time(); first = None; text = ""; usage = {}
        for line in urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})):
            if not line.startswith(b"data: {"): continue
            d = json.loads(line[6:]); usage = d.get("usage") or usage
            for c in d["choices"]:
                x = c["delta"].get("content") or c["delta"].get("reasoning_content")
                if x: first = first or time.time() - t; text += x
        print(f"{label}: turn {turn + 1}, agent {w}: prompt {usage.get('prompt_tokens')}, first word after {first or 0:.1f} s | {text[:70]!r}", flush=True)
        talk[w] += [{"role": "assistant", "content": text}, {"role": "user", "content": "Here are three more lines, answer again.\n" + doc(w, turn + 1)[:300]}]
