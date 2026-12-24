"""A server that switches between two versions with every request gets each request twice: ab.py PORT TOKENS ROUNDS [agent conversations, like 01]"""
import json, re, sys, urllib.request
port, new, rounds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); talks = sys.argv[4] if len(sys.argv) > 4 else ""
source = open("ask.py").read(); space = {}; exec(source[source.index("CODE = "):source.index("rows = {}")], {"Path": __import__("pathlib").Path}, space)
asks = {name: ([{"role": "user", "content": p}], think) for name, (p, think) in space["PROMPTS"].items()}
if talks: talk = json.load(open("../../other-engines/agent-prompts.json")); asks = {f"agent {i}": (talk[int(i)]["messages"], False) for i in talks}
def ask(messages, think):
    body = {"messages": messages, "max_tokens": new, "temperature": 0, "cache_prompt": bool(talks), "chat_template_kwargs": {"enable_thinking": think}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900)); t = r["timings"]
    return t["predicted_ms"] / t["predicted_n"], t.get("draft_n") or 0, t.get("draft_n_accepted") or 0, json.dumps(r["choices"][0]["message"])
ms = {name: ([], []) for name in asks}; note = {}; same = True; extra = 0
for r in range(rounds):
    for name, a in asks.items():
        x = ask(*a); y = ask(*a); ms[name][0].append(x[0]); ms[name][1].append(y[0]); same &= x[3] == y[3]; note[name] = f"{x[2]}/{x[1]} and {y[2]}/{y[1]}"
gain = []
for name, (a, b) in ms.items():
    a, b = sum(a) / rounds, sum(b) / rounds; gain.append(a / b); print(f"{name}: {1000 / a:.1f} -> {1000 / b:.1f} tokens/s ({100 * (a / b - 1):+.1f}%), guesses right {note[name]}")
print(f"mean {100 * (sum(gain) / len(gain) - 1):+.1f}%, same answers: {same}")
