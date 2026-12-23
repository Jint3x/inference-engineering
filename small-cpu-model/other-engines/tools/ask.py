"""Speed on five kinds of prompts, from the server's own timings: ask.py PORT LABEL [tokens] [temperature]"""
import json, sys, time, urllib.request
from pathlib import Path
port, label = sys.argv[1:3]
new = int(sys.argv[3]) if len(sys.argv) > 3 else 200
temperature = float(sys.argv[4]) if len(sys.argv) > 4 else 0
CODE = Path("/home/user/work/tools/pget.py").read_text()
PROMPTS = {
    "code": ("Write a Python class for an LRU cache with a time-to-live per entry and thread safety, plus unit tests.", False),
    "think": ("A shop sells pens at 3 for 2 euros and notebooks at 5 euros. Mia spends exactly 31 euros and buys 21 pens. How many notebooks does she buy?", True),
    "prose": ("Write a detailed short story about a lighthouse keeper who finds a sealed letter washed ashore. No dialogue.", False),
    "chat": ("I have a free weekend in Lisbon with two kids aged 6 and 10. Suggest a relaxed plan for both days with food ideas.", False),
    "edit": ("Return this file in full with the variable `chunk` renamed to `part_size` everywhere and no other change:\n\n```python\n" + CODE + "```", False),
}
rows = {}
for name, (prompt, think) in PROMPTS.items():
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": new, "temperature": temperature, "top_p": 0.95, "seed": 1,
            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": think}}
    call = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(call, timeout=600))
    t, m = reply["timings"], reply["choices"][0]["message"]
    rows[name] = {"read": round(t["prompt_per_second"], 1), "answer": round(t["predicted_per_second"], 1), "tokens": t["predicted_n"], "drafted": t.get("draft_n"),
                  "accepted": t.get("draft_n_accepted"), "text": ((m.get("reasoning_content") or "") + (m.get("content") or ""))}
with open("/home/user/work/runs/ask.jsonl", "a") as f:
    f.write(json.dumps({"time": time.strftime("%H:%M"), "label": label, "temperature": temperature, "rows": rows}) + "\n")
print(label.ljust(34), " ".join(f"{k} {v['answer']}" + (f" ({v['accepted']}/{v['drafted']})" if v["drafted"] else "") for k, v in rows.items()), "| read", rows["edit"]["read"])
