"""Speed in the middle of recorded coding-agent conversations (SWE-smith trajectories): agent.py PORT LABEL [new tokens]"""
import json, sys, time, urllib.request
port, label = sys.argv[1:3]; new = int(sys.argv[3]) if len(sys.argv) > 3 else 200
rows = []
for k, prompt in enumerate(json.load(open("/home/user/work/runs/agent-prompts.json"))):
    body = {"messages": prompt["messages"], "max_tokens": new, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": k % 2 == 1}}
    call = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(call, timeout=900)); t, m = r["timings"], r["choices"][0]["message"]
    rows.append({"context": t["prompt_n"], "read": round(t["prompt_per_second"], 1), "answer": round(t["predicted_per_second"], 1), "tokens": t["predicted_n"], "drafted": t.get("draft_n"), "accepted": t.get("draft_n_accepted"),
                 "text": (m.get("reasoning_content") or "") + (m.get("content") or "")})
open("/home/user/work/runs/agent.jsonl", "a").write(json.dumps({"time": time.strftime("%H:%M"), "label": label, "rows": rows}) + "\n")
print(label.ljust(40), " | ".join(f"{r['context']}: {r['answer']} ({r['accepted']}/{r['drafted']}) read {r['read']}" for r in rows))
