"""Answer speed as the conversation grows: long.py PORT LABEL [new tokens] [lengths in characters]. The text is code from ik_llama.cpp, asked about at growing lengths."""
import json, sys, time, urllib.request
port, label = sys.argv[1:3]; new = int(sys.argv[3]) if len(sys.argv) > 3 else 64
text = open("/home/user/src/ik_llama.cpp/examples/server/server.cpp").read()
rows = []
for chars in map(int, (sys.argv[4] if len(sys.argv) > 4 else '1500,7000,14000,28000,45000').split(',')):
    body = {"messages": [{"role": "user", "content": "Here is a source file:\n\n" + text[:chars] + "\n\nExplain what the last function shown does, step by step."}], "max_tokens": new,
            "temperature": 0, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    call = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(call, timeout=900)); t = r["timings"]
    rows.append({"context": r["usage"]["prompt_tokens"], "new_read": t["prompt_n"], "read": round(t["prompt_per_second"], 1), "answer": round(t["predicted_per_second"], 1), "drafted": t.get("draft_n"), "accepted": t.get("draft_n_accepted")})
open("/home/user/work/runs/long.jsonl", "a").write(json.dumps({"time": time.strftime("%H:%M"), "label": label, "rows": rows}) + "\n")
print(label.ljust(26), " | ".join(f"{r['context']}: {r['answer']}" + (f" ({r['accepted']}/{r['drafted']})" if r['drafted'] else "") + f" read {r['read']}" for r in rows))
