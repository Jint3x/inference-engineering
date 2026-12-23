"""Answers inside four recorded coding-agent conversations: agent.py PORT LABEL TOKENS [CONVERSATIONS]. Results go to agent.jsonl"""
import json, sys, time, urllib.request
port, label, new = sys.argv[1], sys.argv[2], int(sys.argv[3]); which = [int(c) for c in (sys.argv[4] if len(sys.argv) > 4 else "0123")]
talks = json.load(open("../../other-engines/agent-prompts.json")); rows = []
for i in which:
    body = {"messages": talks[i]["messages"], "max_tokens": new, "temperature": 0, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    call = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(call, timeout=900)); t, m = reply["timings"], reply["choices"][0]["message"]
    rows.append({"talk": i, "prompt": t["prompt_n"], "read": round(t["prompt_per_second"], 1), "answer": round(t["predicted_per_second"], 1), "tokens": t["predicted_n"], "drafted": t.get("draft_n") or 0, "accepted": t.get("draft_n_accepted") or 0,
                 "text": (m.get("reasoning_content") or "") + (m.get("content") or "") + json.dumps(m.get("tool_calls") or "")})
open("agent.jsonl", "a").write(json.dumps({"time": time.strftime("%H:%M"), "label": label, "rows": rows}) + "\n")
print(label.ljust(30), " ".join(f"{r['prompt']}: {r['answer']} ({r['accepted']}/{r['drafted']} in {r['tokens']})" for r in rows), "| read", " ".join(str(r["read"]) for r in rows), flush=True)
