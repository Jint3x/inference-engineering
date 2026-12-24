"""Two agents take turns at the server. Prints the time to the first word and how much of the prompt was still stored."""
import json, sys, time, urllib.request, pathlib
port, src = sys.argv[1], pathlib.Path(sys.argv[2]).read_text()
def ask(messages, n=24):
    body = {"messages": messages, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}; t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})))
    return r["choices"][0]["message"]["content"], r["usage"], time.time() - t
talks = [[{"role": "user", "content": f"Here is a file.\n{src[i * 9000:(i + 1) * 9000 + 4000]}\nWhat does it do? One sentence."}] for i in range(2)]
answers = {}
for turn in range(3):
    for k, talk in enumerate(talks):
        text, usage, s = ask(talk); print(f"turn {turn} agent {k}: {s:.1f} s, {json.dumps(usage)}", flush=True); answers[turn, k] = text
        talk += [{"role": "assistant", "content": text}, {"role": "user", "content": "Name one function in it."}]
# the same conversations again, one after the other: are the answers the same?
for k, talk in enumerate(talks):
    again = [ask(talk[:2 * t + 1])[0] for t in range(3)]; print("agent", k, "same answers:", [again[t] == answers[t, k] for t in range(3)])
