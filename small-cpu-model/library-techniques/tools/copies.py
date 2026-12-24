"""How much of real agent answers can be copied from earlier text, for several ways of finding the place. The words that are not copied cost as with the drafter on agent requests (1.2 words per one-word pass)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.environ.get("ENGINE", "../../custom-engine/src"))
import sim, server
chat = server.Chat(os.environ["SMALL"]); RATE = 1.2
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../agent-check/results/container-avx512/")
def turns(messages):
    out = []; ms = json.loads(json.dumps(messages))
    for i, m in enumerate(ms):
        if m["role"] != "assistant": continue
        p, _ = chat.prompt({"messages": ms[:i]}); full = json.loads(json.dumps(ms[:i + 1]))
        for c in full[-1].get("tool_calls") or []: c["function"]["arguments"] = json.loads(c["function"]["arguments"] or "{}") if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]
        for q in full[:-1]:
            for c in q.get("tool_calls") or []: c["function"]["arguments"] = json.loads(c["function"]["arguments"] or "{}") if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]
        think = m.get("reasoning_content") or ""; body = m.get("content") or ""
        shown = chat.template.render(messages=full, tools=None, add_generation_prompt=False, enable_thinking=True, bos_token="", eos_token="<|im_end|>"); base = chat.template.render(messages=full[:-1], tools=None, add_generation_prompt=False, enable_thinking=True, bos_token="", eos_token="<|im_end|>")
        tail = shown[len(base):] if shown.startswith(base) else body
        if tail.startswith("<|im_start|>assistant\n"): tail = tail[22:]
        if think and think[:40] not in tail: tail = think + "\n</think>\n\n" + tail
        out.append((p, chat.tokenizer.encode(tail, add_special_tokens=False).ids, tail))
    return out
def replay(p, a, mode, old, most=24):
    L = sim.Look(mode, old); [L.push(t) for t in p]; i = 0; time = 0.; got = 0; bad = 0
    while i < len(a):
        L.push(a[i]); n = len(p) + i; was = L.len; c = L.guess(most); m, rate = sim.pick([L.sure()] * len(c), n, 0); k = 0
        if m > 0 and rate * sim.shape(1, n) > 1.5:
            while k < m and i + 1 + k < len(a) and c[k] == a[i + 1 + k]: k += 1
            L.seen(was, m, k); time += sim.shape(m + 1, n); got += k; bad += k < m
            for t in a[i + 1:i + 1 + k]: L.push(t)
        else: time += sim.shape(1, n) / RATE
        i += k + 1
    return time, got, bad
if __name__ == "__main__":
    files = {"pass 1": "pass1/minicpm5-15b-a2.5b-fast-transcripts.jsonl", "pass 2": "pass2/minicpm5-fast-pass2-transcripts.jsonl"}
    talks = {n: [(json.loads(l)["task"], turns(json.loads(l)["messages"])) for l in open(T + f)] for n, f in files.items()}
    print(repr(talks["pass 1"][7][1][1][2][-500:]))
    base = None
    def total(title, mode="last", most=24, old=lambda n, i: []):
        s = np.zeros(3); w = 0; plain = 0
        for n, ts in talks.items():
            for i, (task, tt) in enumerate(ts):
                before = old(n, i)
                for p, a, _ in tt: s += replay(p, a, mode, before, most); w += len(a); plain += sum(sim.shape(1, len(p) + j) for j in range(len(a))) / RATE
        print(f"{title:44} {plain / s[0]:.3f}x against the drafter alone, {100 * s[1] / w:.1f}% of {w} words copied, {int(s[2])} copies cut short", flush=True)
    text = lambda t: [x for p, a, _ in t[1][-1:] for x in p + a]
    total("engine now (latest place)"); total("longest match", "longest"); total("up to 12 words", most=12); total("up to 64 words", most=64); total("longest match, up to 64", "longest", 64)
    total("the 3 conversations before it", old=lambda n, i: [x for t in talks[n][max(0, i - 3):i] for x in text(t)])
    total("the same, longest match", "longest", old=lambda n, i: [x for t in talks[n][max(0, i - 3):i] for x in text(t)])
    total("the same task solved before (pass 1 for 2)", "longest", old=lambda n, i: text(talks["pass 1"][i]) if n == "pass 2" else [])
