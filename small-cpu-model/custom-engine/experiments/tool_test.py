import json, sys, time, urllib.request
U=sys.argv[1]
def post(b):
    r=urllib.request.Request(U+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}); return urllib.request.urlopen(r,timeout=300)
T=[{"type":"function","function":{"name":"search_files","description":"Search several folders for a word","parameters":{"type":"object","properties":{"folders":{"type":"array","items":{"type":"string"}},"word":{"type":"string"},"limit":{"type":"integer"}},"required":["folders","word"]}}}]
m=[{"role":"user","content":"Search the folders src and tests for the word TODO, at most 5 hits."}]
def stream(m):
    calls=[]; text=""; think=""; t=time.time(); end=None
    for line in post({"messages":m,"tools":T,"stream":True,"temperature":0,"max_tokens":300,"stream_options":{"include_usage":True}}):
        line=line.decode().strip()
        if not line.startswith("data: ") or line=="data: [DONE]": continue
        d=json.loads(line[6:])
        if d.get("usage"): print("usage",d["usage"]); continue
        c=d["choices"][0]; x=c["delta"]; text+=x.get("content") or ""; think+=x.get("reasoning_content") or ""; calls+=x.get("tool_calls") or []; end=c["finish_reason"] or end
        if d.get("timings"): print(d["timings"])
    print(repr(think[:200]),repr(text),calls,end); return text,think,calls
text,think,calls=stream(m)
if calls:
    c=dict(calls[0]); c.pop("index"); m+=[{"role":"assistant","content":text,"reasoning_content":think.strip("\n"),"tool_calls":[c]},{"role":"tool","tool_call_id":c["id"],"content":"src/a.py:12: # TODO remove\ntests/b.py:3: # TODO more cases"}]; stream(m)
# stop early
r=post({"messages":[{"role":"user","content":"Count from 1 to 500."}],"stream":True}); [r.readline() for _ in range(20)]; r.close(); t=time.time()
print(json.load(post({"messages":[{"role":"user","content":"Say yes."}],"max_tokens":3,"temperature":0}))["choices"][0]["message"], "after a stopped answer: %.1f s"%(time.time()-t))
try: post({"messages":[{"role":"user","content":"x "*9000}]})
except Exception as e: print(e.code, e.read())
