"""Longest recorded agent conversations of MiniCPM5 as word files, cut to one length: cl/NAME.bin and NAME.mask (1 = written by the model). Usage: talks.py TRACES LENGTH HOWMANY, with TRACES = a folder of recorded agent runs (*/*.requests.json)"""
import glob, json, sys, pathlib
import numpy as np
sys.path.insert(0, "eng")
from server import Chat
traces, length, many = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
chat = Chat('small'); found = {}
for f in sorted(glob.glob(traces + '/*/*.requests.json')):
    body = json.load(open(f))['last']; tok, _ = chat.prompt(body); name = f.split('/')[-1].split('.')[0]
    found[name] = tok
start, assistant = 130072, chat.tokenizer.encode('assistant', add_special_tokens=False).ids[0]
def written(tok):
    m, on = [0] * len(tok), False
    for i, t in enumerate(tok):
        if t == start: on = tok[i + 1:i + 2] == [assistant]
        m[i] = int(on and t != start)
        if t == 130073: on = False
    return m
seen = set()
for name, tok in sorted(found.items(), key=lambda x: -len(x[1])):
    m = written(tok); print(name, len(tok), 'written by the model', sum(m), 'in the cut', sum(m[:length]))
    topic = name.split('_')[0].split('-')[0]
    if len(tok) >= length and topic not in seen and len(seen) < many:
        seen.add(topic); k = len(seen); np.array(tok[:length], np.int32).tofile(f'cl/talk{k}.bin'); np.array(m[:length], np.int32).tofile(f'cl/talk{k}.mask'); print('   -> talk', k)
