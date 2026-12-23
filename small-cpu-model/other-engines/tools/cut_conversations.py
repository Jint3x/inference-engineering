"""Cuts recorded coding-agent conversations right before a longer answer, one conversation per range of context length."""
import json, pyarrow.parquet as pq
from tokenizers import Tokenizer
tok=Tokenizer.from_file('tokenizer.json'); n=lambda t: len(tok.encode(t,add_special_tokens=False).ids)
f=pq.ParquetFile('agent.parquet'); out={}; want=[(1500,3000),(3000,4500),(4500,6000),(6000,8000)]; seen=[]
for r in f.read_row_group(3).to_pylist():
    m=json.loads(r['messages']) if isinstance(r['messages'],str) else r['messages']
    ms=[]; size=0
    for x in m:
        c=x.get('content') or ''
        if isinstance(c,list): c='\n'.join(p.get('text','') for p in c)
        role=x['role'] if x['role'] in('system','user','assistant') else 'user'
        k=n(c)
        if role=='assistant' and k>250:
            seen.append((size,k))
            w=next((w for w in want if w[0]<=size<w[1] and w not in out),None)
            if w: out[w]={'tokens':size,'next':k,'messages':ms}; break
        size+=k
        if size>8000: break
        if ms and ms[-1]['role']==role: ms[-1]['content']+='\n'+c
        else: ms.append({'role':role,'content':c})
    if len(out)==len(want): break
out=[out[w] for w in want if w in out]
json.dump(out,open('/home/user/work/runs/agent-prompts.json','w')); print([(o['tokens'],o['next'],len(o['messages'])) for o in out], seen[:12])
