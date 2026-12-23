"""Which tokens does a model like this write most? Counts tokens of assistant answers in three kinds of text, and how many of the
tokens of unseen answers a short list covers, alone and together with the tokens already in the conversation."""
import json, sys
import numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer
tok = Tokenizer.from_file("tokenizer.json"); V = 130560
def conversations(name, limit):
    size = 0
    for batch in pq.ParquetFile(name + ".parquet").iter_batches(batch_size=200):
        for r in batch.to_pylist():
            m = r["conversations"] if name == "think" else r["messages"]
            m = json.loads(m) if isinstance(m, str) else m
            turns = []
            for x in m:
                role, text = x.get("from") or x.get("role"), x.get("value") or x.get("content") or ""
                if not isinstance(text, str): text = json.dumps(text)
                turns.append((role in ("assistant", "gpt"), text)); size += len(text) if turns[-1][0] else 0
            yield turns
            if size > limit: return
counts = {}; held = {}
for name in ("think", "agent", "chat"):
    c = np.zeros(V); test = []
    for i, turns in enumerate(conversations(name, 25_000_000)):
        ids = [e.ids for e in tok.encode_batch([t for _, t in turns], add_special_tokens=False)]
        if i % 20 == 0 and len(test) < 60: test.append([(a, x) for (a, _), x in zip(turns, ids)]); continue
        for (a, _), x in zip(turns, ids):
            if a: np.add.at(c, x, 1)
    counts[name] = c / c.sum(); held[name] = test; print(name, int(c.sum()), "tokens, used", int((c > 0).sum()), "different ones", flush=True)
score = sum(counts.values()); order = np.argsort(-score, kind="stable"); np.save("order.npy", order)
for n in (4096, 8192, 16384, 24576, 32768, 49152):
    short = np.zeros(V, bool); short[order[:n]] = True; out = []
    for name, test in held.items():
        all_ = hit = ctx = extra = 0
        for turns in test:
            seen = short.copy()
            for a, x in turns:
                if a:
                    for t in x:
                        all_ += 1; hit += short[t]; ctx += seen[t]; seen[t] = True
                else: seen[x] = True
            extra = max(extra, int(seen.sum()) - n)
        out.append(f"{name} {hit/all_:.4f} / {ctx/all_:.4f} (+{extra})")
    print(n, "alone / with context:", "  ".join(out), flush=True)
