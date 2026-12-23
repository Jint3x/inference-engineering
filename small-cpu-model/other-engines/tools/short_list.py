"""Add a short list of frequent tokens to the DSpark drafter: short_list.py DRAFTER.gguf TARGET.gguf ORDER.npy TOKENIZER.json N OUT.gguf
ORDER.npy holds token ids, most frequent first (count_tokens.py). The rows of the target's output layer for these tokens go into the
drafter's file, so that a draft scores N tokens and not the whole vocabulary."""
import json, sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType as Q
from gguf.quants import dequantize
drafter, target, order, tokenizer, n, out = sys.argv[1:]; n = int(n)
order = np.load(order)
special = [t["id"] for t in json.load(open(tokenizer))["added_tokens"]]
special = [t for t in special if t < len(order)][:2048]
ids = np.array(list(dict.fromkeys(special + order.tolist()))[:n], dtype=np.int32)
r = GGUFReader(drafter); w = GGUFWriter(out, "dflash")
for f in r.fields.values():
    if f.name.startswith("GGUF.") or f.name == "general.architecture": continue
    kind = f.types[0]
    w.add_key_value(f.name, f.contents(), kind, f.types[-1] if kind == GGUFValueType.ARRAY else None)
def floats(t): return dequantize(t.data, t.tensor_type).astype(np.float32)
output = next(t for t in GGUFReader(target).tensors if t.name == "output.weight")
row = output.data.shape[-1]
short = dequantize(np.ascontiguousarray(output.data.reshape(-1, row)[ids]), output.tensor_type).astype(np.float32)
for t in r.tensors: w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
w.add_tensor("output_short.weight", short.astype(np.float16))
w.add_tensor("markov_w2_short.weight", floats(next(t for t in r.tensors if t.name == "markov_w2.weight"))[ids].astype(np.float16))
w.add_tensor("output_short.ids", ids.reshape(-1, 1))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(len(special), "special tokens and", n - len(special), "frequent ones;", short.shape)
