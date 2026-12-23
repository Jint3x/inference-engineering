"""Gives the DSpark drafter a smaller vocabulary and its own output layer: small_vocab_drafter.py DRAFTER TARGET COUNTS.npy SIZE OUT

COUNTS.npy holds a score per token id. The new file keeps all control tokens, all ids below 16,384 and the best of the rest.
"""
import sys
import numpy as np
sys.path.insert(0, "../llama.cpp/gguf-py")
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter, GGUFValueType

drafter, target, counts, size, out = sys.argv[1:6]
draft, big = GGUFReader(drafter), GGUFReader(target)
score = np.load(counts).copy()
kinds = draft.fields["tokenizer.ggml.token_type"]
control = np.array([int(kinds.parts[i][0]) != 1 for i in kinds.data])
score[:16384] += 1
score[control & (np.arange(len(score)) < len(score))] += 1
keep = np.sort(np.argsort(-score, kind="stable")[: int(size)])
print("control tokens:", control.sum(), "kept ids below 16384:", (keep < 16384).sum())

writer = GGUFWriter(out, "dflash")
for name, field in draft.fields.items():
    if name.startswith("GGUF.") or name == "general.architecture":
        continue
    kind = field.types[0]
    writer.add_key_value(name, field.contents(), kind, field.types[-1] if kind == GGUFValueType.ARRAY else None)

def rows(tensor):
    return tensor.data.reshape(int(tensor.shape[1]), -1)     # raw bytes per row

tensors = {t.name: t for t in draft.tensors}
head = next(t for t in big.tensors if t.name == "output.weight")
for name, t in tensors.items():
    data = rows(t)[keep] if name == "markov_w2.weight" else t.data
    writer.add_tensor(name, np.ascontiguousarray(data), raw_dtype=t.tensor_type)
writer.add_tensor("output.weight", np.ascontiguousarray(rows(head)[keep]), raw_dtype=head.tensor_type)
writer.add_tensor("d2t", keep.astype(np.int64))
writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
