"""Write the 4-bit GPTQ checkpoint's weights, turned back into numbers, over the BF16 GGUF's tensors (in place).

Only for judging the checkpoint's quality with llama-perplexity. Usage: gptq_into_gguf.py GPTQ.safetensors BF16.gguf
"""
import json, struct, sys
from multiprocessing import Pool
import numpy as np
from gguf import GGUFReader

ST, GG = sys.argv[1:3]
ORDER = [0, 2, 4, 6, 1, 3, 5, 7]          # AutoAWQ "gemm" layout: nibble i belongs to column ORDER[i]
with open(ST, "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(size))
data = np.memmap(ST, np.uint8, "r", offset=8 + size)
place = {t.name: (int(t.data_offset), int(t.n_bytes)) for t in GGUFReader(GG).tensors}


def raw(name):
    a, b = head[name]["data_offsets"]
    kind = {"I32": np.uint32, "BF16": np.uint16, "F32": np.float32}[head[name]["dtype"]]
    return np.frombuffer(data[a:b], kind).reshape(head[name]["shape"])


def nibbles(x):
    out = np.empty((x.shape[0], x.shape[1], 8), np.uint8)
    for i, col in enumerate(ORDER):
        out[:, :, col] = (x >> (4 * i)) & 15
    return out.reshape(x.shape[0], -1)


def weight(name):
    q, zero = nibbles(raw(name + ".qweight")), nibbles(raw(name + ".qzeros"))
    scale = (raw(name + ".scales").astype(np.uint32) << 16).view(np.float32)
    group = q.shape[0] // zero.shape[0]
    w = (q.reshape(zero.shape[0], group, -1).astype(np.float32) - zero[:, None]) * scale[:, None]
    return w.reshape(q.shape).T.copy()


def store(target, w, part=0):
    offset, _ = place[target]
    bits = w.view(np.uint32)
    half = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    old = np.memmap(GG, np.uint16, "r+", offset=offset + part * half.nbytes, shape=half.shape)
    before = (old[:64].astype(np.uint32) << 16).view(np.float32)
    error = float(np.linalg.norm(before - w[:64]) / np.linalg.norm(before))
    old[:] = half
    return error


def layer(i):
    p, g, errors = f"model.layers.{i}.", f"blk.{i}.", {}
    both = weight(p + "self_attn.q_proj").reshape(32, 256, -1)
    errors["q"] = store(g + "attn_q.weight", both[:, :128].reshape(4096, -1).copy())
    errors["gate"] = store(g + "attn_gate.weight", both[:, 128:].reshape(4096, -1).copy())
    for a, b in (("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
        errors[a] = store(g + b + ".weight", weight(p + "self_attn." + a))
    for part in ("gate", "up", "down"):
        if i == 0:
            errors[part] = store(f"{g}ffn_{part}.weight", weight(f"{p}mlp.{part}_proj"))
            continue
        errors[part + "_shexp"] = store(f"{g}ffn_{part}_shexp.weight", weight(f"{p}mlp.shared_experts.{part}_proj"))
        each = [store(f"{g}ffn_{part}_exps.weight", weight(f"{p}mlp.experts.{e}.{part}_proj"), e) for e in range(160)]
        errors[part + "_exps"] = float(np.mean(each))
    return i, {k: round(v, 3) for k, v in errors.items()}


with Pool(4) as pool:
    for i, errors in pool.imap_unordered(layer, range(28)):
        print(i, errors, flush=True)
