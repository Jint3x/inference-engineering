"""Copies the few original tensors the engine reads out of the 29 GB download, so that it can start without the rest.

small_weights.py HF_DIR DRAFTER.safetensors OUT_DIR
"""
import json
import re
import shutil
import struct
import sys
from pathlib import Path

MODEL = re.compile(r"layernorm\.weight$|mlp\.gate\.|^model\.norm\.weight$|^lm_head\.weight$|^model\.embed_tokens\.weight$")
DRAFTER = re.compile(r"norm\.weight$|_norm\.weight$|^confidence_head\.|^markov_head\.")


def copy_tensors(sources, wanted, target):
    """Writes every tensor whose name matches `wanted` to one new safetensors file."""
    found = []
    for path in sources:
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        found += [(name, path, 8 + size, t) for name, t in header.items() if name != "__metadata__" and wanted.search(name)]
    header, at = {}, 0
    for name, _, _, t in found:
        length = t["data_offsets"][1] - t["data_offsets"][0]
        header[name] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [at, at + length]}
        at += length
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(target, "wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        for _, path, base, t in found:
            with open(path, "rb") as f:
                f.seek(base + t["data_offsets"][0])
                out.write(f.read(t["data_offsets"][1] - t["data_offsets"][0]))
    print(f"{target}: {len(found)} tensors, {at / 1e6:.0f} MB")


if __name__ == "__main__":
    model, drafter, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    copy_tensors(sorted(model.glob("model-*.safetensors")), MODEL, out / "model-00000-of-00006.safetensors")
    copy_tensors([drafter], DRAFTER, out / "drafter.safetensors")
    for name in ("tokenizer.json", "chat_template.jinja"):
        shutil.copy(model / name, out / name)
