"""Count how often llama.cpp replays a recorded CUDA graph instead of launching every small GPU step itself.

Replaying is what keeps the CPU from slowing down decode. Writes graph_check.json to the current folder.
"""

import collections
import json
import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "tools"))

from bench_client import DECODE_PROMPTS, request
from llamacpp import Server, fetch, log

DEBUG = {"GGML_CUDA_GRAPH_DEBUG": "1"}
SPLITS = {"layer": "layer", "tensor": "tensor", "one GPU": "none"}


def main(quant="IQ3_XXS", tokens=128):
    fetch(quant)
    results = {}
    for name, split in SPLITS.items():
        server = Server(f"graph-{split}", quant, ["-sm", split, "-c", "8192", "-np", "1", "-lv", "5"], DEBUG)
        with server:
            reply = request(server.base, DECODE_PROMPTS["code"], tokens, {"cache_prompt": False})
        lines = [line for line in server.log_path.read_text(errors="replace").splitlines() if "cuda graph" in line.lower()]
        kinds = collections.Counter(re.sub(r"\d+", "N", line.split(" D ")[-1])[-90:] for line in lines)
        results[name] = {"decode_tok_s": reply["decode_tok_s"], "messages": dict(kinds.most_common(12))}
        log(f"{name}: {results[name]}")
        Path("graph_check.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
