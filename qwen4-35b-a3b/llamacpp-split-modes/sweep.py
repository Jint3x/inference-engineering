"""Try ways of splitting Qwen4-35B-A3B over two T4s with llama.cpp, on short measurements.

Writes split_modes.json to the current folder after every setting, so a crash keeps earlier results. Uses
bench/bench_client.py, tools/llamacpp.py and the output of the notebook jint3x/qwen4-llamacpp-build.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "tools"))

from bench_client import decode, fetch_long_text, parallel, prefill, request
from llamacpp import COMMON, DFLASH2, MTP, TABLES, GpuWatch, Server, fetch, log, table_to_memory

LARGE_BATCH = ["-b", "2048", "-ub", "2048"]
SURE = ["--spec-draft-p-min", "0.6"]  # stop drafting at the first token the drafter is less sure of


def setting(split, *arguments, users=1, build="ours", **environment):
    return {"arguments": ["-sm", split, "-c", "40960", "-np", str(users), *arguments],
            "users": users, "build": build, "environment": environment}


SETTINGS = {
    "layer": setting("layer"),
    "tensor": setting("tensor"),
    "tensor-no-nccl": setting("tensor", build="official"),
    "tensor-no-nccl-p2p": setting("tensor", build="official", GGML_CUDA_P2P="1"),
    "layer-mtp2": setting("layer", *MTP, "2"),
    "tensor-mtp2": setting("tensor", *MTP, "2"),
    "layer-dflash7": setting("layer", *DFLASH2, "7"),
    "tensor-dflash7": setting("tensor", *DFLASH2, "7"),
    "layer-ub2048": setting("layer", *LARGE_BATCH),
    "tensor-ub2048": setting("tensor", *LARGE_BATCH),
    "layer-8-users": setting("layer", users=8),
    "tensor-8-users": setting("tensor", users=8),
    "layer-mtp1": setting("layer", *MTP, "1"),
    "layer-mtp3": setting("layer", *MTP, "3"),
    # Second round: combine what helped, and draft only while the drafter is sure.
    "layer-gpu-sampling": setting("layer", "-bs"),
    "tensor-gpu-sampling": setting("tensor", "-bs"),
    "layer-ub2048-mtp2": setting("layer", *LARGE_BATCH, *MTP, "2"),
    "tensor-ub2048-mtp2": setting("tensor", *LARGE_BATCH, *MTP, "2"),
    "layer-ub2048-mtp4-sure": setting("layer", *LARGE_BATCH, *MTP, "4", *SURE),
    "tensor-ub2048-mtp4-sure": setting("tensor", *LARGE_BATCH, *MTP, "4", *SURE),
    "layer-dflash7-sure": setting("layer", *DFLASH2, "7", *SURE),
}
ROUND_1 = list(SETTINGS)[:14]


def measure(base, name, users, long_text, size):
    extra = {"cache_prompt": False}
    result = {}
    request(base, "Say hello.", 16, extra)  # the first request is slower: it sets up the GPU graphs
    with GpuWatch() as watch:
        if size == "quick":
            result["prefill"] = prefill(base, long_text, (512,), 1, extra)
            result["decode"] = decode(base, 32, 1, extra)
        elif users > 1:
            result["parallel"] = parallel(base, (1, 4, users), 512 if size == "full" else 256, extra)
        elif size == "full":
            result["prefill"] = prefill(base, long_text, (512, 4096, 16384, 32768), 3, extra)
            log(f"{name}: {summary(result)}")
            result["decode"] = decode(base, 512, 3, extra)
        else:
            result["prefill"] = prefill(base, long_text, (512, 4096), 3, extra)
            result["prefill"] |= prefill(base, long_text, (16384,), 1, extra)
            log(f"{name}: {summary(result)}")
            result["decode"] = decode(base, 256, 1, extra)
    return result | {"gpus": watch.summary()}


def summary(result):
    parts = [f"prefill {size}: {row['prefill_tok_s']}" for size, row in result.get("prefill", {}).items()]
    parts += [f"decode {kind}: {row['decode_tok_s']} (accepted {row['draft_acceptance']})"
              for kind, row in result.get("decode", {}).items()]
    parts += [f"parallel {count}: {row['total_tok_s']}" for count, row in result.get("parallel", {}).items()]
    return " | ".join(parts)


def run(name, args, long_text):
    chosen = SETTINGS[name]
    entry = dict(chosen)
    server = Server(name, args.quant, chosen["arguments"], chosen["environment"], build=args.build or chosen["build"])
    try:
        with server:
            entry["load_seconds"] = server.load_seconds
            log(f"{name}: server ready after {server.load_seconds} s")
            if args.table != "IQ4_NL":
                entry["table_seconds"] = table_to_memory(args.table)
            entry |= measure(server.base, name, chosen["users"], long_text, args.size)
        log(f"{name}: {summary(entry)} | {entry['gpus']}")
    except Exception:  # a setting that llama.cpp rejects is a result too
        entry["error"] = traceback.format_exc(limit=2)
        entry["log_tail"] = server.tail()
        log(f"{name} failed\n{entry['error']}\n{entry['log_tail']}")
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("only", nargs="*", help="settings to run, default the first round")
    parser.add_argument("--quant", default="Q4_K_S")
    parser.add_argument("--table", choices=TABLES, default="IQ4_NL")
    parser.add_argument("--build", choices=("ours", "official"), help="use this llama.cpp build for every setting")
    parser.add_argument("--minutes", type=float, default=75, help="start no new setting after this long")
    parser.add_argument("--size", choices=("quick", "short", "full"), default="short",
                        help="quick: tiny, to test this script on a CPU. full: longer prompts, 3 repeats")
    args = parser.parse_args()

    begin = time.monotonic()
    fetch(args.quant, args.table)
    long_text = fetch_long_text()
    results = {"quant": args.quant, "table": args.table, "common": COMMON, "settings": {}}
    for name in args.only or ROUND_1:
        if time.monotonic() - begin > args.minutes * 60:
            log(f"out of time, skipped {name} and later settings")
            break
        results["settings"][name] = run(name, args, long_text)
        Path("split_modes.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
