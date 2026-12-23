"""Try ways of splitting Qwen4-35B-A3B over two T4s with llama.cpp, on short measurements.

Writes /kaggle/working/split_modes.json after every setting, so a crash keeps earlier results. Needs
bench/bench_client.py and tools/llamacpp.py beside it, and uses the output of the notebook
jint3x/qwen4-llamacpp-build when that is attached.
"""

import argparse
import json
import time
import traceback

from bench_client import decode, fetch_long_text, parallel, prefill, request
from llamacpp import COMMON, MTP, WORK, GpuWatch, Server, fetch, log, version

ONE_USER = ["-c", "40960", "-np", "1"]
EIGHT_USERS = ["-c", "40960", "-np", "8"]

# name: (extra server arguments, extra environment)
SETTINGS = {
    "layer": (["-sm", "layer", *ONE_USER], {}),
    "tensor": (["-sm", "tensor", *ONE_USER], {}),
    "tensor-p2p": (["-sm", "tensor", *ONE_USER], {"GGML_CUDA_P2P": "1"}),
    "tensor-mtp2": (["-sm", "tensor", *ONE_USER, *MTP, "2"], {}),
    "layer-mtp2": (["-sm", "layer", *ONE_USER, *MTP, "2"], {}),
    "tensor-ub2048": (["-sm", "tensor", *ONE_USER, "-b", "2048", "-ub", "2048"], {}),
    "layer-ub2048": (["-sm", "layer", *ONE_USER, "-b", "2048", "-ub", "2048"], {}),
    "tensor-np8": (["-sm", "tensor", *EIGHT_USERS], {}),
    "layer-np8": (["-sm", "layer", *EIGHT_USERS], {}),
    "tensor-mtp1": (["-sm", "tensor", *ONE_USER, *MTP, "1"], {}),
    "tensor-mtp3": (["-sm", "tensor", *ONE_USER, *MTP, "3"], {}),
}


def measure(base, name, long_text, quick):
    extra = {"cache_prompt": False}
    result = {}
    request(base, "Say hello.", 16, extra)  # the first request is slower: it sets up the GPU graphs
    with GpuWatch() as watch:
        if quick:
            result["prefill"] = prefill(base, long_text, (512,), 1, extra)
            result["decode"] = decode(base, 32, 1, extra)
        elif name.endswith("np8"):
            result["parallel"] = parallel(base, (1, 4, 8), 256, extra)
        else:
            result["prefill"] = prefill(base, long_text, (512, 4096), 3, extra)
            result["prefill"] |= prefill(base, long_text, (16384,), 1, extra)
            result["decode"] = decode(base, 256, 1, extra)
    return result | {"gpus": watch.summary()}


def summary(result):
    parts = [f"prefill {size}: {row['prefill_tok_s']}" for size, row in result.get("prefill", {}).items()]
    parts += [f"decode {kind}: {row['decode_tok_s']} (accepted {row['draft_acceptance']})"
              for kind, row in result.get("decode", {}).items()]
    parts += [f"parallel {count}: {row['total_tok_s']}" for count, row in result.get("parallel", {}).items()]
    return " | ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quant", default="Q4_K_S")
    parser.add_argument("--minutes", type=float, default=75, help="start no new setting after this long")
    parser.add_argument("--quick", action="store_true", help="tiny measurements, to test this script on a CPU")
    parser.add_argument("--only", nargs="*", help="settings to run, default all")
    args = parser.parse_args()

    begin = time.monotonic()
    build = fetch(args.quant)
    long_text = fetch_long_text()
    results = {"engine": build, "version": version(), "quant": args.quant, "common": COMMON, "settings": {}}
    for name in args.only or SETTINGS:
        if time.monotonic() - begin > args.minutes * 60:
            log(f"out of time, skipped {name} and later settings")
            break
        arguments, environment = SETTINGS[name]
        entry = {"arguments": arguments, "environment": environment}
        server = Server(name, args.quant, arguments, environment)
        try:
            with server:
                entry["load_seconds"] = server.load_seconds
                entry |= measure(server.base, name, long_text, args.quick)
            log(f"{name}: {summary(entry)} | {entry['gpus']}")
        except Exception:  # a setting that llama.cpp rejects is a result too
            entry["error"] = traceback.format_exc(limit=2)
            entry["log_tail"] = server.tail()
            log(f"{name} failed\n{entry['error']}\n{entry['log_tail']}")
        results["settings"][name] = entry
        (WORK / "split_modes.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
