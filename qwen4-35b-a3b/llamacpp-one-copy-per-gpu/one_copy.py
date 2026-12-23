"""Run a full copy of Qwen4-35B-A3B on each T4, so that nothing crosses between the GPUs.

Measures one copy alone, then both copies at the same time. Writes one_copy.json to the current folder.
Uses bench/bench_client.py and tools/llamacpp.py.
"""

import argparse
import concurrent.futures
import json
import sys
import traceback
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "tools"))

from bench_client import decode, fetch_long_text, parallel, prefill, request
from llamacpp import LARGE_BATCH, MTP, SURE, GpuWatch, Server, fetch, log, summary

NO_CACHE = {"cache_prompt": False}
# name: number of requests at once, extra server arguments. The context is short because the model nearly fills the card.
SETTINGS = {
    "plain": (1, []),
    "mtp2": (1, [*MTP, "2"]),
    "np4": (4, []),
    # Second round.
    "ub2048": (1, LARGE_BATCH),
    "mtp1": (1, [*MTP, "1"]),
    "mtp3": (1, [*MTP, "3"]),
    "mtp4-sure": (1, [*MTP, "4", *SURE]),
    "np8": (8, []),
    "np4-mtp1": (4, [*MTP, "1"]),
}


def measure(users, server, long_text):
    if users > 1:
        return {"parallel": parallel(server.base, (1, users), 256, NO_CACHE)}
    return {"prefill": prefill(server.base, long_text, (512, 4096), 3, NO_CACHE),
            "decode": decode(server.base, 256, 1, NO_CACHE)}


def run(name, quant, long_text):
    users, extra = SETTINGS[name]
    arguments = ["-c", "8192", "-np", str(users), *extra]
    servers = [Server(f"one-copy-{name}-gpu{gpu}", quant, arguments, {"CUDA_VISIBLE_DEVICES": str(gpu)}, 8080 + gpu)
               for gpu in (0, 1)]
    try:
        with servers[0], servers[1]:
            for server in servers:
                request(server.base, "Say hello.", 16, NO_CACHE)
            with GpuWatch() as watch:
                alone = measure(users, servers[0], long_text)
                with concurrent.futures.ThreadPoolExecutor(2) as pool:
                    together = list(pool.map(lambda server: measure(users, server, long_text), servers))
        return {"arguments": arguments, "alone": alone, "together": together, "gpus": watch.summary()}
    except Exception:  # not fitting in memory is a result too
        return {"arguments": arguments, "error": traceback.format_exc(limit=2), "log_tail": servers[0].tail()}


def show(name, entry):
    if "error" in entry:
        log(f"{name} failed\n{entry['error']}\n{entry['log_tail']}")
        return
    log(f"{name}, one copy alone: {summary(entry['alone'])}")
    for gpu, result in enumerate(entry["together"]):
        log(f"{name}, both busy, GPU {gpu}: {summary(result)}")
    log(f"{name}: {entry['gpus']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("only", nargs="*", help="settings to run, default all")
    parser.add_argument("--quant", default="IQ3_XXS")
    parser.add_argument("--show", type=Path, help="only print the results in this one_copy.json")
    args = parser.parse_args()
    if args.show:
        for name, entry in json.loads(args.show.read_text())["settings"].items():
            show(name, entry)
        return

    fetch(args.quant)
    results = {"quant": args.quant, "settings": {}}
    long_text = fetch_long_text()
    for name in args.only or SETTINGS:
        results["settings"][name] = run(name, args.quant, long_text)
        show(name, results["settings"][name])
        Path("one_copy.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
