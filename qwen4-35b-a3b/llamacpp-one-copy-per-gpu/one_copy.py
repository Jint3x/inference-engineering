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
from llamacpp import MTP, GpuWatch, Server, fetch, log

NO_CACHE = {"cache_prompt": False}
# name: extra server arguments. The context is short because the model nearly fills the card.
SETTINGS = {
    "plain": ["-c", "8192", "-np", "1"],
    "mtp2": ["-c", "8192", "-np", "1", *MTP, "2"],
    "np4": ["-c", "8192", "-np", "4"],
}


def measure(name, server, long_text):
    if name == "np4":
        return {"parallel": parallel(server.base, (1, 4), 256, NO_CACHE)}
    return {"prefill": prefill(server.base, long_text, (512, 4096), 3, NO_CACHE),
            "decode": decode(server.base, 256, 1, NO_CACHE)}


def run(name, arguments, quant, long_text):
    servers = [Server(f"one-copy-{name}-gpu{gpu}", quant, arguments, {"CUDA_VISIBLE_DEVICES": str(gpu)}, 8080 + gpu)
               for gpu in (0, 1)]
    try:
        with servers[0], servers[1]:
            for server in servers:
                request(server.base, "Say hello.", 16, NO_CACHE)
            with GpuWatch() as watch:
                alone = measure(name, servers[0], long_text)
                with concurrent.futures.ThreadPoolExecutor(2) as pool:
                    together = list(pool.map(lambda server: measure(name, server, long_text), servers))
        return {"alone": alone, "together": together, "gpus": watch.summary()}
    except Exception:  # not fitting in memory is a result too
        return {"error": traceback.format_exc(limit=2), "log_tail": servers[0].tail()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quant", default="IQ3_XXS")
    args = parser.parse_args()

    fetch(args.quant)
    results = {"quant": args.quant, "settings": {}}
    long_text = fetch_long_text()
    for name, arguments in SETTINGS.items():
        entry = {"arguments": arguments} | run(name, arguments, args.quant, long_text)
        results["settings"][name] = entry
        log(f"one copy per GPU, {name}: {entry.get('error') or entry['gpus']}")
        Path("one_copy.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
