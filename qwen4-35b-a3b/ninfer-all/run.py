"""Compare NInfer-all setups on two T4 cards: layer split, tensor parallelism, drafting, one copy a card.

    python run.py [setup ...] [--repeats N] ["--extra=ENGINE OPTIONS"]      no setup names = all of them
"""

import argparse
import glob
import shlex
import threading

from bench_client import decode, fetch_long_text, parallel, prefill
from server_runs import MODELS, fetch, measure, say, shell

ENGINE = "/tmp/eng"  # The bundle has this path built in.
LIBRARIES = f"{ENGINE}/deb13/usr/lib/x86_64-linux-gnu"
FILES = {
    "table": ("WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all", "Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer"),
    "q4": ("WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-NInfer-all", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-ninfer-v3.ninfer"),
    "iq3": (None, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-ninfer-v3.ninfer"),  # Made by convert_gguf.py.
    "iq2": ("WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-all", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-ninfer-v3.ninfer"),
}
SPLIT = ["--devices", "0,1"]
TENSOR = [*SPLIT, "--tensor-parallel"]
COPIES = ["--copies", "0;1"]
SHORT = ["--max-context", "8192"]
NONE = ["--spec", "none"]
MTP = ["--spec", "mtp", "--draft-tokens", "3", "--draft-min-p", "0.5"]
DFLASH = ["--spec", "dflash2", "--draft-tokens", "6", "--draft-min-p", "0.6"]
LONG = ["--max-context", "40960"]
MANY = ["--max-context", "8192", "--max-concurrency", "8"]

parser = argparse.ArgumentParser()
parser.add_argument("setups", nargs="*")
parser.add_argument("--repeats", type=int, default=1)
parser.add_argument("--extra", default="", help="engine options added to every setup")
options = parser.parse_args()
long_text = fetch_long_text()


def full(base):
    return {"prefill": prefill(base, long_text, [512, 4096, 16384, 32768], options.repeats),
            "decode": decode(base, 512, options.repeats)}


def drafting(base):
    return {"prefill": prefill(base, long_text, [4096], options.repeats),
            "decode": decode(base, 512, options.repeats)}


def many(base):
    return {"parallel": parallel(base, [1, 4, 8], 384)}


# The most important comparisons come first, in case the session ends early.
SETUPS = {
    "tensor-none": ("q4", TENSOR + LONG + NONE, full),
    "layers-none": ("q4", SPLIT + LONG + NONE, full),
    "tensor-mtp3": ("q4", TENSOR + LONG + MTP, drafting),
    "layers-mtp3": ("q4", SPLIT + LONG + MTP, drafting),
    "tensor-dflash6": ("q4", TENSOR + LONG + DFLASH, drafting),
    "layers-dflash6": ("q4", SPLIT + LONG + DFLASH, drafting),
    "tensor-parallel": ("q4", TENSOR + MANY + NONE, many),
    "layers-parallel": ("q4", SPLIT + MANY + NONE, many),
    "copies-iq3-none": ("iq3", COPIES + SHORT + NONE, drafting),
    "copies-iq3-mtp3": ("iq3", COPIES + SHORT + MTP, drafting),
    "copies-iq3-parallel": ("iq3", COPIES + SHORT + ["--max-concurrency", "4"] + NONE, many),
    "copies-iq2-mtp3": ("iq2", COPIES + SHORT + MTP, drafting),
    "copies-iq2-parallel": ("iq2", COPIES + SHORT + ["--max-concurrency", "4"] + NONE, many),
}


def path(key):
    repo, name = FILES[key]
    attached = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return attached[0] if attached and not repo else f"{MODELS}/{name}"


names = options.setups or list(SETUPS)
shell("which zstd || (apt-get update -qq; apt-get install -y -qq zstd) 2>&1 | tail -1")
shell(f"test -d {ENGINE}/ninfer || zstd -dc $(find /kaggle/input -name eng.tar.zst) | tar x -C /tmp; ls {ENGINE}/ninfer")
needed = [key for key in ["table", *dict.fromkeys(SETUPS[name][0] for name in names)] if FILES[key][0]]
downloads = {key: threading.Thread(target=fetch, args=FILES[key]) for key in needed}
for key in needed:
    downloads[key].start()
downloads["table"].join()
for name in names:
    model, arguments, work = SETUPS[name]
    if model in downloads:
        downloads[model].join()
    command = [f"{ENGINE}/ninfer/ninfer-serve", path(model), "--ngram-table", path("table"),
               "--kv-dtype", "int8", "--no-prefix-reuse", "--port", "8080", "--model-id", "m",
               "--log-level", "debug", *arguments, *shlex.split(options.extra)]
    measure(name, command, work, env={"LD_LIBRARY_PATH": LIBRARIES})
for name in names:
    shell(f"grep -iE 'transport|exchange|split|stage|peer|n-gram|drafts' log-{name}.txt | cut -c1-300 | head -12")
say("finished")
