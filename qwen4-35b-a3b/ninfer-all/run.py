"""Compare NInfer-all setups on two T4 cards: layer split, tensor parallelism, drafting, one copy a card.

    python run.py [setup ...] [--repeats N] ["--extra=ENGINE OPTIONS"]
No setup names = all of them.
"""

import argparse
import glob
import os
import shlex
import shutil
import threading

from bench_client import decode, fetch_long_text, parallel, prefill
from server_runs import MODELS, fetch, measure, say, shell

ENGINE = "/tmp/eng"  # The bundle has this path built in.
LIBRARIES = f"{ENGINE}/deb13/usr/lib/x86_64-linux-gnu"
FILES = {
    "table": ("WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all", "Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer"),
    "q4": ("WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-NInfer-all", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-ninfer-v3.ninfer"),
    "iq3": (None, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-ninfer-v3.ninfer"),  # Made by convert_gguf.py.
    # Made by attach_dflash2.py. These files also hold the MTP layer.
    "iq3-d8": (None, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-DFlash2-q8_0-ninfer-v3.ninfer"),
    "iq3-d4": (None, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-DFlash2-q4_0-ninfer-v3.ninfer"),
    "iq2": ("WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-all", "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-ninfer-v3.ninfer"),
}
SHARED_TABLE = f"/dev/shm/{FILES['table'][1]}"
SPLIT = ["--devices", "0,1"]
TENSOR = [*SPLIT, "--tensor-parallel"]
COPIES = ["--copies", "0;1"]
SHORT = ["--max-context", "8192"]
NONE = ["--spec", "none"]
MTP = ["--spec", "mtp", "--draft-tokens", "3", "--draft-min-p", "0.5"]
DFLASH = ["--spec", "dflash2", "--draft-tokens", "6", "--draft-min-p", "0.6"]
ADAPTIVE = ["--spec", "mtp", "--draft-tokens", "6", "--draft-min-p", "0.5", "--adaptive-mtp"]
EAGER = ["--spec", "dflash2", "--draft-tokens", "7", "--draft-min-p", "0.4"]
CAREFUL = ["--spec", "dflash2", "--draft-tokens", "6", "--draft-min-p", "0.85"]
LONG = ["--max-context", "40960"]
MANY = ["--max-context", "8192", "--max-concurrency", "8"]
LANES = ["--max-context", "4096", "--max-concurrency", "16"]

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


def totals(base):
    return {"parallel": parallel(base, [1, 2, 8, 16], 384)}


# The most important comparisons come first, in case the session ends early.
SETUPS = {
    "tensor-none": ("q4", TENSOR + LONG + NONE, full),
    "layers-none": ("q4", SPLIT + LONG + NONE, full),
    "tensor-mtp3": ("q4", TENSOR + LONG + MTP, drafting),
    "layers-mtp3": ("q4", SPLIT + LONG + MTP, drafting),
    "tensor-dflash6": ("q4", TENSOR + LONG + DFLASH, drafting),
    "tensor-parallel": ("q4", TENSOR + MANY + NONE, many),
    "tensor-parallel-mtp3": ("q4", TENSOR + MANY + MTP, many),
    "layers-parallel": ("q4", SPLIT + MANY + NONE, many),
    "tensor-bf16": ("q4", TENSOR + LONG + NONE + ["--tensor-parallel-prompt-partials", "bf16"], full),
    "tensor-host": ("q4", TENSOR + LONG + NONE + ["--tensor-parallel-transport", "host"], full),
    "tensor-mtp-adaptive": ("q4", TENSOR + LONG + ADAPTIVE, drafting),
    "tensor-dflash-careful": ("q4", TENSOR + LONG + CAREFUL, drafting),
    "iq3-copies-none": ("iq3", COPIES + SHORT + NONE, drafting),
    "iq3-copies-mtp3": ("iq3", COPIES + SHORT + MTP, drafting),
    "iq3-copies-dflash6": ("iq3-d4", COPIES + SHORT + DFLASH, drafting),
    "iq3-copies-parallel": ("iq3", COPIES + NONE, totals),
    "iq3-copies-parallel-mtp3": ("iq3", COPIES + MTP, totals),
    "iq3-tensor-none": ("iq3-d8", TENSOR + LONG + NONE, full),
    "iq3-tensor-mtp3": ("iq3-d8", TENSOR + LONG + MTP, drafting),
    "iq3-tensor-dflash6": ("iq3-d8", TENSOR + LONG + DFLASH, drafting),
    "iq3-tensor-dflash7": ("iq3-d8", TENSOR + LONG + EAGER, drafting),
    "iq3-tensor-dflash-careful": ("iq3-d8", TENSOR + LONG + CAREFUL, drafting),
    "iq3-tensor-mtp-adaptive": ("iq3-d8", TENSOR + LONG + ADAPTIVE, drafting),
    "iq3-layers-none": ("iq3-d8", SPLIT + LONG + NONE, full),
    "iq3-layers-mtp3": ("iq3-d8", SPLIT + LONG + MTP, drafting),
    "iq3-tensor-parallel": ("iq3-d8", TENSOR + LANES + NONE, totals),
    "iq3-tensor-parallel-mtp3": ("iq3-d8", TENSOR + LANES + MTP, totals),
    "iq3-layers-parallel": ("iq3-d8", SPLIT + LANES + NONE, totals),
    "copies-iq2-mtp3": ("iq2", COPIES + SHORT + MTP, drafting),
    "copies-iq2-parallel": ("iq2", COPIES + SHORT + ["--max-concurrency", "4"] + NONE, many),
}


def get_table():
    """Put the n-gram table in shared memory if it fits, so that no server start has to read it again."""
    if os.path.exists(SHARED_TABLE):
        return
    local = fetch(*FILES["table"])
    if shutil.disk_usage("/dev/shm").free > os.path.getsize(local) + 2**30:
        shutil.copy(local, SHARED_TABLE + ".part")
        os.rename(SHARED_TABLE + ".part", SHARED_TABLE)
        os.remove(local)
        say("n-gram table is in shared memory")


def warmed(work):
    """Loading the model pushes the table out of the file cache, so read it again before measuring."""
    def run(base):
        shell(f"cat {path('table')} > /dev/null; free -g")
        return work(base)
    return run


def path(key):
    repo, name = FILES[key]
    if key == "table" and os.path.exists(SHARED_TABLE):
        return SHARED_TABLE
    attached = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    return attached[0] if attached and not repo else f"{MODELS}/{name}"


def memory_steps(name, arguments):
    """Ways to fit the setup, largest first. One IQ3 copy leaves only about 0.5 GiB of a T4 free."""
    if not name.startswith("iq3-copies"):
        return [arguments]
    host = ["--embedding-residency", "host"]
    if "parallel" in name:
        return [arguments + host + ["--max-context", "2048", "--prefill-chunk", "256", "--max-concurrency", lanes]
                for lanes in ("8", "4", "3", "2")]
    return [arguments + host + ["--prefill-chunk", chunk] for chunk in ("1024", "512", "256")]


names = options.setups or list(SETUPS)
shell("which zstd || (apt-get update -qq; apt-get install -y -qq zstd) 2>&1 | tail -1")
shell(f"test -d {ENGINE}/ninfer || zstd -dc $(find /kaggle/input -name eng.tar.zst) | tar x -C /tmp; ls {ENGINE}/ninfer")
get_table()
needed = dict.fromkeys(SETUPS[name][0] for name in names)
downloads = {key: threading.Thread(target=fetch, args=FILES[key]) for key in needed if FILES[key][0]}
for download in downloads.values():
    download.start()
for name in names:
    model, arguments, work = SETUPS[name]
    if model in downloads:
        downloads[model].join()
    # The table must be in memory: read from disk, it made prompts up to 8 times slower.
    if not os.path.exists(SHARED_TABLE):
        if "--copies" in arguments:  # Two copies of the table would not fit in RAM.
            work = warmed(work)
        else:
            arguments = [*arguments, "--ngram-residency", "ram"]
    for step in memory_steps(name, arguments):
        command = [f"{ENGINE}/ninfer/ninfer-serve", path(model), "--ngram-table", path("table"),
                   "--kv-dtype", "int8", "--no-prefix-reuse", "--port", "8080", "--model-id", "m",
                   "--log-level", "debug", *step, *shlex.split(options.extra)]
        if "error" not in measure(name, command, work, env={"LD_LIBRARY_PATH": LIBRARIES}):
            break
for name in names:
    shell(f"grep -iE 'transport|exchange|split|stage|peer|n-gram|drafts' log-{name}.txt | cut -c1-300 | head -12")
say("finished")
