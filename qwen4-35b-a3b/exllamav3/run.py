"""Compare ExLlamaV3 setups on two T4 cards: layer split against tensor parallelism, MTP drafting.

    python run.py [setup ...] [--repeats N] [--quant BRANCH] [--clean]

No setup names = all of them. --clean first deletes the NInfer-all models, because the disk is limited.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import threading

from server_runs import RESULTS, save, say, shell

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = "/tmp/exl3"
WHEEL = ("https://github.com/turboderp-org/exllamav3/releases/download/v1.7.5/"
         "exllamav3-1.7.5%2Bcu128.torch2.11.0-cp313-cp313-linux_x86_64.whl")
FULL = ["--prefill", "512,4096,16384,32768", "--decode", "512"]
SHORT = ["--prefill", "4096", "--decode", "512"]
MANY = ["--parallel", "1,4,8", "-ambs", "8"]
SETUPS = {
    "tensor-none": ["-tp", *FULL],
    "layers-none": FULL,
    "layers-mtp": ["-mtp", *SHORT],
    "tensor-mtp": ["-tp", "-mtp", *SHORT],
    "tensor-nccl": ["-tp", "-tpb", "nccl", *SHORT],
    "tensor-moe-split": ["-tp", "-tp_moe_ts", *SHORT],
    "tensor-ngram": ["-tp", "-ngram", "2", *SHORT],
    "tensor-parallel": ["-tp", *MANY],
    "layers-parallel": MANY,
}

parser = argparse.ArgumentParser()
parser.add_argument("setups", nargs="*")
parser.add_argument("--repeats", type=int, default=1)
parser.add_argument("--quant", default="4.17bpw_h5_ng8")
parser.add_argument("--clean", action="store_true")
options = parser.parse_args()
model = f"/tmp/models/exl3-{options.quant}"


def install():
    if os.path.exists(f"{VENV}/ready"):
        return
    shell("which uv || pip install -q uv")
    shell(f"uv venv -q --python 3.13 {VENV} && uv pip install -q --python {VENV} torch==2.11.0"
          " --index-url https://download.pytorch.org/whl/cu128"
          f" && uv pip install -q --python {VENV} '{WHEEL}' transformers jinja2 psutil"
          f" && touch {VENV}/ready")
    say("installed")


def download():
    from huggingface_hub import snapshot_download
    snapshot_download("turboderp/Qwen4-35B-A3B-exl3", revision=options.quant, local_dir=model)
    # Rows read from shared memory are much faster than rows read from disk.
    table = f"{model}/ngram_embedding.safetensors"
    shared = f"/dev/shm/{options.quant}-ngram_embedding.safetensors"
    if not os.path.islink(table) and shutil.disk_usage("/dev/shm").free > os.path.getsize(table) + 2**30:
        shutil.copy(table, shared)
        os.remove(table)
        os.symlink(shared, table)
        say("n-gram table is in shared memory")
    say("model is here")


if options.clean:
    for old in glob.glob("/tmp/models/*.ninfer") + glob.glob("/dev/shm/*.ninfer"):
        os.remove(old)
installing = threading.Thread(target=install)
installing.start()
download()  # In the main thread, so that a failed download ends the script.
installing.join()
shell(f"{VENV}/bin/python -c 'import torch, exllamav3; print(torch.__version__, torch.cuda.device_count())'")
RESULTS["quant"] = options.quant
# Kaggle's home folder is read-only, and Triton compiles its kernels into a cache there.
environment = os.environ | {"HOME": "/tmp/home", "TRITON_CACHE_DIR": "/tmp/triton"}
if not os.path.islink(f"{model}/ngram_embedding.safetensors"):
    environment["EXL3_NGRAM_CACHE_MB"] = "8000"
for name in options.setups or SETUPS:
    say(f"=== {name}: {' '.join(SETUPS[name])}")
    entry = RESULTS["runs"][name] = {"args": SETUPS[name]}
    command = [f"{VENV}/bin/python", "-u", f"{HERE}/measure.py", "-m", model, "--out", f"{name}.json",
               "--repeats", str(options.repeats), *SETUPS[name]]
    with open(f"log-{name}.txt", "w") as log:
        try:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=900,
                                  env=environment).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    if os.path.exists(f"{name}.json"):
        with open(f"{name}.json") as handle:
            entry |= json.load(handle)
    if code != 0:
        entry["error"] = f"exit {code}"
    save()
    with open(f"log-{name}.txt", errors="replace") as log:
        lines = log.read().splitlines()
    print("\n".join(line[:400] for line in lines[-(40 if code else 25):]), "\nexit", code, flush=True)
say("finished")
