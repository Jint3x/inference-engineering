"""Convert the GSQ-RCO IQ3_XXS model for NInfer-all (no GPU needed).

    python convert_gguf.py [output folder]

IQ3_XXS is small enough for one copy per T4, and its model card reports no loss against the original
model. Nobody has published it for NInfer-all. The converter keeps every matrix in its GGUF format.
"""

import os

print(os.environ["KAGGLE_CONTAINER_NAME"], flush=True)

import glob
import subprocess
import sys
import time

from huggingface_hub import hf_hub_download, snapshot_download

BUILD = "IQ3_XXS"
TAG = "2026-12-23.1"
WORK = "/tmp/convert"
FOLDER = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working"
OUT = f"{FOLDER}/Qwen4-35B-A3B-GSQ-RCO-{BUILD}-ninfer-v3.ninfer"
GGUF = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
start = time.time()


def shell(command, **options):
    print(f"[{time.time() - start:.0f} s] $", command, flush=True)
    subprocess.run(command, shell=True, check=True, **options)


os.makedirs(WORK)
os.makedirs(FOLDER, exist_ok=True)
shell(f"{sys.executable} -m pip install -q gguf")
shell(f"curl -sSL https://github.com/iamwavecut/ninfer-all/archive/refs/tags/{TAG}.tar.gz | tar xz -C {WORK}")
source = glob.glob(f"{WORK}/ninfer-all-*")[0]
config = snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["*.json", "tokenizer-compat/*"],
                           local_dir=f"{WORK}/config")
model = hf_hub_download(GGUF, f"Qwen4-35B-A3B-GSQ-RCO-{BUILD}-00001-of-00002.gguf", local_dir=WORK)
# The model records which n-gram table it belongs to, so the converter reads the table too.
table = hf_hub_download(GGUF, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", local_dir=WORK)
print(f"[{time.time() - start:.0f} s] downloaded", flush=True)
shell(f"{sys.executable} -m tools.convert --model {config} --recipe qwen3_8_flash_next_gguf"
      f" --components text,mtp --source gguf={model} --source ngram={table} --device cpu"
      f" --rows-per-chunk 65536 --name qwen4-35b-a3b --proposal --out {OUT}", cwd=source)
shell(f"{sys.executable} -m tools.artifact.inspect {OUT} | head -60", cwd=source)
shell(f"ls -la {FOLDER}; sha256sum {OUT}")
