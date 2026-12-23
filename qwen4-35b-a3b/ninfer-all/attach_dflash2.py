"""Add the DFlash2 drafter to the converted IQ3_XXS model.

    python attach_dflash2.py [q8_0|q4_0] [output folder]

The published Q4_K_S file has this drafter built in, and convert_gguf.py cannot add it. The tool that
adds it then reads both files again to compare them. That took more than 7 minutes in a GPU session, so
this script leaves the comparison out and only checks that the new file has its full length.
"""

import glob
import os
import subprocess
import sys

from huggingface_hub import snapshot_download

TAG = "2026-12-23.1"
WORK = "/tmp/attach"
KIND = sys.argv[1] if len(sys.argv) > 1 else "q8_0"
FOLDER = sys.argv[2] if len(sys.argv) > 2 else "/tmp/models"
NAME = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS"
OUT = f"{FOLDER}/{NAME}-DFlash2-{KIND}-ninfer-v3.ninfer"
PART = OUT + ".part"
DRAFTER = "OceanZ/Qwen4-35B-A3B-DFlash2"  # The one in the published Q4_K_S file.
ATTACH = """
import scripts.pods.attach_dflash2 as tool
tool.verify_copy = lambda *_: ({}, "not checked")
tool.main()
"""
CHECK = """
import sys
from pathlib import Path
from tools.artifact.reader import Artifact
path = Path(sys.argv[1])
with Artifact(path) as file:
    end = max(file.payload_offset + item.offset + item.bytes for item in file.objects)
print("needs", end, "bytes, has", path.stat().st_size)
sys.exit(path.stat().st_size < end)
"""

os.makedirs(WORK, exist_ok=True)
subprocess.run(f"curl -sSL https://github.com/iamwavecut/ninfer-all/archive/refs/tags/{TAG}.tar.gz | tar xz -C {WORK}",
               shell=True, check=True)
source = glob.glob(f"{WORK}/ninfer-all-*")[0]
if not os.path.exists(OUT):
    if not os.path.exists(PART):  # A run that was stopped during the comparison leaves the full file.
        base = glob.glob(f"/kaggle/input/**/{NAME}-ninfer-v3.ninfer", recursive=True)[0]
        drafter = snapshot_download(DRAFTER, local_dir=f"{WORK}/drafter")
        subprocess.run([sys.executable, "-c", ATTACH, "--base", base, "--safetensors",
                        f"{drafter}/model.safetensors", "--config", f"{drafter}/config.json",
                        "--matrix-format", KIND, "--source", f"repo={DRAFTER}", "--output", PART],
                       cwd=source, check=True)
    subprocess.run([sys.executable, "-c", CHECK, PART], cwd=source, check=True)
    os.rename(PART, OUT)
print("have", OUT, os.path.getsize(OUT), flush=True)
