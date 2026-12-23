"""Add the DFlash2 drafter to the converted IQ3_XXS model, with the drafter in Q8_0 and in Q4_0.

    python attach_dflash2.py [output folder]

The published Q4_K_S file has this drafter built in, and convert_gguf.py cannot add it. The Q4_0
drafter saves about 0.25 GiB, which matters when one card holds a whole copy of the model.
"""

import glob
import os
import subprocess
import sys

from huggingface_hub import snapshot_download

TAG = "2026-12-23.1"
WORK = "/tmp/attach"
FOLDER = sys.argv[1] if len(sys.argv) > 1 else "/tmp/models"
NAME = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS"
DRAFTER = "OceanZ/Qwen4-35B-A3B-DFlash2"  # The one in the published Q4_K_S file.

os.makedirs(WORK, exist_ok=True)
base = glob.glob(f"/kaggle/input/**/{NAME}-ninfer-v3.ninfer", recursive=True)[0]
subprocess.run(f"curl -sSL https://github.com/iamwavecut/ninfer-all/archive/refs/tags/{TAG}.tar.gz | tar xz -C {WORK}",
               shell=True, check=True)
source = glob.glob(f"{WORK}/ninfer-all-*")[0]
drafter = snapshot_download(DRAFTER, local_dir=f"{WORK}/drafter")
for kind in ("q8_0", "q4_0"):
    out = f"{FOLDER}/{NAME}-DFlash2-{kind}-ninfer-v3.ninfer"
    if os.path.exists(out):
        continue
    subprocess.run([sys.executable, "-m", "scripts.pods.attach_dflash2", "--base", base,
                    "--safetensors", f"{drafter}/model.safetensors", "--config", f"{drafter}/config.json",
                    "--matrix-format", kind, "--source", f"repo={DRAFTER}", "--output", out + ".part"],
                   cwd=source, check=True)
    os.rename(out + ".part", out)
    print("wrote", out, os.path.getsize(out), flush=True)
