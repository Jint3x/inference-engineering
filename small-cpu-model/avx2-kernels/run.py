"""Compare stock and patched llama.cpp on the same Kaggle machine, then retune drafters on the patched one."""

import os

print(os.environ.get("KAGGLE_CONTAINER_NAME", "local"), flush=True)

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INPUT = Path(os.environ.get("BENCH_INPUT", "/kaggle/input"))
bundle = next(INPUT.rglob("bench.py")).parent
sys.path.insert(0, str(bundle))
import bench

LFM3 = bench.LFM3
DFLASH = "LiquidAI/LFM3-1.7B-DFlash2-GGUF/LFM3-1.7B-DFlash2-Q4_0.gguf"
MINICPM = "bartowski/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_0.gguf"
MINICPM_DSPARK = "openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/MiniCPM5-15B-A2.5B-DSpark.gguf"


def main():
    bench.WORK.mkdir(parents=True, exist_ok=True)
    bench.describe_machine()
    subprocess.run(f"curl -sfL {bench.LLAMA_URL} | tar xz -C {bench.WORK}", shell=True, check=True)
    stock = bench.WORK / f"llama-{bench.LLAMA_BUILD}"
    patched = bench.WORK / "patched"
    subprocess.run(["cp", "-r", str(bundle), str(patched)], check=True)
    subprocess.run(f"chmod +x {patched}/llama-*", shell=True, check=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(bench.download, (LFM3, DFLASH, MINICPM, MINICPM_DSPARK)))

    tests = [["-p", "512", "-n", "128", "-r", "3"]]
    for name, binaries, threads in (("stock", stock, 4), ("patched", patched, 4), ("patched", patched, 2),
                                    ("stock", stock, 4), ("patched", patched, 4)):
        bench.record("build", name=name)
        bench.llama_bench(binaries, LFM3, threads, tests)

    for name, binaries in (("stock", stock), ("patched", patched)):
        bench.record("build", name=name)
        bench.llama_bench(binaries, MINICPM, 4, tests)

    bench.record("build", name="patched")
    bench.SAMPLING[MINICPM] = {"temperature": 0.7, "top_p": 0.95}
    dspark = ["--spec-type", "draft-dspark", "--spec-draft-n-max"]
    for model, drafter, options in (
            (LFM3, None, []), (LFM3, DFLASH, [*bench.DFLASH2, "3"]), (LFM3, DFLASH, [*bench.DFLASH2, "7"]),
            (MINICPM, None, []), (MINICPM, MINICPM_DSPARK, [*dspark, "3"]), (MINICPM, MINICPM_DSPARK, [*dspark, "7"])):
        bench.serve_and_measure(patched, model, drafter, options, 256)


main()
