"""Stock against patched llama.cpp on one Kaggle machine, and a MiniCPM5 file made of the formats that are fast there."""

import os

print(os.environ.get("KAGGLE_CONTAINER_NAME", "local"), flush=True)

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INPUT = Path(os.environ.get("BENCH_INPUT", "/kaggle/input"))
bundle = next(INPUT.rglob("bench.py")).parent
sys.path.insert(0, str(bundle))
import bench

LFM3, NANBEIGE = bench.LFM3, bench.NANBEIGE
OFFICIAL = bench.MINICPM
BF16 = "openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-BF16.gguf"
IMATRIX = "bartowski/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-imatrix.gguf"
Q8 = "openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf"
MIX = "local/local/MiniCPM5-15B-A2.5B-fast-avx2.gguf"
STOCK = bench.WORK / f"llama-{bench.LLAMA_BUILD}"
PATCHED = bench.WORK / "patched"


def fetch(*models):
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(bench.download, models))


def compare_speed(label, binaries, model, huge_pages=False):
    bench.record("build", name=label, huge_pages=huge_pages)
    os.environ["GLIBC_TUNABLES"] = "glibc.malloc.hugetlb=1" if huge_pages else ""
    bench.llama_bench(binaries, model, 4, [["-p", "512", "-n", "128", "-r", "3"]])
    os.environ["GLIBC_TUNABLES"] = ""


def make_mix():
    command = [str(PATCHED / "llama-quantize"), "--imatrix", str(bench.path_of(IMATRIX)),
               "--tensor-type-file", str(PATCHED / "mc-types.txt"),
               "--output-tensor-type", "q6_K", "--token-embedding-type", "q6_K",
               str(bench.path_of(BF16)), str(bench.path_of(MIX)), "q4_0", "4"]
    run = subprocess.run(command, capture_output=True, text=True)
    bench.record("quantize", returncode=run.returncode, log=(run.stdout + run.stderr)[-300:])
    bench.path_of(BF16).unlink()


def quality(model, reference=None):
    base = bench.WORK / "reference.kld"
    command = [str(PATCHED / "llama-perplexity"), "-m", str(bench.path_of(model)), "-t", "4", "-c", "512",
               "--kl-divergence-base", str(base)]
    command += ["--kl-divergence"] if reference else ["-f", str(PATCHED / "eval.txt")]
    output = subprocess.run(command, capture_output=True, text=True)
    lines = re.findall(r"(?:Mean +KLD|Same top p|99\.0% +KLD|Mean PPL\(Q\)/PPL\(base\)|Final estimate).*", output.stdout + output.stderr)
    bench.record("quality", model=bench.path_of(model).name, reference=reference and bench.path_of(reference).name, result=lines)


def main():
    bench.WORK.mkdir(parents=True, exist_ok=True)
    bench.describe_machine()
    print(Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text(), subprocess.getoutput(f"df -h {bench.WORK}"), flush=True)
    subprocess.run(f"curl -sfL {bench.LLAMA_URL} | tar xz -C {bench.WORK}", shell=True, check=True)
    subprocess.run(f"cp -r {bundle} {PATCHED} && chmod +x {PATCHED}/llama-*", shell=True, check=True)

    fetch(LFM3)
    compare_speed("stock", STOCK, LFM3)
    compare_speed("patched", PATCHED, LFM3)
    compare_speed("patched", PATCHED, LFM3, huge_pages=True)
    bench.serve_and_measure(PATCHED, LFM3, None, [], 256)
    fetch(NANBEIGE, OFFICIAL)
    compare_speed("stock", STOCK, OFFICIAL)
    compare_speed("patched", PATCHED, OFFICIAL)

    fetch(BF16, IMATRIX)
    make_mix()
    compare_speed("patched", PATCHED, MIX)
    compare_speed("patched", PATCHED, MIX, huge_pages=True)
    bench.SAMPLING[MIX] = {"temperature": 1.0, "top_p": 0.95}
    bench.serve_and_measure(PATCHED, MIX, None, [], 256)
    subprocess.run(["cp", str(bench.path_of(MIX)), "."], check=True)

    compare_speed("stock", STOCK, NANBEIGE)
    compare_speed("patched", PATCHED, NANBEIGE)

    fetch(Q8)
    quality(Q8)
    quality(OFFICIAL, Q8)
    quality(MIX, Q8)


main()
