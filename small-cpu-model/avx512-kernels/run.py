"""Compare llama.cpp builds in the cloud container. Usage: run.py MODEL... with the names below."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["BENCH_SCRIPT_DIR"])
import bench

BUILDS = {name: Path(path) for name, path in (item.split("=") for item in os.environ["BUILDS"].split(","))}
ROUNDS = 1

for model in sys.argv[1:]:
    for _ in range(ROUNDS):
        for name, binaries in BUILDS.items():
            bench.record("build", name=name)
            bench.llama_bench(binaries, f"local/local/{model}", 4, [["-p", "512", "-n", "128", "-r", "3"]])
