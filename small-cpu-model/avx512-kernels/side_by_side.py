"""Speed of several models with one llama.cpp build, taking turns. Usage: side_by_side.py BUILD_FOLDER ROUNDS MODEL..."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["BENCH_SCRIPT_DIR"])
import bench

binaries, rounds, models = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
for _ in range(rounds):
    for model in models:
        bench.llama_bench(binaries, f"local/local/{model}", 4, [["-p", "512", "-n", "128", "-r", "1"]])
