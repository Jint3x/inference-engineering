"""Baseline speed of small thinking models on a CPU-only machine, using ready-made llama.cpp builds.

Reports the machine, then llama-bench prefill and decode speed for each model, then real
generations through llama-server with and without drafters. One JSON line per result in results.jsonl.
"""

import os

print(os.environ.get("KAGGLE_CONTAINER_NAME", "local"), flush=True)

import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LLAMA_BUILD = "b13368"
LLAMA_URL = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/"
             f"llama-{LLAMA_BUILD}-bin-ubuntu-x64.tar.gz")
WORK = Path(os.environ.get("BENCH_WORK", "/tmp/bench"))
RESULTS = Path("results.jsonl")
PORT = 8099

LFM3 = "LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf"
LFM3_DFLASH = "LiquidAI/LFM3-1.7B-DFlash2-GGUF/LFM3-1.7B-DFlash2-Q8_0.gguf"
LFM3_DSPARK = "LiquidAI/LFM3-1.7B-DSpark-GGUF/LFM3-1.7B-DSpark-Q4_0.gguf"
NANBEIGE = "Nanbeige/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf"
NANBEIGE_DFLASH = "Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/Nanbeige4.3-3B-Dflash2-Q8_0.gguf"
MINICPM = "openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
SPARK = "XHToken/Spark-X2.6-4B-GGUF/Spark-X2.6-4B-Q4_K_M.gguf"

SAMPLING = {  # as recommended on each model card for agent work
    LFM3: {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1},
    NANBEIGE: {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
}
DFLASH2 = ["--spec-type", "draft-dflash2", "--spec-draft-n-max"]
SERVER_RUNS = [
    (LFM3, None, []),
    (LFM3, LFM3_DFLASH, [*DFLASH2, "4"]),
    (LFM3, LFM3_DFLASH, [*DFLASH2, "8"]),
    (LFM3, LFM3_DFLASH, [*DFLASH2, "15"]),
    (LFM3, LFM3_DSPARK, ["--spec-type", "draft-dspark", "--spec-draft-n-max", "5"]),
    (NANBEIGE, None, []),
    (NANBEIGE, NANBEIGE_DFLASH, [*DFLASH2, "4"]),
    (NANBEIGE, NANBEIGE_DFLASH, [*DFLASH2, "8", "--spec-draft-sampling", "probabilistic"]),
]
BENCH_MODELS = [LFM3, NANBEIGE, MINICPM, SPARK]

TOOLS = [{"type": "function", "function": {
    "name": name, "description": description,
    "parameters": {"type": "object", "properties": {argument: {"type": "string"}}, "required": [argument]}}}
    for name, description, argument in (
        ("read_file", "Read a text file and return its contents", "path"),
        ("run_shell", "Run a shell command and return its output", "command"),
        ("search_web", "Search the web and return the top results", "query"))]
PROMPTS = {
    "agent": {"messages": [{"role": "user", "content":
              "The tests in tests/test_dates.py started failing after yesterday's change to src/dates.py. "
              "Find out why and propose a fix."}], "tools": TOOLS},
    "code": {"messages": [{"role": "user", "content":
             "Write a Python class for an LRU cache where every entry also has a time to live. Include unit tests."}]},
}

STREAM_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
int main(void){ size_t n=1u<<27; float *a=malloc(n*4),*b=malloc(n*4);
#pragma omp parallel for
for(size_t i=0;i<n;i++){a[i]=1;b[i]=2;}
double best=0; for(int r=0;r<6;r++){ double t=omp_get_wtime(); float s=0;
#pragma omp parallel for simd reduction(+:s)
for(size_t i=0;i<n;i++) s+=a[i]*b[i];
t=omp_get_wtime()-t; double g=2.0*n*4/t/1e9; if(g>best)best=g; if(s==0)puts("");}
printf("%.1f\n",best); }
"""


def record(kind, **values):
    line = json.dumps({"kind": kind, **values})
    print(line, flush=True)
    with RESULTS.open("a") as file:
        file.write(line + "\n")


def path_of(model):
    return WORK / Path(model).name


def download(model):
    owner, repo, name = model.split("/")
    url = f"https://huggingface.co/{owner}/{repo}/resolve/main/{name}"
    if not path_of(model).exists():
        subprocess.run(["curl", "-sfL", "--retry", "5", "-o", str(path_of(model)), url], check=True)


def describe_machine():
    print(subprocess.check_output(["lscpu"], text=True), flush=True)
    print(subprocess.check_output(["free", "-g"], text=True), flush=True)
    (WORK / "stream.c").write_text(STREAM_C)
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "stream.c", "-o", "stream"],
                   cwd=WORK, check=True)
    for threads in (1, 2, 4):
        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
        speed = float(subprocess.check_output([str(WORK / "stream")], env=env, text=True))
        record("memory_read_bandwidth", threads=threads, gb_per_s=speed)


def llama_bench(binaries, model, threads, tests):
    for test in tests:
        command = [str(binaries / "llama-bench"), "-m", str(path_of(model)), "-t", str(threads), "-o", "json", *test]
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode:
            record("bench_failed", model=path_of(model).name, error=run.stderr[-600:])
            return
        for row in json.loads(run.stdout):
            record("bench", model=path_of(model).name, threads=threads, prompt=row["n_prompt"],
                   generated=row["n_gen"], tokens_per_s=round(row["avg_ts"], 2),
                   samples=[round(value, 2) for value in row["samples_ts"]])


def ask(body):
    call = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                  {"Content-Type": "application/json"})
    with urllib.request.urlopen(call, timeout=900) as reply:
        return json.load(reply)


def wait_until_ready(server):
    for _ in range(300):
        if server.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return True
        except OSError:
            time.sleep(1)
    return False


def serve_and_measure(binaries, model, drafter, options, tokens):
    label = {"model": path_of(model).name, "drafter": drafter and path_of(drafter).name, "options": options}
    log = WORK / "server.log"
    command = [str(binaries / "llama-server"), "-m", str(path_of(model)), "-t", "4", "-c", "8192", "-np", "1",
               "--jinja", "--port", str(PORT), *(["-md", str(path_of(drafter))] if drafter else []), *options]
    with log.open("w") as output:
        server = subprocess.Popen(command, stdout=output, stderr=output)
    try:
        if not wait_until_ready(server):
            record("server_failed", **label, error=log.read_text()[-800:])
            return
        for name, prompt in PROMPTS.items():
            timings = ask({**prompt, **SAMPLING[model], "seed": 1, "max_tokens": tokens})["timings"]
            record("generation", **label, prompt=name, tokens=timings["predicted_n"],
                   tokens_per_s=round(timings["predicted_per_second"], 2),
                   drafted=timings.get("draft_n"), accepted=timings.get("draft_n_accepted"))
    except OSError as error:
        record("server_failed", **label, error=f"{error}: {log.read_text()[-800:]}")
    finally:
        server.terminate()
        server.wait()


def main():
    quick = "--quick" in sys.argv
    WORK.mkdir(parents=True, exist_ok=True)
    describe_machine()

    subprocess.run(f"curl -sfL {LLAMA_URL} | tar xz -C {WORK}", shell=True, check=True)
    binaries = WORK / f"llama-{LLAMA_BUILD}"
    bench_models = BENCH_MODELS[:1] if quick else BENCH_MODELS
    runs = SERVER_RUNS[:5] if quick else SERVER_RUNS
    needed = {*bench_models, *(run[0] for run in runs), *(run[1] for run in runs if run[1])}
    started = time.time()
    with ThreadPoolExecutor(len(needed)) as pool:
        list(pool.map(download, needed))
    record("downloaded", seconds=round(time.time() - started), files=len(needed))

    speed_tests = [["-p", "512", "-n", "128", "-r", "3"], ["-p", "4096", "-n", "0", "-r", "1"]]
    llama_bench(binaries, LFM3, 2, [["-p", "512", "-n", "64", "-r", "2"]])
    for model in bench_models:
        llama_bench(binaries, model, 4, speed_tests[:1] if quick else speed_tests)
    for model, drafter, options in runs:
        serve_and_measure(binaries, model, drafter, options, tokens=100 if quick else 256)


if __name__ == "__main__":
    main()
