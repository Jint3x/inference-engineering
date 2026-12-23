"""Get llama.cpp and Qwen4-35B-A3B onto a Kaggle machine, start llama-server and watch the GPUs."""

import concurrent.futures
import os
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

MODELS = Path("/tmp/models")
ENGINES = Path("/tmp/llamacpp")
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13645"
RELEASE_FILES = ("llama-b13645-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b13645-bin-ubuntu-cuda-12.8-x64.tar.gz")
GSQ = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
UNSLOTH = "unsloth/Qwen4-35B-A3B-GGUF"
TABLES = {
    "Q8_0": (GSQ, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
    "IQ4_NL": (UNSLOTH, "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"),
}
TABLE = MODELS / "table.gguf"  # Link to the n-gram table in use.
TABLE_IN_MEMORY = Path("/dev/shm/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
DFLASH = MODELS / "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

COMMON = ["-ngl", "99", "-fa", "on", "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
          "--ple", str(TABLE), "--fit", "off", "--ctx-checkpoints", "0", "--cache-ram", "0"]
MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max"]
DFLASH2 = ["--spec-type", "draft-dflash2", "-md", str(DFLASH), "--spec-draft-ngl", "99", "--spec-draft-n-max"]
SURE = ["--spec-draft-p-min", "0.6"]  # stop drafting at the first token the drafter is less sure of
LARGE_BATCH = ["-b", "2048", "-ub", "2048"]


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def shell(command):
    done = subprocess.run(command, shell=True, capture_output=True, text=True, executable="/bin/bash")
    return (done.stdout + done.stderr).strip()


def model_file(quant):
    """Repository and file name of a version. Names starting with UD- are unsloth's, the others GSQ-RCO."""
    if quant.startswith("UD-"):
        return UNSLOTH, f"{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"
    return GSQ, f"Qwen4-35B-A3B-GSQ-RCO-{quant}-00001-of-00002.gguf"


def download(repository, name):
    return f"hf download {repository} {name} --local-dir {MODELS}"


def fetch(quant, table="IQ4_NL"):
    """Get both llama.cpp builds, the model, the drafter and the n-gram table, skipping what is there already.

    Every token looks up 16 random rows of the table. That is slow from disk, and Linux drops the table from
    its file cache while the model loads, because both together are larger than the memory. So the IQ4_NL
    table (11.5 GB) is moved to /dev/shm, which always stays in memory. The Q8_0 table (21.8 GB) doesn't fit
    there: call `table_to_memory` after the server has started. Other versions of the model are deleted, because
    a Kaggle machine that ran out of disk space probably cost us a session's log.
    """
    begin = time.monotonic()
    MODELS.mkdir(parents=True, exist_ok=True)
    for old in MODELS.rglob("*-00001-of-00002.gguf"):
        if old != MODELS / model_file(quant)[1]:
            old.unlink()
    jobs = [download(*model_file(quant)), download(UNSLOTH, DFLASH.relative_to(MODELS))]
    if table != "IQ4_NL" or not TABLE_IN_MEMORY.exists():
        jobs.append(download(*TABLES[table]))
    if not ENGINES.exists():
        for name in ("ours", "official"):
            (ENGINES / name).mkdir(parents=True)
        jobs += [f"curl -fsSL {RELEASE}/{name} | tar -C {ENGINES}/official -xz" for name in RELEASE_FILES]
        ours = next(Path("/kaggle/input").rglob("llamacpp-*.tar.gz"), None)
        if ours:
            jobs.append(f"tar -C {ENGINES}/ours -xzf {ours}")
        log(shell("pip install -q -U huggingface_hub hf_xet 2>&1 | tail -1"))
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        for job, output in zip(jobs, pool.map(shell, jobs)):
            log(f"{job}\n{output[-300:]}")
    link_table(table)
    log(shell(f"ls -laL {MODELS}; ls {ENGINES}/*; free -g; df -h /dev/shm"))
    log(f"{quant}, the {table} table and llama.cpp ready after {time.monotonic() - begin:.0f} s")


def link_table(table):
    """Point TABLE at a table, moving the IQ4_NL one to memory."""
    path = MODELS / TABLES[table][1]
    if table == "IQ4_NL":
        if path.exists():
            shutil.move(path, TABLE_IN_MEMORY)
        path = TABLE_IN_MEMORY
    TABLE.unlink(missing_ok=True)
    TABLE.symlink_to(path)


def table_to_memory(table):
    """Read a table from disk once the model is on the GPUs, so that Linux caches it. Returns the seconds."""
    begin = time.monotonic()
    shell(f"cat {MODELS / TABLES[table][1]} > /dev/null")
    return round(time.monotonic() - begin, 1)


def engine(name):
    """Path of llama-server and the folders with its libraries.

    "ours" has NCCL, for faster exchange between the GPUs, and "official" is the release without it.
    """
    server = next((ENGINES / name).rglob("llama-server"))
    folders = sorted({str(library.parent) for library in (ENGINES / name).rglob("*.so*")})
    # Kaggle's own folders stay in the list: the driver is there, and llama.cpp quietly uses the CPU without it.
    return str(server), ":".join([*folders, os.environ.get("LD_LIBRARY_PATH", "")])


def gpu_memory():
    """MiB used on each GPU, or nothing on a machine without one."""
    return [int(line) for line in shell("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").splitlines()
            if line.isdigit()]


def summary(result):
    """One line with the speeds in what bench_client measured."""
    parts = [f"prefill {size}: {row['prefill_tok_s']}" for size, row in result.get("prefill", {}).items()]
    parts += [f"decode {kind}: {row['decode_tok_s']} (accepted {row['draft_acceptance']})"
              for kind, row in result.get("decode", {}).items()]
    parts += [f"parallel {count}: {row['total_tok_s']}" for count, row in result.get("parallel", {}).items()]
    return " | ".join(parts)


class Server:
    """llama-server while the block runs. Its log goes to logs/ in the current folder."""

    def __init__(self, name, quant, arguments, environment=None, port=8080, build="ours"):
        self.log_path = Path("logs") / f"{name}.log"
        self.log_path.parent.mkdir(exist_ok=True)
        self.base = f"http://127.0.0.1:{port}"
        server, libraries = engine(build)
        self.command = [server, "-m", str(MODELS / model_file(quant)[1]), "--port", str(port), *COMMON, *arguments]
        self.environment = os.environ | {"LD_LIBRARY_PATH": libraries} | (environment or {})

    def __enter__(self):
        self.started = time.monotonic()
        self.process = subprocess.Popen(self.command, env=self.environment, stderr=subprocess.STDOUT,
                                        stdout=self.log_path.open("w"))
        try:
            self._wait_until_ready()
        except Exception:
            self.__exit__()
            raise
        return self

    def _wait_until_ready(self, limit=600):
        while time.monotonic() - self.started < limit:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.process.returncode}")
            try:
                urllib.request.urlopen(f"{self.base}/health", timeout=5)
            except OSError:
                time.sleep(1)
                continue
            self.load_seconds = round(time.monotonic() - self.started, 1)
            used = gpu_memory()
            if used and max(used) < 5000:
                raise RuntimeError(f"the model is not on the GPUs, which use {used} MiB")
            return
        raise TimeoutError(f"llama-server was not ready after {limit} s")

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def tail(self, lines=40):
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])


class GpuWatch:
    """Highest memory use and mean load of each GPU while the block runs. Empty without a GPU."""

    def __enter__(self):
        self.samples, self.done = [], threading.Event()
        self.thread = threading.Thread(target=self._watch)
        self.thread.start()
        return self

    def _watch(self):
        query = "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits"
        while not self.done.wait(1):
            done = subprocess.run(query, shell=True, capture_output=True, text=True)
            if done.returncode:
                return
            self.samples.append([tuple(map(int, row.split(","))) for row in done.stdout.strip().splitlines()])

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()

    def summary(self):
        gpus = list(zip(*self.samples))
        return {"peak_memory_MiB": [max(memory for memory, _ in gpu) for gpu in gpus],
                "mean_load_percent": [round(statistics.mean(load for _, load in gpu)) for gpu in gpus]}
