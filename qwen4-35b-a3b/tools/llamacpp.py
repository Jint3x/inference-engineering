"""Get llama.cpp and Qwen4-35B-A3B onto a Kaggle machine, start llama-server and watch the GPUs."""

import concurrent.futures
import os
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

WORK = Path("/kaggle/working")
MODELS = Path("/tmp/models")
ENGINE = Path("/tmp/llama")
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13645"
RELEASE_FILES = ("llama-b13645-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b13645-bin-ubuntu-cuda-12.8-x64.tar.gz")
REPOSITORY = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
TABLE = "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"

COMMON = ["-ngl", "99", "-fa", "on", "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
          "--fit", "off", "--ctx-checkpoints", "0", "--cache-ram", "0"]
MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-max"]


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def shell(command):
    done = subprocess.run(command, shell=True, capture_output=True, text=True, executable="/bin/bash")
    return (done.stdout + done.stderr).strip()


def model_file(quant):
    return f"Qwen4-35B-A3B-GSQ-RCO-{quant}-00001-of-00002.gguf"


def fetch(quant):
    """Get llama.cpp, the model and the n-gram table at the same time, skipping what is there already.

    Our own build has NCCL, for faster exchange between the GPUs. The official release does not, and
    is used when the build is not attached. Returns which one was used.
    """
    begin = time.monotonic()
    MODELS.mkdir(parents=True, exist_ok=True)
    ours = next(Path("/kaggle/input").rglob("llamacpp-*.tar.gz"), None)
    jobs = [f"hf download {REPOSITORY} {name} --local-dir {MODELS}" for name in (model_file(quant), TABLE)]
    if not ENGINE.exists():
        ENGINE.mkdir()
        jobs += [f"tar -C {ENGINE} -xzf {ours}"] if ours else [
            f"curl -fsSL {RELEASE}/{name} | tar -C {ENGINE} -xz" for name in RELEASE_FILES]
        log(shell("pip install -q -U huggingface_hub hf_xet 2>&1 | tail -1"))
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        for job, output in zip(jobs, pool.map(shell, jobs)):
            log(f"{job}\n{output[-400:]}")
    # llama.cpp expects the table as the second file of the model.
    second = MODELS / model_file(quant).replace("00001-of", "00002-of")
    second.unlink(missing_ok=True)
    second.symlink_to(MODELS / TABLE)
    log(shell(f"ls -laL {MODELS}; free -g"))
    log(f"{quant} and llama.cpp ready after {time.monotonic() - begin:.0f} s")
    return "our build with NCCL" if ours else "official release, no NCCL"


def engine():
    """Path of llama-server and the folders with its libraries."""
    server = next(ENGINE.rglob("llama-server"))
    folders = {str(library.parent) for library in ENGINE.rglob("*.so*")}
    return str(server), ":".join(sorted(folders))


def version():
    server, libraries = engine()
    return shell(f"LD_LIBRARY_PATH={libraries} {server} --version")


class Server:
    """llama-server while the block runs. Its log goes to /kaggle/working/logs."""

    def __init__(self, name, quant, arguments, environment=None, port=8080):
        self.log_path = WORK / "logs" / f"{name}.log"
        self.log_path.parent.mkdir(exist_ok=True)
        self.base = f"http://127.0.0.1:{port}"
        server, libraries = engine()
        self.command = [server, "-m", str(MODELS / model_file(quant)), "--port", str(port), *COMMON, *arguments]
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
                self.load_seconds = round(time.monotonic() - self.started, 1)
                return
            except OSError:
                time.sleep(1)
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
