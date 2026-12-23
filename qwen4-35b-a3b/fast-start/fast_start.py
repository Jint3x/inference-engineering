"""Start the Qwen4-35B-A3B Q4_K_S server on a fresh Kaggle T4 x2 machine in the shortest time.

    python fast_start.py [server options]

Without options the server gets DEFAULT_OPTIONS. Wait for READY_FILE before sending requests, not only for
/health: the server answers before the n-gram table is complete, and would then give wrong output.

Kaggle's disk writes only about 220 MB/s, so nothing goes through it. The model is fetched into memory,
loaded onto the cards and dropped again. The n-gram table is fetched into memory and stays there: the
server reads its rows from the memory file as if it were on disk, so there is no second copy.

Needs the output of pack_engine.py attached to the notebook. Attached copies of the two model files are used too.
"""

import json
import mmap
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zstandard  # Part of Kaggle's image.

ENGINE = "/tmp/eng"  # The bundle has this path built in.
LIBRARIES = f"{ENGINE}/deb13/usr/lib/x86_64-linux-gnu"
MODEL = "WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-NInfer-all/resolve/main/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-ninfer-v3.ninfer"
TABLE = "WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all/resolve/main/Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer"
DEFAULT_OPTIONS = ("--devices 0,1 --tensor-parallel --kv-dtype int8 --spec none "
                   "--max-context 200704 --max-concurrency 2 --host-cache-mib 4096")
COPIES = Path("/kaggle/input")
PORT = 8080
READY_FILE = Path("/tmp/model-server-ready.json")
SERVER_LOG = Path("model-server.log")

CONNECTIONS = 24
PIECE = 256 << 20  # Smaller pieces lose time on new connections, larger ones on waiting for the last.
BLOCK = 4 << 20
SERVER_MEMORY = 6 << 30  # Kept free for the server while the model file is still in memory.
START = time.time()


def say(*parts):
    print(f"[start {time.time() - START:.1f} s]", *parts, flush=True)


class MemoryFile:
    """A model file held in memory, which other programs can open by its path.

    It comes from a copy attached to the notebook if there is one, and from Hugging Face otherwise.
    """

    def __init__(self, name, address):
        self.url = f"https://huggingface.co/{address}"
        self.copy = next(COPIES.rglob(Path(address).name), None)
        self.size = self.copy.stat().st_size if self.copy else self.size_online()
        # Not in /dev/shm, which Kaggle limits to 14 GB.
        self.handle = os.memfd_create(name)
        os.ftruncate(self.handle, self.size)
        # The engine accepts only names that end in .ninfer.
        self.path = f"{tempfile.mkdtemp()}/{Path(address).name}"
        os.symlink(f"/proc/{os.getpid()}/fd/{self.handle}", self.path)

    def size_online(self):
        head = subprocess.run(["curl", "-sSI", "--retry", "5", self.url], text=True, capture_output=True, check=True)
        headers = dict(line.lower().split(": ", 1) for line in head.stdout.splitlines() if ": " in line)
        return int(headers["x-linked-size"])

    def pieces(self):
        return [(self, start) for start in range(0, self.size, PIECE)]

    def fetch(self, start):
        length = min(PIECE, self.size - start)
        if self.copy:
            self.read_copy(start, length)
        else:
            self.download(start, length)

    def read_copy(self, start, length):
        with open(self.copy, "rb", buffering=0) as source, mmap.mmap(self.handle, length, offset=start) as target:
            with memoryview(target) as view:
                source.seek(start)
                done = 0
                while done < length:
                    count = source.readinto(view[done:done + BLOCK])
                    if not count:
                        raise RuntimeError(f"{self.copy} ends early, at {start + done}")
                    done += count

    def download(self, start, length):
        command = ["curl", "-sSfL", "--http1.1", "--speed-limit", "1000000", "--speed-time", "10",
                   "-w", "%{stderr}%{size_download}", "-r", f"{start}-{start + length - 1}", self.url]
        for attempt in range(6):
            with open(self.path, "r+b") as output:
                output.seek(start)
                done = subprocess.run(command, stdout=output, stderr=subprocess.PIPE, text=True)
            if done.returncode == 0 and done.stderr == str(length):
                return
            say(f"piece at {start} failed, try {attempt + 1}:", done.stderr[-200:])
            time.sleep(2 ** attempt)
        raise RuntimeError(f"could not download {self.url} at {start}")

    def drop(self):
        """Free the memory, also if another program still has the file open."""
        os.ftruncate(self.handle, 0)
        os.close(self.handle)


def unpack_engine():
    if not os.path.isdir(f"{ENGINE}/ninfer"):
        bundle = next(Path("/kaggle/input").rglob("eng.tar.zst"))
        with (open(bundle, "rb") as packed, zstandard.ZstdDecompressor().stream_reader(packed) as data,
              tarfile.open(fileobj=data, mode="r|") as archive):
            archive.extractall("/tmp", filter="fully_trusted")
    say("engine unpacked")


def server_environment():
    # Kaggle's own value holds the folder with the GPU driver, so it has to stay.
    folders = [LIBRARIES, os.environ.get("LD_LIBRARY_PATH", "")]
    return os.environ | {"LD_LIBRARY_PATH": ":".join(filter(None, folders))}


def server_command(model, table, options):
    # Not "--ngram-io mmap": reading the missing parts of a memory file through a mapping fills them with empty pages.
    return [f"{ENGINE}/ninfer/ninfer-serve", model.path, "--ngram-table", table.path, "--ngram-residency", "disk",
            "--ngram-io", "buffered", "--port", str(PORT), "--model-id", "m", *options]


def wait_until_healthy(server):
    while server.poll() is None:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"the server ended with {server.returncode}:\n{SERVER_LOG.read_text()[-3000:]}")


def start(options):
    """Return the running server's process once it can answer correctly."""
    READY_FILE.unlink(missing_ok=True)
    model, table = MemoryFile("model", MODEL), MemoryFile("table", TABLE)
    memory = int(Path("/sys/fs/cgroup/memory.max").read_text())
    early = max(memory - model.size - SERVER_MEMORY, PIECE)
    model_dropped, failed = threading.Event(), threading.Event()

    def fetch(piece):
        file, offset = piece
        if file is table and offset + PIECE > early:
            model_dropped.wait()
        if not failed.is_set():
            file.fetch(offset)

    with ThreadPoolExecutor(CONNECTIONS) as downloads, ThreadPoolExecutor(1) as other:
        engine = other.submit(unpack_engine)
        # The server reads the table's description, at its beginning, as soon as it starts.
        first = [downloads.submit(fetch, piece) for piece in [table.pieces()[0], *model.pieces()]]
        rest = [downloads.submit(fetch, piece) for piece in table.pieces()[1:]]
        server = None
        try:
            for download in first:
                download.result()
            say(f"model in memory, {model.size / 1e9:.1f} GB")
            engine.result()
            with open(SERVER_LOG, "w") as log:
                server = subprocess.Popen(server_command(model, table, options), stdout=log, stderr=subprocess.STDOUT,
                                          env=server_environment())
            wait_until_healthy(server)
            say("model on the cards")
            model.drop()
            model_dropped.set()
            for download in rest:
                download.result()
        except BaseException:
            failed.set()
            downloads.shutdown(wait=False, cancel_futures=True)
            model_dropped.set()
            if server:
                server.kill()
            raise
    os.close(table.handle)  # The server has it open too, so the memory is freed when the server ends.
    say(f"n-gram table in memory, {table.size / 1e9:.1f} GB: ready")
    READY_FILE.write_text(json.dumps({"seconds": round(time.time() - START, 1), "port": PORT}))
    return server


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped before the server was ready"))
    server = start(sys.argv[1:] or shlex.split(DEFAULT_OPTIONS))
    signal.signal(signal.SIGTERM, lambda *_: server.terminate())
    code = server.wait()
    READY_FILE.unlink(missing_ok=True)
    say("server ended with", code)


if __name__ == "__main__":
    main()
