"""Find out what fills the memory while the server starts. Stops each try before the machine runs out."""

import glob
import os
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path

import fast_start as f

GIB = 2**30


def gib(pattern, path):
    found = re.search(pattern + r":\s+(\d+) kB", Path(path).read_text())
    return int(found[1]) / 2**20 if found else 0


def watch(files, servers, stop):
    start = time.time()
    while not stop.wait(1):
        used = int(Path("/sys/fs/cgroup/memory.current").read_text()) / GIB
        parts = [f"{time.time() - start:.0f} s used {used:.1f}"]
        for name, file in list(files.items()):
            try:
                parts.append(f"{name} {os.fstat(file.handle).st_blocks * 512 / GIB:.1f}")
            except OSError:
                parts.append(f"{name} closed")
        for server in servers:
            try:
                status = f"/proc/{server.pid}/status"
                parts.append("server " + " ".join(f"{key[3:]} {gib(key, status):.1f}" for key in ("RssAnon", "RssFile", "RssShmem")))
                parts.append("last: " + f.SERVER_LOG.read_text().splitlines()[-1][:110])
            except (OSError, IndexError):
                pass
            if used > 28.7:
                parts.append("STOPPED")
                server.kill()
        print(" | ".join(parts), flush=True)


def attempt(name, extra, server_memory):
    print("=====", name, flush=True)
    f.START, f.SERVER_MEMORY, f.SERVER_LOG = time.time(), server_memory, Path(f"diagnose-{name}.log")
    files, servers, stop = {}, [], threading.Event()
    make, popen = f.MemoryFile.__init__, subprocess.Popen

    def remember(self, label, address):
        make(self, label, address)
        files[label] = self

    def launch(command, *args, **kwargs):
        process = popen(command, *args, **kwargs)
        if "ninfer-serve" in command[0]:
            servers.append(process)
        return process

    f.MemoryFile.__init__ = remember
    f.subprocess = type("Subprocess", (), {**vars(subprocess), "Popen": staticmethod(launch), "run": staticmethod(subprocess.run)})
    threading.Thread(target=watch, args=(files, servers, stop), daemon=True).start()
    try:
        server = f.start(shlex.split(f.DEFAULT_OPTIONS) + extra)
        print("READY after", round(time.time() - f.START, 1), flush=True)
        server.kill()
        server.wait()
    except BaseException as error:
        print("failed:", repr(error)[:600], flush=True)
    stop.set()
    f.MemoryFile.__init__ = make
    for file in files.values():
        try:
            file.drop()
        except OSError:
            pass
    print(f.SERVER_LOG.read_text()[-3500:] if f.SERVER_LOG.exists() else "no server log", flush=True)


for path in glob.glob("/kaggle/working/01-*/m*.log"):
    print(path, *Path(path).read_text().splitlines()[-45:], sep="\n", flush=True)
attempt("plain", ["--log-level", "debug"], 9 * GIB)
