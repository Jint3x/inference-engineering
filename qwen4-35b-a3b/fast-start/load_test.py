"""Time fast_start.py on a T4 x2 machine, then check speed and output with short requests.

Two complete starts: the setup for two agents without drafting, using the copies attached to the notebook if
there are any, then the one with DFlash2, always from Hugging Face.
"""

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import fast_start
from bench_client import decode, fetch_long_text, gpu_memory, parallel, prefill
from server_runs import RESULTS, report, save, say, shell

TWO_AGENTS = "--devices 0,1 --tensor-parallel --kv-dtype int8 --max-concurrency 2 --host-cache-mib 4096 --log-level debug"
SETUPS = {
    "none": ("/kaggle/input", f"{TWO_AGENTS} --max-context 200704 --spec none"),
    "dflash2": ("/nowhere", f"{TWO_AGENTS} --max-context 180224 --spec dflash2 --draft-tokens 6 --draft-min-p 0.6"),
}
LAUNCH = "import pathlib, sys, fast_start as f; f.COPIES = pathlib.Path(sys.argv.pop(1)); f.main()"


def run(name, copies, options, long_text):
    entry = RESULTS["runs"][name] = {"args": options, "copies": copies}
    fast_start.READY_FILE.unlink(missing_ok=True)
    starter = subprocess.Popen([sys.executable, "-u", "-c", LAUNCH, copies, *options.split()],
                               cwd=Path(__file__).parent)
    base = f"http://127.0.0.1:{fast_start.PORT}"
    start = time.time()
    try:
        while not fast_start.READY_FILE.exists():
            if starter.poll() is not None or time.time() - start > 300:
                raise RuntimeError("the server did not start")
            time.sleep(0.2)
        entry["startup_s"] = round(time.time() - start, 1)
        shell("free -m; cat /sys/fs/cgroup/memory.current; grep -c memfd:model /proc/$(pgrep -o ninfer-serve)/maps")
        entry["gpu_mib_start"] = gpu_memory()
        entry["prefill"] = prefill(base, long_text, [512, 4096], 1)
        entry["decode"] = decode(base, 512, 1)
        entry["parallel"] = parallel(base, [2], 384)
        entry["gpu_mib_end"] = gpu_memory()
        report(entry)
    finally:
        starter.terminate()
        starter.wait()
        save()


def main():
    long_text = fetch_long_text()
    log = Path(__file__).with_name(fast_start.SERVER_LOG.name)
    for name, (copies, options) in SETUPS.items():
        try:
            run(name, copies, options, long_text)
        except Exception as error:
            say(f"{name} failed: {error!r}")
        if log.exists():
            lines = [line[:260] for line in log.read_text(errors="replace").splitlines()
                     if re.search("loading|ready|n-gram|capacity|weights|memory|runtime|drafts", line)]
            print(*lines[:40], sep="\n", flush=True)
            shutil.move(log, f"server-{name}.log")


if __name__ == "__main__":
    main()
