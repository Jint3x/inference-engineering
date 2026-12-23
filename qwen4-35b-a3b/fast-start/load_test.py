"""Time fast_start.py on a T4 x2 machine, then check speed and output with short requests.

Two complete starts: the setup for two agents without drafting, then with DFlash2.
"""

import re
import time
from pathlib import Path

import fast_start
from bench_client import decode, fetch_long_text, gpu_memory, parallel, prefill
from server_runs import RESULTS, report, save, say, shell

TWO_AGENTS = "--devices 0,1 --tensor-parallel --kv-dtype int8 --max-concurrency 2 --host-cache-mib 4096 --log-level debug"
SETUPS = {
    "none": f"{TWO_AGENTS} --max-context 200704 --spec none",
    "dflash2": f"{TWO_AGENTS} --max-context 180224 --spec dflash2 --draft-tokens 6 --draft-min-p 0.6",
}


def run(name, options, long_text):
    entry = RESULTS["runs"][name] = {"args": options}
    fast_start.SERVER_LOG = Path(f"server-{name}.log")
    fast_start.START = time.time()
    server = fast_start.start(options.split())
    base = f"http://127.0.0.1:{fast_start.PORT}"
    try:
        entry["startup_s"] = round(time.time() - fast_start.START, 1)
        maps = Path(f"/proc/{server.pid}/maps").read_text()
        entry["server_maps_model"] = bool(re.search("memfd:model", maps))
        shell("free -m; cat /sys/fs/cgroup/memory.current; grep -E 'ShmemPmd|Shmem:' /proc/meminfo")
        entry["gpu_mib_start"] = gpu_memory()
        entry["prefill"] = prefill(base, long_text, [512, 4096], 1)
        entry["decode"] = decode(base, 512, 1)
        entry["parallel"] = parallel(base, [2], 384)
        entry["gpu_mib_end"] = gpu_memory()
        report(entry)
    finally:
        server.terminate()
        server.wait()
        save()


def main():
    long_text = fetch_long_text()
    for name, options in SETUPS.items():
        try:
            run(name, options, long_text)
        except Exception as error:
            say(f"{name} failed: {error!r}"[:4000])
        shell(f"grep -E 'loading|ready|n-gram|capacity|weights|memory' server-{name}.log | cut -c1-260 | tail -30")


if __name__ == "__main__":
    main()
