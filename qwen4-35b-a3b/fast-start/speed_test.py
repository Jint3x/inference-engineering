"""Measure how fast a Kaggle machine gets a large model file from each place it can come from.

    python speed_test.py [--seconds 12]

Covers Hugging Face (range requests and hf_xet), everything attached under /kaggle/input, the local disk
and memory. Every test but the hf_xet ones is stopped after a fixed time. Results go to speed_test.json.
"""

import argparse
import json
import mmap
import os
import subprocess
import threading
import time
from pathlib import Path

MIB = 1 << 20
BLOCK = 4 * MIB
MODEL = ("WaveCut/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-NInfer-all", "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-ninfer-v3.ninfer")
TABLES = "WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all"
RESULTS = []


def shell(command):
    done = subprocess.run(command, shell=True, text=True, capture_output=True)
    print("$", command, "\n" + (done.stdout + done.stderr).strip()[-3000:], flush=True)


def cpu_times():
    fields = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    return sum(fields), fields[3] + fields[4]


def record(name, work):
    """Run work(), which returns the bytes it moved, and note the speed and how busy the CPUs were."""
    before, start = cpu_times(), time.time()
    try:
        moved = work()
    except Exception as error:
        print(f"{name}: failed: {error!r}", flush=True)
        RESULTS.append({"test": name, "error": repr(error)})
        return
    seconds = time.time() - start
    total, idle = (after - old for after, old in zip(cpu_times(), before))
    entry = {"test": name, "MB_per_s": round(moved / 1e6 / seconds), "GB": round(moved / 1e9, 2),
             "seconds": round(seconds, 1), "cpu_percent": round(100 * (1 - idle / max(total, 1)))}
    RESULTS.append(entry)
    print(json.dumps(entry), flush=True)


def range_requests(url, size, connections, seconds):
    """Read from evenly spread offsets of one file, and throw the data away."""
    commands = [["curl", "-s", "--http1.1", "-L", "--max-time", str(seconds), "-o", "/dev/null",
                 "-w", "%{size_download}", "-r", f"{size * index // connections}-", url]
                for index in range(connections)]
    processes = [subprocess.Popen(command, stdout=subprocess.PIPE, text=True) for command in commands]
    return sum(int(process.communicate()[0] or 0) for process in processes)


def parallel_read(files, readers, seconds, shift, direct=False):
    """Each reader streams its own part of the files. shift moves the parts, so repeats read new data."""
    spans = [(path, start) for path in files for start in range(0, path.stat().st_size, 512 * MIB)]
    moved = [0] * readers
    deadline = time.time() + seconds

    def read(index):
        buffer = mmap.mmap(-1, BLOCK)
        position = int((index + shift) * len(spans) / readers)
        while time.time() < deadline:
            path, start = spans[position % len(spans)]
            handle = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
            for offset in range(start, start + 512 * MIB, BLOCK):
                count = os.preadv(handle, [buffer], offset)
                moved[index] += count
                if count < BLOCK or time.time() > deadline:
                    break
            os.close(handle)
            position += 1

    threads = [threading.Thread(target=read, args=(index,)) for index in range(readers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return sum(moved)


def write_file(path, size, writers=4):
    """Fill a file from several threads and wait until it is on the device."""
    data = os.urandom(BLOCK)
    handle = os.open(path, os.O_RDWR | os.O_CREAT)
    os.ftruncate(handle, size)

    def fill(index):
        for offset in range(index * BLOCK, size, writers * BLOCK):
            os.pwrite(handle, data, offset)

    threads = [threading.Thread(target=fill, args=(index,)) for index in range(writers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    os.fsync(handle)
    os.close(handle)
    return size


def xet_download(folder, name):
    environment = os.environ | {"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": f"{folder}/hf-home"}
    code = ("import sys; from huggingface_hub import hf_hub_download; "
            "hf_hub_download(sys.argv[1], sys.argv[2], local_dir=sys.argv[3])")
    subprocess.run(["python", "-c", code, TABLES, name, folder], env=environment, check=True,
                   capture_output=True, timeout=300)
    return (Path(folder) / name).stat().st_size


def memory_file(size):
    """A memory file is not bound by the size of /dev/shm. Other programs can open it by this path."""
    handle = os.memfd_create("table")
    path = f"/proc/{os.getpid()}/fd/{handle}"
    record(f"memory file, write {size / 1e9:.0f} GB", lambda: write_file(path, size))
    record("memory file, read, 4 readers", lambda: parallel_read([Path(path)], 4, 5, 0))
    os.close(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=int, default=12)
    seconds = parser.parse_args().seconds

    for command in ("nproc; id -u; uname -r; free -m; df -h / /tmp /dev/shm /kaggle/working",
                    "cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes",
                    "ls -la /dev/fuse; which gcc curl zstd aria2c; mount | grep -i kaggle",
                    "find /kaggle/input -size +500M | head -40",
                    "pip install -q -U huggingface_hub hf_xet 2>&1 | tail -2; pip list 2>/dev/null | grep -iE 'hf.xet|huggingface'"):
        shell(command)

    from huggingface_hub import get_hf_file_metadata, hf_hub_url, list_repo_files
    source = hf_hub_url(*MODEL)
    details = get_hf_file_metadata(source)
    for connections in (1, 8, 16, 32, 64):
        record(f"Hugging Face, {connections} connections",
               lambda: range_requests(details.location, details.size, connections, seconds))

    small_table = next(name for name in list_repo_files(TABLES) if "IQ4_NL" in name and name.endswith(".ninfer"))
    for folder in ("/dev/shm/xet", "/tmp/xet"):
        record(f"hf_xet to {folder}", lambda: xet_download(folder, small_table))
        shell(f"rm -rf {folder}")

    for root in sorted({path.parents[-4] for path in Path("/kaggle/input").rglob("*") if path.is_file()}):
        files = sorted(path for path in root.rglob("*") if path.is_file() and path.stat().st_size > 500 * MIB)
        if not files:
            continue
        for shift, readers in enumerate((1, 8, 32, 64)):
            record(f"{root}, {readers} readers", lambda: parallel_read(files, readers, seconds, shift / 5))

    for folder in ("/tmp", "/kaggle/working"):
        path = Path(folder) / "disk-test"
        record(f"{folder}, write and sync", lambda: write_file(path, 6 * 1000 * MIB))
        for readers in (1, 8):
            record(f"{folder}, read past the cache, {readers} readers",
                   lambda: parallel_read([path], readers, seconds, 0, direct=True))
        path.unlink(missing_ok=True)

    memory_file(5200 * BLOCK)
    Path("speed_test.json").write_text(json.dumps(RESULTS, indent=1))


if __name__ == "__main__":
    main()
