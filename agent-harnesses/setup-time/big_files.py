"""How fast can a notebook read a large attached dataset, compared with a download from Hugging Face?"""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import subprocess, time
from pathlib import Path

TABLE = "https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all/resolve/main/Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer"
files = sorted((p for p in Path("/kaggle/input").rglob("*") if p.is_file()), key=lambda p: -p.stat().st_size)
print("attached:", [(p.parts[-2], round(p.stat().st_size / 1e9, 1)) for p in files[:6]], flush=True)


def run(name, command):
    began = time.time()
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    print(f"{name}: {time.time() - began:.0f} s\n  " + "\n  ".join((done.stdout + done.stderr).strip().splitlines()[-4:]), flush=True)


big = [p for p in files if p.stat().st_size > 12e9][:2]
run("one reader, first 6 GB", f"dd if='{big[0]}' of=/dev/null bs=16M count=375 2>&1 | tail -1")
run("four readers, next 6 GB", " & ".join(f"dd if='{big[0]}' of=/dev/null bs=16M count=94 skip={375 + 94 * i} 2>&1 | tail -1" for i in range(4)) + " & wait")
run("another dataset, copied to /tmp, 6 GB", f"dd if='{big[-1]}' of=/tmp/copy bs=16M count=375 2>&1 | tail -1; rm /tmp/copy")
run("Hugging Face, one connection, 6 GB", f"curl -sSL -r 0-5999999999 -o /tmp/a -w '%{{speed_download}} bytes/s' {TABLE}; rm /tmp/a")
run("Hugging Face, eight connections, 6 GB", " & ".join(f"curl -sSL -r {i * 750_000_000}-{(i + 1) * 750_000_000 - 1} -o /tmp/p{i} {TABLE}" for i in range(8)) + " & wait; ls -l /tmp/p? | awk '{s+=$5} END {print s, \"bytes\"}'; rm /tmp/p?")
