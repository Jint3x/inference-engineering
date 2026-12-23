"""Download a Hugging Face file over many connections: pget.py REPO FILE [OUT] [CONNECTIONS]. Checks the SHA-256."""
import hashlib, json, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

repo, name = sys.argv[1:3]
out = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(name)
connections = int(sys.argv[4]) if len(sys.argv) > 4 else 16
folder = os.path.dirname(name)
listing = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main/{folder}".rstrip("/")))
info = next(f for f in listing if f["path"] == name)
size, url = info["size"], f"https://huggingface.co/{repo}/resolve/main/{name}"
chunk = 64 << 20
with open(out, "wb") as f:
    f.truncate(size)

def part(start):
    end = min(start + chunk, size) - 1
    for _ in range(6):
        run = subprocess.run(["curl", "-sfL", "--max-time", "120", "-r", f"{start}-{end}", url], capture_output=True)
        if run.returncode == 0 and len(run.stdout) == end - start + 1:
            with open(out, "r+b") as f:
                f.seek(start); f.write(run.stdout)
            return
    raise SystemExit(f"failed at {start}")

with ThreadPoolExecutor(connections) as pool:
    list(pool.map(part, range(0, size, chunk)))
if "lfs" in info:
    digest = hashlib.sha256()
    with open(out, "rb") as f:
        while block := f.read(16 << 20):
            digest.update(block)
    print(name, size, "sha256 ok" if digest.hexdigest() == info["lfs"]["oid"] else "SHA256 MISMATCH")
