"""How long does it take to get the packed tools from the attached dataset? Compare with install.py."""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import json, subprocess, time
from pathlib import Path

seconds = {}


def run(name, command):
    began = time.time()
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
    seconds[name] = round(time.time() - began, 1)
    print(f"{name}: {seconds[name]} s, exit {done.returncode}\n  {(done.stdout + done.stderr).strip()[-600:]}", flush=True)


run("look", "find /kaggle/input -maxdepth 5 | head -20; du -shL /kaggle/input")
pack = next(Path("/kaggle/input").rglob("agent-tools.tar*"))
if pack.is_file():
    run("read the pack", f"dd if={pack} of=/dev/null bs=4M 2>&1 | tail -1")
    run("unpack, already read once", f"(which zstd || (apt-get update -qq; apt-get install -y -qq zstd)) >/dev/null 2>&1; zstd -dc -T0 {pack} | tar x -C /")
else:
    run("copy the unpacked folder", f"cp -a {pack}/. / 2>&1 | tail -2")
run("install the apt packages", "dpkg -i /opt/agent-tools/debs/*.deb >/tmp/dpkg.log 2>&1; tail -2 /tmp/dpkg.log; go version; rustc --version; psql --version")
run("use them", "useradd a1; cd /tmp; setpriv --reuid a1 --regid a1 --clear-groups env HOME=/tmp bash -c '/opt/agent-tools/bin/opencode --version; /opt/agent-tools/venv/bin/pytest --version; /opt/agent-tools/node/node_modules/.bin/tsc --version; /opt/agent-tools/python/cpython-3.11*/bin/python3 --version'")
Path("/kaggle/working/seconds.json").write_text(json.dumps(seconds, indent=1))
print(json.dumps(seconds), flush=True)
