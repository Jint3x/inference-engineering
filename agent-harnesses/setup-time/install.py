"""How long do the agents' tools take to install on Kaggle? Then pack them into a private dataset for restore.py."""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import json, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/opt/agent-tools")
APT = "postgresql redis-server sqlite3 golang-go rustc cargo ruby php-cli shellcheck tree"
PYTHON = "pytest pytest-asyncio pytest-xdist hypothesis ruff mypy black numpy pandas requests httpx flask fastapi uvicorn django sqlalchemy pydantic click beautifulsoup4"
NODE = "typescript tsx eslint prettier jest vitest @types/node express react react-dom vite"
os.environ.update(UV_CACHE_DIR="/tmp/uv-cache", npm_config_cache="/tmp/npm-cache", DEBIAN_FRONTEND="noninteractive")

STEPS = {
    "opencode": f"mkdir -p {ROOT}/bin /tmp/oc && curl -sSfL https://registry.npmjs.org/opencode-linux-x64/-/opencode-linux-x64-1.19.6.tgz | tar xz -C /tmp/oc && install -m 755 /tmp/oc/package/bin/opencode {ROOT}/bin/ && {ROOT}/bin/opencode --version",
    "python 3.10 to 3.12": f"UV_PYTHON_INSTALL_DIR={ROOT}/python uv python install -q 3.10 3.11 3.12; ls {ROOT}/python | head -4",
    "python packages": f"uv venv -q --seed {ROOT}/venv && uv pip install -q --python {ROOT}/venv/bin/python {PYTHON} && {ROOT}/venv/bin/pytest --version",
    "node packages": f"mkdir -p {ROOT}/node && cd {ROOT}/node && npm init -y >/dev/null && npm i --silent --no-audit --no-fund {NODE} && node_modules/.bin/tsc --version",
    "apt packages": f"apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq --download-only {APT} >/dev/null 2>&1; mkdir -p {ROOT}/debs && cp /var/cache/apt/archives/*.deb {ROOT}/debs/; echo downloaded; apt-get install -y -qq {APT} >/dev/null 2>&1; go version && rustc --version && psql --version",
}
start, seconds = time.time(), {}


def run(name, command):
    began = time.time()
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
    seconds[name] = round(time.time() - began, 1)
    print(f"{name}: {seconds[name]} s, exit {done.returncode}\n  {(done.stdout + done.stderr).strip()[-400:]}", flush=True)


run("already on the machine", "node --version; python3 --version; uv --version; git --version; gcc --version | head -1; rg --version | head -1")
began = time.time()
with ThreadPoolExecutor() as pool:
    list(pool.map(lambda step: run(*step), STEPS.items()))
seconds["all at once"] = round(time.time() - began, 1)
run("size", f"du -sh {ROOT} {ROOT}/*; find {ROOT} | wc -l")
Path("/tmp/pack").mkdir()
run("pack", f"apt-get install -y -qq zstd >/dev/null 2>&1; tar c -C / opt/agent-tools | zstd -q -T0 -3 -o /tmp/pack/agent-tools.tar.zst; ls -la /tmp/pack")
import logging
import kagglehub
logging.getLogger("kagglehub").setLevel(logging.ERROR)
os.environ["TQDM_DISABLE"] = "1"
began = time.time()
kagglehub.dataset_upload("jint3x/agent-tools", "/tmp/pack", version_notes="OpenCode 1.19.6, Python 3.10 to 3.12, Python, Node and apt packages")
seconds["upload"] = round(time.time() - began, 1)
Path("/kaggle/working/seconds.json").write_text(json.dumps(seconds, indent=1))
print(json.dumps(seconds), flush=True)
