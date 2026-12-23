"""What does a Kaggle container let an agent do? Runs many small checks and saves each answer.

Version 1 also tried Docker, Podman and udocker. Kaggle ended that run seconds after udocker tried runc, so those
checks were removed. Don't add them back."""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LANDLOCK = ""  # filled in by build.py
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("out")
WORK = Path("/tmp/check")
APT = "postgresql redis-server nginx php-cli ruby golang-go default-jdk-headless rustc cargo strace proot cron openssh-client dnsutils xvfb"

FACTS = {
    "limits": "nproc; cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max /sys/fs/cgroup/pids.max; ulimit -n; ulimit -u; free -m | sed -n 2p; df -h / /dev/shm /kaggle/working; mount | grep -E ' (/|/root|/home|/sys/fs/cgroup) '",
    "preinstalled": "python3 --version; node --version; gcc --version | head -1; cmake --version | head -1; git --version; for c in uv conda java go rustc ruby php R julia ffmpeg google-chrome chromium psql sqlite3 make tmux jq; do which $c >/dev/null && echo has $c || echo no $c; done; pip list 2>/dev/null | wc -l",
    "writable": "for d in / /etc /usr/local/bin /root $HOME /opt /srv /var/lib; do touch $d/.probe 2>/dev/null && { echo $d yes; rm $d/.probe; } || echo $d no; done; echo HOME=$HOME",
    "init system": "ps -p 1 -o comm=; systemctl is-system-running 2>&1 | head -1",
    "mount and network rules": "mount -t tmpfs none /mnt 2>&1 | tail -1; ip link add dummy0 type dummy 2>&1 | tail -1; ls /dev/kvm /dev/fuse 2>&1",
    "outgoing ports": "for t in github.com:22 github.com:443 1.1.1.1:53 deb.debian.org:80; do timeout 6 bash -c \"</dev/tcp/${t%:*}/${t#*:}\" 2>/dev/null && echo $t open || echo $t closed; done",
    "download speed": "curl -s -m 25 -o /dev/null -w '%{speed_download} bytes/s' -L https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf",
}
AFTER_INSTALL = {
    "c": "echo 'int main(){return 42;}' > c1.c && gcc c1.c -o c1 && ./c1; test $? = 42 && echo ran",
    "go": "mkdir -p gomod && cd gomod && echo 'package main\nfunc main(){println(\"ran\")}' > m.go && GOCACHE=/tmp/check/gocache HOME=/tmp/check go run m.go",
    "java": "echo 'class A{public static void main(String[] a){System.out.println(\"ran\");}}' > A.java && java A.java",
    "rust": "echo 'fn main(){println!(\"ran\")}' > r.rs && rustc r.rs -o r1 && ./r1",
    "ruby and php": "ruby -e 'puts :ran'; php -r 'echo \"ran\";'",
    "npm": "mkdir -p npmt && cd npmt && npm init -y >/dev/null && npm i --cache /tmp/check/npmcache left-pad >/dev/null 2>&1; node -e 'console.log(require(\"left-pad\")(\"ran\",5))'",
    "older python": "(which uv || pip install -q uv) >/dev/null; export UV_CACHE_DIR=/tmp/check/uv UV_PYTHON_INSTALL_DIR=/tmp/check/py; uv venv -q --python 3.9 v39 && uv pip install -q --python v39/bin/python 'django<4' pytest && v39/bin/python -c 'import sys,django;print(sys.version[:6],django.VERSION[:2])'",
    "postgres": "service postgresql start 2>&1 | tail -1; sleep 4; su postgres -c \"psql -tc 'select 40+2'\"",
    "redis": "(redis-server --port 6399 --daemonize yes >/dev/null); sleep 1; redis-cli -p 6399 ping",
    "web server": "(cd /tmp/check && python3 -m http.server 8455 >/dev/null 2>&1 & echo $! > web.pid); sleep 2; curl -s -o /dev/null -w '%{http_code}\\n' http://127.0.0.1:8455/; kill $(cat /tmp/check/web.pid)",
    "browser": "mkdir -p pw && cd pw && npm init -y >/dev/null && export npm_config_cache=/tmp/check/npmcache PLAYWRIGHT_BROWSERS_PATH=/tmp/check/browsers && npm i playwright >/dev/null 2>&1 && npx playwright install --with-deps chromium-headless-shell >pw.log 2>&1; node -e 'require(\"playwright\").chromium.launch().then(async b=>{const p=await b.newPage();await p.goto(\"https://example.com\");console.log(\"title:\",await p.title());await b.close()}).catch(e=>console.log(String(e).slice(0,400)))'",
    "strace": "strace -c true 2>&1 | head -3",
}
LOCK = f"{sys.executable} -I {WORK}/landlock.py"
CONNECT = "import socket,sys\ntry: socket.create_connection((sys.argv[1],int(sys.argv[2])),6); print(sys.argv[1:],\"connected\")\nexcept OSError as e: print(sys.argv[1:],e)"
ISOLATION = {
    "landlock version": f"{sys.executable} -I -c 'import sys;sys.path.insert(0,\"{WORK}\");import landlock;print(landlock.version())'",
    "landlock network": f"(python3 -m http.server 8466 >/dev/null 2>&1 & echo $! > web2.pid); sleep 1; for t in '127.0.0.1 8466' 'huggingface.co 443' 'github.com 22'; do setpriv --reuid 12345 --regid 12345 --clear-groups {LOCK} --connect 8466 --write /dev -- python3 -c '{CONNECT}' $t; done; kill $(cat web2.pid)",
    "landlock udp": f"{LOCK} --connect 8466 --write /dev -- dig +short +time=3 +tries=1 example.com @1.1.1.1 | head -2",
    "landlock files": f"mkdir -p ok; {LOCK} --write /tmp/check/ok --write /dev -- sh -c 'echo a > ok/a && echo inside yes; echo a > /tmp/outside 2>/dev/null && echo outside yes || echo outside refused'",
    "landlock with claude or node": f"{LOCK} --write /tmp/check --write /dev -- node -e 'fetch(\"https://github.com\").then(()=>console.log(\"reached\")).catch(e=>console.log(\"refused\",e.cause&&e.cause.code))'",
    "memory limit per agent": "prlimit --as=500000000 python3 -c 'bytearray(10**9)' 2>&1 | tail -1",
    "kaggle variables hidden from another user": "sleep 60 & P=$!; setpriv --reuid 12345 --regid 12345 --clear-groups cat /proc/$P/environ 2>&1 | wc -c; setpriv --reuid 12345 --regid 12345 --clear-groups ls /kaggle /root 2>&1 | head -5; kill $P",
}
results, start = {}, time.time()


def check(item, limit=240):
    name, command = item
    began = time.time()
    try:
        done = subprocess.run(["bash", "-c", command], cwd=WORK, capture_output=True, text=True, timeout=limit, stdin=subprocess.DEVNULL, errors="replace")
        answer = {"exit": done.returncode, "output": (done.stdout + done.stderr).strip()[-1500:]}
    except subprocess.TimeoutExpired:
        answer = {"exit": "timeout"}
    results[name] = {**answer, "seconds": round(time.time() - began, 1)}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print(f"[{time.time() - start:5.0f}s] ## {name} ({results[name]['seconds']}s, exit {answer['exit']})\n{answer.get('output', '')}", flush=True)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    (WORK / "landlock.py").write_text(LANDLOCK or Path("landlock.py").read_text())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, FACTS.items()))
        list(pool.map(check, ISOLATION.items()))
    check(("apt install", f"export DEBIAN_FRONTEND=noninteractive; apt-get update -qq 2>&1 | tail -2; apt-get install -y -qq {APT} 2>&1 | tail -2; which psql redis-server nginx php ruby go javac rustc strace"), 600)
    check(("landlock udp", ISOLATION["landlock udp"]))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(check, AFTER_INSTALL.items()))
    print("done", flush=True)


main()
