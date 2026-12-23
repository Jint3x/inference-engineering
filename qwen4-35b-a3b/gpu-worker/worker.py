"""Run queued experiments in one Kaggle GPU session.

Kaggle can keep a GPU run waiting for hours, so this notebook starts once and then takes its work
from `queue.txt` in the repository. A line added there while the session runs is picked up within
half a minute. Each line runs once, in order:

    <minutes allowed> <script, relative to this sub-project> [arguments]

A line `stop` ends the session. So does an empty queue after IDLE_MINUTES, to save GPU quota.
"""

import os

print(os.environ["KAGGLE_CONTAINER_NAME"], flush=True)  # The session ID, needed to stop this run.

import shlex
import signal
import subprocess
import sys
import time

REPO = "https://github.com/Jint3x/inference-engineering"
BRANCH = "claude/project-thread-3lkrfg"
CLONE = "/tmp/repo"
PROJECT = f"{CLONE}/qwen4-35b-a3b"
IDLE_MINUTES = 12
SESSION_MINUTES = 6 * 60
START = time.time()


# Kaggle can lose a session's log, so keep a copy next to the results. Experiments write to it too.
TEE = subprocess.Popen(["tee", "/kaggle/working/worker.log"], stdin=subprocess.PIPE)
os.dup2(TEE.stdin.fileno(), 1)
os.dup2(TEE.stdin.fileno(), 2)


def say(*parts):
    print(f"[worker {(time.time() - START) / 60:.1f} min]", *parts, flush=True)


def shell(command):
    done = subprocess.run(command, shell=True, text=True, capture_output=True)
    print("$", command[:100], "\n" + (done.stdout + done.stderr).strip()[-5000:], "\n", flush=True)


def queue():
    """Return the queued lines from the newest commit, or None if GitHub does not answer."""
    if not os.path.isdir(CLONE):
        command = ["git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, CLONE]
        done = subprocess.run(command, text=True, capture_output=True)
    else:
        command = f"git fetch -q --depth 1 origin {BRANCH} && git reset -q --hard FETCH_HEAD"
        done = subprocess.run(command, shell=True, cwd=CLONE, text=True, capture_output=True)
    if done.returncode:
        say("git failed:", done.stderr.strip()[-300:])
        return None
    with open(f"{PROJECT}/gpu-worker/queue.txt") as handle:
        lines = [line.strip() for line in handle]
    return [line for line in lines if line and not line.startswith("#")]


def run(number, line):
    minutes, script, *arguments = shlex.split(line)
    out = f"/kaggle/working/{number:02d}-{os.path.dirname(script).replace('/', '-')}"
    os.makedirs(out, exist_ok=True)
    say("start:", line)
    process = subprocess.Popen(
        [sys.executable, "-u", f"{PROJECT}/{script}", *arguments], cwd=out, start_new_session=True,
        env=os.environ | {"PYTHONPATH": f"{PROJECT}/bench"})
    try:
        code = process.wait(float(minutes) * 60)
    except subprocess.TimeoutExpired:
        code = "timeout"
    # Engines may leave helper processes behind that would hold GPU memory.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    say("end:", line, "->", code)
    shell("du -sh /tmp /dev/shm; free -g")


for check in [
    "nvidia-smi", "nvidia-smi topo -m; nvidia-smi topo -p2p r",
    "nvidia-smi -q | grep -iE 'gpu link info|power limit|ecc mode|bar1' -A6 | head -90",
    "nproc; lscpu | grep 'Model name'; free -g; df -h / /tmp /dev/shm /kaggle/working; ulimit -l",
    "ldd --version | head -1; python -V; nvcc --version | tail -2; gcc --version | head -1; which uv cmake ninja zstd",
    'python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"',
]:
    shell(check)

finished = 0
idle_since = time.time()
while time.time() - START < SESSION_MINUTES * 60:
    lines = queue()
    if lines is not None and len(lines) > finished:
        if lines[finished] == "stop":
            say("stop line reached")
            break
        try:
            run(finished + 1, lines[finished])
        except Exception as error:
            say("could not run", lines[finished], repr(error))
        finished += 1
        idle_since = time.time()
        continue
    if time.time() - idle_since > IDLE_MINUTES * 60:
        say("nothing queued, ending the session")
        break
    time.sleep(20)
say("done, lines run:", finished)
sys.stdout.flush()
for output in (1, 2):
    os.close(output)
TEE.stdin.close()
TEE.wait()
