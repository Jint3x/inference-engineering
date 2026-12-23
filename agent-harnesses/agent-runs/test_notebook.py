"""Test the job on a Kaggle CPU notebook with a stand-in for the model. MODE decides how it ends:

"limits": task 1 finishes, task 2 never would and is stopped by the task limit. The job then saves and exits.
"dies":   the notebook's process is killed in the middle.
"kaggle": nothing stops it until Kaggle's own time limit does.
"""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import io, subprocess, sys, tarfile, threading, time, urllib.request
from pathlib import Path

FILES, MODE = {}, "limits"  # filled in by build_test.py
BEGAN = time.time()
WORK = Path("/tmp/work")
OPENCODE = "https://registry.npmjs.org/opencode-linux-x64/-/opencode-linux-x64-1.19.6.tgz"
TASKS = [{"name": "short", "prompt": "Run these.\n$ echo hello > note.txt\n$ cat note.txt\n$ ls -la", "files": {"readme.txt": "x"}},
         {"name": "endless", "prompt": "Run these.\n$ echo first\n$ sleep 3000\n$ echo never", "files": {"readme.txt": "x"}}]


def start_server():
    server = subprocess.Popen([sys.executable, WORK / "stand_in_model.py", "8080"])
    time.sleep(2)
    return server, "http://127.0.0.1:8080/v1"


def main():
    WORK.mkdir(exist_ok=True)
    for name, text in FILES.items():
        (WORK / name).write_text(text)
    sys.path.insert(0, str(WORK))
    from names import run_name
    from run_agent import install_packages
    from run_job import run_job
    with urllib.request.urlopen(OPENCODE, timeout=120) as reply:
        archive = tarfile.open(fileobj=io.BytesIO(reply.read()))
    binary = Path("/usr/local/bin/opencode")
    binary.write_bytes(archive.extractfile(max((m for m in archive if m.isfile()), key=lambda m: m.size)).read())
    binary.chmod(0o755)
    install_packages(binary)
    run = run_name("stand-in", "opencode", f"test-{MODE}", 1)
    print("RUN", run, flush=True)
    if MODE == "dies":
        threading.Thread(target=lambda: (time.sleep(110), print("dying", flush=True), os._exit(1)), daemon=True).start()
    limits = {"task_minutes": 1.5, "notebook_minutes": 4} if MODE == "limits" else {"task_minutes": 30, "notebook_minutes": 40}
    run_job(run, "jint3x", {"model": "stand-in", "engine": None}, TASKS, start_server, binary, 32768, BEGAN, upload_minutes=0.6, **limits)
    print("left running:", subprocess.run("pgrep -af 'opencode|stand_in|sleep 3000'", shell=True, capture_output=True, text=True).stdout or "nothing", flush=True)
    print("left in the notebook's output:", [str(p) for p in Path("/kaggle/working").rglob("*") if p.is_file()], f"after {time.time() - BEGAN:.0f} s", flush=True)


main()
