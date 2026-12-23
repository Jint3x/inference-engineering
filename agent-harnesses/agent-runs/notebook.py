"""An agent run on Kaggle. build_notebook.py puts FILES and JOB into this code."""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import base64, io, sys, tarfile, time, urllib.request
from pathlib import Path

FILES, JOB = {}, {}  # filled in by build_notebook.py
BEGAN = time.time()
WORK = Path("/tmp/work")
OPENCODE = "https://registry.npmjs.org/opencode-linux-x64/-/opencode-linux-x64-1.19.6.tgz"


def install_opencode():
    with urllib.request.urlopen(OPENCODE, timeout=120) as reply:
        archive = tarfile.open(fileobj=io.BytesIO(reply.read()))
    binary = Path("/usr/local/bin/opencode")
    binary.write_bytes(archive.extractfile(max((m for m in archive if m.isfile()), key=lambda m: m.size)).read())
    binary.chmod(0o755)
    return binary


def main():
    for name, data in FILES.items():
        (WORK / name).parent.mkdir(parents=True, exist_ok=True)
        (WORK / name).write_bytes(base64.b64decode(data))
    sys.path.insert(0, str(WORK))
    import qwen4, tasks
    from names import run_name
    from run_agent import install_packages
    from run_job import run_job
    opencode = install_opencode()
    install_packages(opencode)
    run = run_name("qwen4-35b-q4ks", "opencode", JOB["task_set"], JOB["container"])
    print("RUN", run, flush=True)
    todo = [tasks.load(name, repeat) for name, repeat in JOB["tasks"]]
    run_job(run, "jint3x", qwen4.SETTINGS, todo, qwen4.start_server, opencode, qwen4.CONTEXT, BEGAN, model=qwen4.MODEL, sampling=qwen4.SAMPLING)
    print(f"ended after {time.time() - BEGAN:.0f} s", flush=True)


main()
