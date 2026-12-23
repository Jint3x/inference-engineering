"""Start an OpenAI-compatible server, measure it with bench_client, and save the results.

Results go to results.json and server logs to log-<name>.txt, both in the current folder.
"""

import json
import os
import signal
import subprocess
import time
import traceback
import urllib.request

import bench_client

START = time.time()
MODELS = "/tmp/models"
RESULTS = {"runs": {}}


def say(*parts):
    print(f"[{time.time() - START:.0f} s]", *parts, flush=True)


def shell(command, limit=4000):
    done = subprocess.run(command, shell=True, text=True, capture_output=True)
    print("$", command[:200], "\n" + (done.stdout + done.stderr).strip()[-limit:], flush=True)
    return done.returncode


def fetch(repo, name):
    """Download one file from Hugging Face, or reuse the copy that is already there."""
    from huggingface_hub import hf_hub_download
    start = time.time()
    path = hf_hub_download(repo, name, local_dir=MODELS)
    size = os.path.getsize(path)
    say(f"have {name}: {size / 1e9:.1f} GB, {size / 1e6 / (time.time() - start):.0f} MB/s")
    return path


def save():
    with open("results.json", "w") as handle:
        json.dump(RESULTS, handle, indent=1)


class Server:
    def __init__(self, name, command, port, env=None):
        self.base = f"http://127.0.0.1:{port}"
        self.log_path = f"log-{name}.txt"
        self.start = time.time()
        with open(self.log_path, "w") as log:
            self.process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, env=os.environ | (env or {}), start_new_session=True)

    def wait(self, seconds):
        while time.time() - self.start < seconds:
            if self.process.poll() is not None:
                raise RuntimeError(f"server exited with {self.process.returncode}")
            try:
                urllib.request.urlopen(f"{self.base}/health", timeout=2)
                return round(time.time() - self.start, 1)
            except OSError:
                time.sleep(1)
        raise RuntimeError("server did not start in time")

    def stop(self):
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        except ProcessLookupError:
            self.process.wait()

    def log_tail(self, limit=2500):
        with open(self.log_path, errors="replace") as handle:
            return handle.read()[-limit:]


def measure(name, command, work, port=8080, env=None, startup=420):
    """Run one server setup. `work(base)` returns the measurements to store under `name`."""
    say(f"=== {name}: {' '.join(command)}")
    entry = RESULTS["runs"][name] = {"args": [os.path.basename(part) for part in command]}
    server = Server(name, command, port, env)
    try:
        entry["startup_s"] = server.wait(startup)
        bench_client.request(server.base, "Say hello.", 32)
        entry["gpu_mib_start"] = bench_client.gpu_memory()
        entry |= work(server.base)
        entry["gpu_mib_end"] = bench_client.gpu_memory()
        report(entry)
    except Exception as error:
        entry["error"] = repr(error)
        traceback.print_exc()
        print(server.log_tail(), flush=True)
    finally:
        server.stop()
        save()
    return entry


def report(entry):
    for part in ("prefill", "decode", "parallel"):
        for key, row in entry.get(part, {}).items():
            print("  ", part, key, {k: v for k, v in row.items() if k != "runs"}, flush=True)
    for key, row in entry.get("decode", {}).items():
        print("   text", key, repr(row["runs"][0]["text_start"]), flush=True)
    print("   memory", entry["gpu_mib_start"], entry["gpu_mib_end"], "startup", entry["startup_s"], flush=True)
