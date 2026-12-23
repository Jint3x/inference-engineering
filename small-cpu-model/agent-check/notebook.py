"""Run the agent-style tasks on three small models, on one Kaggle CPU machine. build_notebook.py adds the task files."""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import json, shutil, subprocess, sys, time, traceback, urllib.request
from pathlib import Path

FILES = {}  # filled in by build_notebook.py
OUT, WORK = Path("/kaggle/working"), Path("/tmp/work")
HF = "https://huggingface.co"
START = time.time()
TOTAL_MINUTES = 9 * 60

MODELS = {
    "lfm3-1.7b-qad-q4_0": {
        "file": "LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf",
        "settings": {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1}},
    "minicpm5-15b-a2.5b-q4_k_m": {
        "file": "openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        "settings": {"temperature": 1.0, "top_p": 0.95}},
    "nanbeige4.3-3b-q4_0": {
        "file": "Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-BF16.gguf", "quantize": "Q4_0",
        "settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"preserve_thinking": True}}},
}


def say(*parts):
    print(f"[{time.time() - START:6.0f}s]", *parts, flush=True)


def prepare(label, model):
    target = WORK / f"{label}.gguf"
    if target.exists():
        return target
    download = WORK / "download.gguf" if "quantize" in model else target
    subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", download, f"{HF}/{model['file']}"], check=True)
    if "quantize" in model:
        subprocess.run([WORK / "llama-quantize", download, target, model["quantize"], "4"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        download.unlink()
    return target


def check(label, model, repeat, port):
    """Each server gets its own port, because the last one can stay blocked for a while."""
    say("==", label, "repeat", repeat)
    path = prepare(label, model)
    left = TOTAL_MINUTES - (time.time() - START) / 60
    if left < 5:
        say("no time left")
        return
    log = open(WORK / "server.log", "w")
    server = subprocess.Popen([WORK / "llama-server", "-m", path, "-t", "4", "-c", "32768", "-np", "1", "--jinja", "--port", str(port)], stdout=log, stderr=subprocess.STDOUT)
    try:
        subprocess.run([sys.executable, WORK / "agent_check.py", f"http://127.0.0.1:{port}", label, OUT / f"repeat-{repeat}", "--settings", json.dumps(model["settings"]),
                        "--repeats", "1", "--first-repeat", str(repeat), "--deadline-minutes", str(left)], check=True)
    except subprocess.CalledProcessError:
        say((WORK / "server.log").read_text(errors="replace")[-2000:])
        raise
    finally:
        server.terminate()
        server.wait()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    lscpu = subprocess.run("lscpu; free -g", shell=True, capture_output=True, text=True).stdout
    (OUT / "lscpu.txt").write_text(lscpu)
    print(lscpu, flush=True)
    for name, text in FILES.items():
        (WORK / name).write_text(text)
    for name in ("llama-server", "llama-quantize"):
        shutil.copy(next(Path("/kaggle/input").rglob(name)), WORK / name)
        (WORK / name).chmod(0o755)
    runs = [(label, model, repeat) for repeat in (1, 2) for label, model in MODELS.items()]
    for port, (label, model, repeat) in enumerate(runs, start=8100):
        try:
            check(label, model, repeat, port)
        except Exception:
            say("FAILED", label, traceback.format_exc()[-2500:])
    say("done")


main()
