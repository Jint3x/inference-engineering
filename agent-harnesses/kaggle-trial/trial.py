"""Run Claude Code and OpenCode against a model served on the same machine, and save what the agents did.

On Kaggle this file is the whole notebook. Anywhere else:

    python3 trial.py --engine DIR_WITH_LLAMA_SERVER --models DIR --harnesses DIR --out DIR

Each agent gets a fresh folder per task, an environment without the machine's variables, and, when the machine
allows it, its own unprivileged user. Hidden checks run after the agent has stopped.
"""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import argparse, io, json, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

CONTEXT = 65536
MODELS = {
    "lfm3": ("LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf", ["--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1"]),
    "minicpm5": ("openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf", ["--temp", "1.0", "--top-p", "0.95"]),
}
NPM = {"claude": ("@anthropic-ai/claude-code-linux-x64", "2.1.357"), "opencode": ("opencode-linux-x64", "1.19.6")}
AGENT_UID = 12345
START = time.time()

TASKS = {
    "fix-bug": {
        "prompt": "Running `python3 test_stats.py` fails. Find the bug in stats.py, fix it, and run the test again to confirm. Do not change the test.",
        "files": {
            "stats.py": "def median(values):\n    ordered = sorted(values)\n    middle = len(ordered) // 2\n    if len(ordered) % 2:\n        return ordered[middle]\n    return (ordered[middle] + ordered[middle + 1]) / 2\n",
            "test_stats.py": "from stats import median\n\nassert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\nprint('ok')\n",
        },
        "check": "from stats import median\nassert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\nassert median([10, 20]) == 15\n",
    },
    "write-function": {
        "prompt": "Create durations.py with a function parse_duration(text) that turns strings such as '1h30m', '45s' or '2h5s' into a number of seconds (int). Units are h, m and s. Raise ValueError for an empty string or anything malformed, such as '5x' or 'h3'. Test it before you finish.",
        "files": {},
        "check": "from durations import parse_duration as p\nassert p('1h30m') == 5400 and p('45s') == 45 and p('2h5s') == 7205\nfor bad in ('', '5x', 'h3', '10'):\n    try:\n        p(bad)\n    except ValueError:\n        continue\n    raise AssertionError(bad)\n",
    },
    "read-logs": {
        "prompt": "The folder logs/ has one file per service. Count the lines with level ERROR in each file and write errors.json, an object that maps each file name without .log to its count.",
        "files": {
            "logs/api.log": "".join(f"{i:03d} {'ERROR timeout' if i % 7 == 0 else 'INFO ok'}\n" for i in range(1, 60)),
            "logs/worker.log": "".join(f"{i:03d} {'ERROR retry' if i % 11 == 0 else 'WARN last ERROR cleared' if i % 5 == 0 else 'INFO ok'}\n" for i in range(1, 60)),
            "logs/mail.log": "".join(f"{i:03d} INFO sent\n" for i in range(1, 20)),
        },
        "check": "import json\nassert json.load(open('errors.json')) == {'api': 8, 'worker': 5, 'mail': 0}\n",
    },
}


def say(*parts):
    print(f"[{time.time() - START:6.0f}s]", *parts, flush=True)


def shell(command, seconds=40):
    try:
        done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=seconds, stdin=subprocess.DEVNULL)
        return done.returncode, (done.stdout + done.stderr).strip()[-900:]
    except subprocess.TimeoutExpired:
        return "timeout", ""


def probe():
    """What the machine lets an agent do. Only the names of variables are recorded, never their values."""
    checks = {
        "user": "id -u; cat /etc/os-release | head -2; uname -r",
        "machine": "nproc; free -g | sed -n 2p; df -h /tmp /kaggle/working 2>/dev/null",
        "tools": "which git node npm python3 gcc docker podman bwrap tmux rg unshare setpriv",
        "capabilities": "grep -E 'CapEff|Seccomp:|NoNewPrivs' /proc/self/status",
        "unshare network and mounts": "unshare -m -n true && echo allowed",
        "user namespace": "unshare -U -r true && echo allowed",
        "chroot": "chroot / true && echo allowed",
        "other user": f"setpriv --reuid {AGENT_UID} --regid {AGENT_UID} --clear-groups id -u",
        "install a package": "(apt-get update -qq && apt-get install -y -qq bubblewrap) >/dev/null 2>&1; which bwrap && bwrap --ro-bind / / --unshare-net true && echo bwrap works",
        "internet": "for u in https://registry.npmjs.org/opencode-ai https://github.com https://huggingface.co https://pypi.org/simple/pip/; do curl -s -m 10 -o /dev/null -w \"$u %{http_code}\\n\" $u; done",
    }
    found = {name: shell(command, 120) for name, command in checks.items()}
    found["variable names"] = sorted(name for name in os.environ if "KAGGLE" in name or "TOKEN" in name)
    return found


def fetch_harnesses(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (package, version) in NPM.items():
        if (folder / name).exists():
            continue
        url = f"https://registry.npmjs.org/{package}/-/{package.split('/')[-1]}-{version}.tgz"
        with urllib.request.urlopen(url, timeout=120) as reply:
            archive = tarfile.open(fileobj=io.BytesIO(reply.read()))
        binary = max((m for m in archive if m.isfile()), key=lambda m: m.size)
        (folder / name).write_bytes(archive.extractfile(binary).read())
        (folder / name).chmod(0o755)
        say("fetched", package, version, f"{binary.size / 1e6:.0f} MB")


def metrics(port):
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    rows = dict(line.rsplit(" ", 1) for line in text.splitlines() if line and not line.startswith("#"))
    names = {"prompt_tokens": "prompt_tokens_total", "prompt_seconds": "prompt_seconds_total",
             "new_tokens": "tokens_predicted_total", "new_seconds": "tokens_predicted_seconds_total"}
    return {ours: float(rows[f"llamacpp:{theirs}"]) for ours, theirs in names.items()}


def as_agent(home, extra):
    """The start of a command that runs without this machine's variables and, as root, as another user."""
    user = ["setpriv", "--reuid", str(AGENT_UID), "--regid", str(AGENT_UID), "--clear-groups"] if os.getuid() == 0 else []
    return [*user, "env", "-i", "PATH=/usr/local/bin:/usr/bin:/bin", f"HOME={home}", "LANG=C.UTF-8", *(f"{k}={v}" for k, v in extra.items())]


def claude_command(binary, home, prompt, port):
    tools = "Bash,Read,Edit,Write"
    start = as_agent(home, {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}", "ANTHROPIC_AUTH_TOKEN": "local", "ANTHROPIC_MODEL": "local",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "local", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0", "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "8192", "API_TIMEOUT_MS": "1800000"})
    return [*start, binary, "-p", prompt, "--output-format", "stream-json", "--verbose", "--tools", tools, "--allowedTools", tools]


def opencode_command(binary, home, prompt, port):
    config = {
        "$schema": "https://opencode.ai/config.json", "model": "local/local", "small_model": "local/local",
        "autoupdate": False, "share": "disabled",
        "provider": {"local": {
            "npm": "@ai-sdk/openai-compatible", "name": "local",
            "options": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": "local", "timeout": 1800000},
            "models": {"local": {"name": "local", "limit": {"context": CONTEXT, "output": 8192}}}}}}
    folder = home / ".config/opencode"
    folder.mkdir(parents=True)
    (folder / "opencode.json").write_text(json.dumps(config))
    return [*as_agent(home, {"OPENCODE_DISABLE_MODELS_FETCH": "1"}), binary, "run", "--auto", "--format", "json", "--title", "trial", prompt]


def run_task(harness, binary, task_name, work, out, minutes, port):
    task = TASKS[task_name]
    base = work / f"{harness}-{task_name}"
    shutil.rmtree(base, ignore_errors=True)
    folder, home = base / "repo", base / "home"
    folder.mkdir(parents=True)
    home.mkdir()
    for name, text in task["files"].items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    command = {"claude": claude_command, "opencode": opencode_command}[harness](str(binary), home, task["prompt"], port)
    if os.getuid() == 0:
        subprocess.run(["chown", "-R", f"{AGENT_UID}:{AGENT_UID}", base], check=True)
    before, began, timed_out = metrics(port), time.time(), False
    with open(out / f"{harness}-{task_name}.jsonl", "w") as trace, open(out / f"{harness}-{task_name}.err", "w") as errors:
        agent = subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL, stdout=trace, stderr=errors, start_new_session=True)
        try:
            agent.wait(minutes * 60)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(agent.pid, 9)
            agent.wait()
    seconds = time.time() - began
    if timed_out:
        time.sleep(5)  # the server needs a moment to drop the abandoned request
    used = {name: round(value - before[name], 1) for name, value in metrics(port).items()}
    check = subprocess.run([*as_agent(home, {}), sys.executable, "-c", "import sys; sys.path.insert(0, '')\n" + task["check"]],
                           cwd=folder, capture_output=True, text=True, timeout=60)
    row = {"harness": harness, "task": task_name, "solved": check.returncode == 0, "seconds": round(seconds), "timed_out": timed_out,
           "exit_code": agent.returncode, **used, "tool_calls": count_tool_calls(out / f"{harness}-{task_name}.jsonl")}
    if check.returncode:
        row["check"] = check.stderr.strip().splitlines()[-1:]
    if harness == "opencode":
        export_session(binary, home, folder, out / f"opencode-{task_name}-export.json")
    return row


def count_tool_calls(path):
    count = 0
    for line in path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "assistant":
            count += sum(block.get("type") == "tool_use" for block in event["message"]["content"])
        count += event.get("type") == "tool_use"
    return count


def export_session(binary, home, folder, target):
    base = [*as_agent(home, {}), str(binary)]
    listed = subprocess.run([*base, "session", "list", "--format", "json"], cwd=folder, capture_output=True, text=True, timeout=60)
    try:
        session = json.loads(listed.stdout)[0]["id"]
        with open(target, "w") as file:
            subprocess.run([*base, "export", session], cwd=folder, stdout=file, stderr=subprocess.DEVNULL, timeout=60)
    except (ValueError, LookupError):
        say("no session to export", listed.stderr[-300:])


def run_model(name, port, server_binary, work, options):
    path, settings = MODELS[name]
    model, out = options.models / f"{name}.gguf", options.out / name
    model.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    if not model.exists():
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", model, f"https://huggingface.co/{path}"], check=True)
        say("downloaded", name)
    server = subprocess.Popen([server_binary, "-m", model, "-t", "4", "-c", str(CONTEXT), "-np", "1", "--jinja", "--metrics", "--port", str(port), *settings],
                              stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT)
    try:
        while shell(f"curl -s -m 2 http://127.0.0.1:{port}/health | grep -q ok")[0]:
            if server.poll() is not None:
                raise RuntimeError("the model server stopped")
            time.sleep(1)
        say(name, "server ready")
        for task_name in TASKS:
            for harness in NPM:
                if options.only and not {harness, f"{harness}:{task_name}"} & set(options.only):
                    continue
                row = {"model": name, **run_task(harness, options.harnesses / harness, task_name, work, out, options.minutes, port)}
                with open(options.out / "results.jsonl", "a") as file:
                    file.write(json.dumps(row) + "\n")
                say(json.dumps(row))
    finally:
        server.terminate()
        server.wait()


def main():
    kaggle = Path("/kaggle/working").exists()
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--models", type=Path, default=Path("/tmp/work/models"), help="folder with NAME.gguf, missing ones are downloaded")
    parser.add_argument("--use", nargs="*", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--harnesses", type=Path, default=Path("/tmp/work/harnesses"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/traces" if kaggle else "out"))
    parser.add_argument("--minutes", type=float, default=20, help="limit per task")
    parser.add_argument("--only", nargs="*", default=[], help="such as claude or claude:fix-bug")
    options, _ = parser.parse_known_args()
    options.harnesses = options.harnesses.resolve()  # the agents start in another folder

    work = Path("/tmp/work")
    work.mkdir(parents=True, exist_ok=True)
    options.out.mkdir(parents=True, exist_ok=True)
    found = probe()
    (options.out / "machine.json").write_text(json.dumps(found, indent=1))
    print(json.dumps(found, indent=1), flush=True)

    fetch_harnesses(options.harnesses)
    server_binary = work / "llama-server"
    shutil.copy(next((options.engine or Path("/kaggle/input")).rglob("llama-server")), server_binary)
    server_binary.chmod(0o755)
    for port, name in enumerate(options.use, start=8100):  # a reused port can stay blocked for a while
        try:
            run_model(name, port, server_binary, work, options)
        except Exception as error:
            say("FAILED", name, repr(error))
    say("done")


if __name__ == "__main__":
    main()
