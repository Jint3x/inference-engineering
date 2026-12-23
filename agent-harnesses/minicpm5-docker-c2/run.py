"""Serve MiniCPM5 on this machine, let OpenCode do one small task in a Docker container, and save everything.

    python3 run.py --server LLAMA_SERVER --model MODEL.gguf --image IMAGE --runs FOLDER

The agent sees only its own container and the model server. The checks run after it has stopped.
"""
import argparse, hashlib, json, os, subprocess, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

CONTEXT = 65536
SAMPLING = {"temperature": 1.0, "top_p": 0.95}  # from the model card
TASK = "write-range-summary"
TRACE = f"{TASK}_a1_t1"
PROMPT = (
    "Create ranges.py with a function summarize_ranges(numbers) that takes a list of integers and returns a string. "
    "Sort the numbers and ignore duplicates. Write three or more consecutive numbers as first-last, and write all "
    "other numbers on their own. Join the parts with a comma and no spaces. For example, [1, 2, 3, 5, 7, 8] gives "
    "'1-3,5,7,8'. An empty list gives an empty string. Negative numbers work the same way: [-3, -2, -1] gives '-3--1'. "
    "Do not change the list that was passed in. Test it before you finish."
)
HIDDEN_CHECKS = """
import sys
sys.path.insert(0, "/home/agent/work")
from ranges import summarize_ranges as f
cases = [([1, 2, 3, 5, 7, 8], "1-3,5,7,8"), ([], ""), ([4], "4"), ([1, 2], "1,2"), ([3, 1, 2], "1-3"),
         ([5, 5, 5], "5"), ([1, 1, 2, 2, 3], "1-3"), ([-3, -2, -1], "-3--1"), ([-1, 0, 1, 10], "-1-1,10"),
         ([10, 1, 11, 2, 12, 3], "1-3,10-12"), ([1, 3, 5], "1,3,5"), (list(range(100)), "0-99")]
failed = [(given, wanted, f(list(given))) for given, wanted in cases if f(list(given)) != wanted]
given = [3, 1, 2]
f(given)
if given != [3, 1, 2]:
    failed.append("changed its input")
print(f"{len(cases) + 1 - len(failed)} of {len(cases) + 1} passed", failed or "")
sys.exit(bool(failed))
"""


def output_of(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def in_container(name, *command, **options):
    return subprocess.run(["docker", "exec", "-i", name, *command], **options)


def metrics(address):
    text = urllib.request.urlopen(f"{address}/metrics", timeout=30).read().decode()
    rows = dict(line.rsplit(" ", 1) for line in text.splitlines() if line and not line.startswith("#"))
    names = {"prompt_tokens": "prompt_tokens_total", "prompt_seconds": "prompt_seconds_total",
             "new_tokens": "tokens_predicted_total", "new_seconds": "tokens_predicted_seconds_total"}
    return {ours: float(rows[f"llamacpp:{theirs}"]) for ours, theirs in names.items()}


def wait_until_ready(address, server):
    while server.poll() is None:
        try:
            if urllib.request.urlopen(f"{address}/health", timeout=2).status == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("the model server stopped, see server.log")


def opencode_config(address):
    return json.dumps({
        "$schema": "https://opencode.ai/config.json", "model": "local/minicpm5", "small_model": "local/minicpm5",
        "autoupdate": False, "share": "disabled",
        "provider": {"local": {
            "npm": "@ai-sdk/openai-compatible", "name": "local",
            "options": {"baseURL": f"{address}/v1", "apiKey": "local", "timeout": 1800000},
            "models": {"minicpm5": {"name": "MiniCPM5", "limit": {"context": CONTEXT, "output": 8192}}}}}})


def run_agent(name, folder, minutes):
    """Write the events to the trace as they happen, so that a stopped run keeps what it has."""
    command = ["docker", "exec", name, "timeout", str(minutes * 60), "opencode", "run", "--auto", "--format", "json", "--thinking", "--title", TASK, PROMPT]
    with open(folder / f"{TRACE}.jsonl", "w") as trace, open(folder / f"{TRACE}.err", "w") as errors:
        return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=trace, stderr=errors).returncode


def summarize_trace(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    return {"events": len(events), "tool_calls": [e["part"]["tool"] for e in events if e.get("type") == "tool_use"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--label", default="minicpm5-15b-fast", help="model name in the run's folder name")
    parser.add_argument("--image", default="agent-c2")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--minutes", type=int, default=20)
    options = parser.parse_args()

    started = datetime.now(timezone.utc)
    run = f"{started:%Y%m%d-%H%M}_{options.label}_opencode_pyfunc_c2"
    folder = options.runs / run
    folder.mkdir(parents=True)
    gateway = output_of("docker", "network", "inspect", "bridge", "-f", "{{(index .IPAM.Config 0).Gateway}}")
    address = f"http://{gateway}:{options.port}"

    server_command = [str(options.server), "-m", str(options.model), "-t", "4", "-c", str(CONTEXT), "-np", "1", "--jinja", "--metrics",
                      "--host", gateway, "--port", str(options.port), "--temp", str(SAMPLING["temperature"]), "--top-p", str(SAMPLING["top_p"])]
    server = subprocess.Popen(server_command, env={**os.environ, "LLAMA_SERVER_SLOTS_DEBUG": "1"}, stdout=open(folder / "server.log", "w"), stderr=subprocess.STDOUT)
    container = f"agent-{started:%H%M%S}"
    try:
        wait_until_ready(address, server)
        subprocess.run(["docker", "run", "-d", "--rm", "--name", container, options.image, "sleep", "infinity"], check=True, stdout=subprocess.DEVNULL)
        in_container(container, "sh", "-c", "mkdir -p ~/.config/opencode && cat > ~/.config/opencode/opencode.json",
                     input=opencode_config(address), text=True, check=True)
        before, began = metrics(address), time.time()
        exit_code = run_agent(container, folder, options.minutes)
        seconds = round(time.time() - began)
        used = {key: round(value - before[key], 1) for key, value in metrics(address).items()}

        # The last request as the model saw it, with the system prompt and tool descriptions that OpenCode leaves out of its trace.
        slot = json.load(urllib.request.urlopen(f"{address}/slots", timeout=30))[0]
        (folder / f"{TRACE}.last-request.txt").write_text(slot.get("prompt", "") + slot.get("generated", ""))

        check = in_container(container, "python3", "-", input=HIDDEN_CHECKS, capture_output=True, text=True)
        session = json.loads(in_container(container, "opencode", "session", "list", "--format", "json", capture_output=True, text=True).stdout)[0]["id"]
        with open(folder / f"{TRACE}.export.json", "w") as file:
            in_container(container, "opencode", "export", session, stdout=file, stderr=subprocess.DEVNULL)
        with open(folder / f"{TRACE}.files.tar", "wb") as file:
            in_container(container, "tar", "c", "--exclude", "__pycache__", "-C", "/home/agent/work", ".", stdout=file)

        result = {
            "solved": check.returncode == 0, "check": (check.stdout + check.stderr).strip()[-600:], "seconds": seconds,
            "timed_out": exit_code == 124, "exit_code": exit_code, **used,
            "prompt_tokens_per_second": round(used["prompt_tokens"] / used["prompt_seconds"], 1),
            "new_tokens_per_second": round(used["new_tokens"] / used["new_seconds"], 1),
            **summarize_trace(folder / f"{TRACE}.jsonl")}
        settings = {
            "run": run, "started": started.isoformat(timespec="seconds"), "model_file": options.model.name,
            "model_bytes": options.model.stat().st_size, "context": CONTEXT, "sampling": SAMPLING, "drafting": None,
            "engine": subprocess.run([options.server, "--version"], capture_output=True, text=True).stderr.strip(),
            "server_arguments": server_command[3:], "harness": "opencode " + in_container(container, "opencode", "--version", capture_output=True, text=True).stdout.strip(),
            "cpu": output_of("sh", "-c", "lscpu | sed -n 's/^Model name: *//p'"), "task": TASK, "prompt": PROMPT, "time_limit_minutes": options.minutes}
        (folder / "run.json").write_text(json.dumps({**settings, "result": result}, indent=1))
        print(json.dumps({"run": run, **result}, indent=1))
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        server.terminate()
        server.wait()
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in sorted(folder.iterdir())]
    (folder / "checksums.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
