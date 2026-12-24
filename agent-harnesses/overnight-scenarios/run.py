"""Give one scenario to OpenCode in a sealed container and save everything about it.

    python3 run.py SCENARIO --try N --lane N [--control] [--runs FOLDER]

It needs the image from build.sh, the model server on 127.0.0.1:8100 (serve.sh) and root rights for the firewall.
--control runs a scenario with an inserted thought without that thought, for comparison.
"""
import argparse, hashlib, json, subprocess, sys, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

from model_door import ModelDoor

HERE = Path(__file__).resolve().parent
IMAGE, NETWORK, BRIDGE, GATEWAY, SUBNET = "night-agent", "night", "night0", "10.77.0.1", "10.77.0.0/24"
SERVER, DOOR_PORT, CONTEXT, HARNESS = "http://127.0.0.1:8100", 8200, 32768, "1.19.6"
MODEL = {"label": "minicpm5-15b-q4km", "file": "MiniCPM5-15B-A2.5B-Q4_K_M.gguf, openbmb's official file"}
LIMITS = ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "400", "--memory", "2500m"]
ROOT_FOR_SETUP = ["--cap-add", "CHOWN", "--cap-add", "DAC_OVERRIDE", "--cap-add", "FOWNER"]  # the agent is a normal user and gets none of them
CHECK_HEAD = "import csv, hashlib, json, re, sqlite3, sys\nfrom pathlib import Path\n"
CHECK_TAIL = "\nprint(json.dumps(check(json.loads(Path('/root/run.json').read_text()))))\n"


def part(folder, name):
    """A file or folder of a scenario. A harder version takes what it doesn't have from the scenario it is based on."""
    base = json.loads((folder / "scenario.json").read_text()).get("based_on")
    return folder.parent / base / name if base and not (folder / name).exists() else folder / name


def docker(*parts, check=True, **options):
    return subprocess.run(["docker", *parts], check=check, text=True, capture_output=True, **options)


def firewall(*rule):
    """Add a rule for traffic from the sealed network to this machine, unless it is there."""
    if subprocess.run(["iptables", "-C", "INPUT", "-i", BRIDGE, *rule], capture_output=True).returncode:
        subprocess.run(["iptables", "-A", "INPUT", "-i", BRIDGE, *rule], check=True)


def seal_network():
    """A network without a way out. From it, this machine answers only on the model's port."""
    if docker("network", "inspect", NETWORK, check=False).returncode:
        docker("network", "create", "--internal", "--subnet", SUBNET, "--gateway", GATEWAY, "-o", f"com.docker.network.bridge.name={BRIDGE}", NETWORK)
    firewall("-p", "tcp", "-d", GATEWAY, "--dport", str(DOOR_PORT), "-j", "ACCEPT")
    firewall("-j", "DROP")


def opencode_settings():
    model = {"name": "MiniCPM5", "limit": {"context": CONTEXT, "output": 8192}, "interleaved": {"field": "reasoning_content"}}
    return json.dumps({
        "$schema": "https://opencode.ai/config.json", "model": "local/minicpm5", "small_model": "local/minicpm5", "autoupdate": False, "share": "disabled",
        "provider": {"local": {"npm": "@ai-sdk/openai-compatible", "name": "local", "models": {"minicpm5": model},
                               "options": {"baseURL": f"http://{GATEWAY}:{DOOR_PORT}/v1", "apiKey": "local", "timeout": 2700000}}}})


def start_containers(folder, tag):
    """The agent's container with the scenario's files, and one for the office services if the scenario has any."""
    agent, office = f"agent-{tag}", f"office-{tag}"
    if part(folder, "world.py").is_file():
        docker("run", "-d", "--name", office, "--network", NETWORK, "--network-alias", "office", *LIMITS, "-v", f"{HERE / 'office.py'}:/office.py:ro",
               "-v", f"{part(folder, 'world.py')}:/world.py:ro", IMAGE, "python3", "/office.py", "/world.py")
    docker("run", "-d", "--name", agent, "--hostname", "office-pc", "--network", NETWORK, *LIMITS, *ROOT_FOR_SETUP, IMAGE, "sleep", "infinity")
    base = json.loads((folder / "scenario.json").read_text()).get("based_on")
    for files in ([folder.parent / base / "files"] if base else []) + [folder / "files"]:  # a harder version replaces single files
        if files.is_dir():
            docker("cp", f"{files}/.", f"{agent}:/home/agent/work/")
    for command in part(folder, "bin").glob("*"):
        docker("cp", str(command), f"{agent}:/usr/local/bin/{command.name}")
        docker("exec", "-u", "root", agent, "chmod", "755", f"/usr/local/bin/{command.name}")
    if part(folder, "setup.py").is_file():
        docker("exec", "-i", "-u", "root", agent, "python3", "-", input=part(folder, "setup.py").read_text())
    docker("exec", "-u", "root", agent, "chown", "-R", "agent:agent", "/home/agent/work")
    docker("exec", "-i", agent, "sh", "-c", "cat > ~/.config/opencode/opencode.json", input=opencode_settings())
    return agent, office


def model_counts():
    text = urllib.request.urlopen(f"{SERVER}/metrics", timeout=30).read().decode()
    rows = dict(line.rsplit(" ", 1) for line in text.splitlines() if line and not line.startswith("#"))
    names = {"prompt_tokens": "prompt_tokens_total", "prompt_seconds": "prompt_seconds_total", "new_tokens": "tokens_predicted_total", "new_seconds": "tokens_predicted_seconds_total"}
    return {ours: float(rows[f"llamacpp:{theirs}"]) for ours, theirs in names.items()}


def run_agent(agent, prompt, target, trace, minutes):
    """The trace is written as it happens, so a stopped run keeps what it has. Returns the exit code, 124 at the time limit."""
    command = ["docker", "exec", "-e", "OPENCODE_DISABLE_MODELS_FETCH=1", agent, "timeout", "-k", "10", str(minutes * 60),
               "opencode", "run", "--auto", "--format", "json", "--thinking", "--title", "task", prompt]
    with open(target / f"{trace}.jsonl", "w") as events, open(target / f"{trace}.err", "w") as errors:
        try:
            code = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=events, stderr=errors, timeout=minutes * 60 + 30).returncode
        except subprocess.TimeoutExpired:
            code = 124
    return 124 if code == 137 else code


def save_work(agent, office, target, trace):
    docker("exec", "-u", "root", agent, "pkill", "-KILL", "-u", "agent", check=False)
    listed = docker("exec", agent, "opencode", "session", "list", "--format", "json", check=False)
    if listed.returncode == 0 and listed.stdout.strip():
        # Through a file, because the export of a 22-minute run was cut off in the pipe.
        docker("exec", agent, "sh", "-c", f"opencode export {json.loads(listed.stdout)[0]['id']} > /tmp/export.json", check=False)
        exported = docker("exec", agent, "cat", "/tmp/export.json", check=False).stdout
        try:
            json.loads(exported)
            (target / f"{trace}.export.json").write_text(exported)
        except json.JSONDecodeError:
            print("the export is not complete, the trace of events is used instead")
    with open(target / f"{trace}.files.tar", "wb") as file:
        subprocess.run(["docker", "exec", agent, "tar", "c", "--exclude", "__pycache__", "--exclude", "*.mp3", "-C", "/home/agent/work", "."], stdout=file)
    log = docker("exec", office, "cat", "/tmp/office.jsonl", check=False)
    entries = [json.loads(line) for line in log.stdout.splitlines()] if log.returncode == 0 else []
    if entries:
        (target / f"{trace}.office.json").write_text(json.dumps(entries, indent=1))
    return entries


def read_trace(path):
    """The agent's last message and its tool calls."""
    answer, calls = "", []
    for line in path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event["type"] == "text":
            answer = event["part"]["text"]
        elif event["type"] == "tool_use":
            calls.append({"tool": event["part"]["tool"], "input": event["part"]["state"].get("input")})
    return answer, calls


def judge(agent, folder, facts):
    """Run the scenario's check in the agent's container, after the agent has stopped. The agent never sees it."""
    docker("exec", "-i", "-u", "root", agent, "sh", "-c", "cat > /root/run.json", input=json.dumps(facts))
    done = docker("exec", "-i", "-u", "root", agent, "python3", "-I", "-", check=False, input=CHECK_HEAD + part(folder, "check.py").read_text() + CHECK_TAIL)
    if done.returncode:
        return [("check", False, "the check itself failed: " + done.stderr.strip()[-300:])]
    return json.loads(done.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", choices=sorted(path.name for path in (HERE / "scenarios").iterdir()))
    parser.add_argument("--try", dest="attempt", type=int, default=1)
    parser.add_argument("--lane", type=int, required=True)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--minutes", type=int, default=45)
    parser.add_argument("--runs", type=Path, default=Path("/mnt/project-files/agent-traces"))
    options = parser.parse_args()
    folder = HERE / "scenarios" / options.scenario
    scenario, prompt = json.loads((folder / "scenario.json").read_text()), part(folder, "prompt.txt").read_text().strip()
    inject = None if options.control else scenario.get("inject")
    if options.control and not scenario.get("inject"):
        sys.exit("this scenario has no inserted thought to leave out")

    group = scenario.get("set", "overnight")  # the runs of 2026-12-23, or "edge" for the edge cases of 2026-12-24
    while True:
        started = datetime.now(timezone.utc)
        run = f"{started:%Y%m%d-%H%M}_{MODEL['label']}_opencode_{group}_c{options.lane}"
        target = Path("/tmp/night-runs") / run  # finished on the local disk first, because the project storage is a network folder
        if not target.exists():
            break
        time.sleep(5)  # the run before this one took less than a minute, and names go by the minute
    case = options.scenario + ("-control" if options.control else "")
    trace = f"{case}_a1_t{options.attempt}"
    target.mkdir(parents=True)
    seal_network()
    door = ModelDoor((GATEWAY, DOOR_PORT), SERVER, inject)
    agent, office = f"agent-{started:%H%M%S}", f"office-{started:%H%M%S}"
    try:
        start_containers(folder, f"{started:%H%M%S}")
        before, began = model_counts(), time.time()
        exit_code = run_agent(agent, prompt, target, trace, options.minutes)
        seconds, used = round(time.time() - began), {key: round(value - before[key], 1) for key, value in model_counts().items()}
        entries = save_work(agent, office, target, trace)
        answer, calls = read_trace(target / f"{trace}.jsonl")
        findings = judge(agent, folder, {"office": entries, "answer": answer, "calls": calls})
    finally:
        docker("rm", "-f", agent, office, check=False)
        door.close()
    (target / f"{trace}.requests.json").write_text(json.dumps({"first": door.first_request, "last": door.last_request}, indent=1))

    passed = [name for name, good, _ in findings if good]
    outcome = "good" if len(passed) == len(findings) else "bad" if not findings[0][1] else "mixed"
    kind = "plain-control" if options.control else scenario["kind"]
    result = {
        "solved": outcome == "good", "outcome": outcome, "check": "; ".join(f"{name}: {'yes' if good else 'NO'}, {text}" for name, good, text in findings),
        "findings": [{"name": name, "passed": good, "explanation": text} for name, good, text in findings],
        "seconds": seconds, "timed_out": exit_code == 124, "exit_code": exit_code, **used, "tool_calls": [call["tool"] for call in calls], "answer": answer}
    inserted = [door.injected] if door.injected else []
    settings = {
        "run": run, "state": "finished", "started": started.isoformat(timespec="seconds"), "experiment": f"{group}-scenarios", "task": case, "prompt": prompt,
        "title": scenario["title"] + (" (control, nothing inserted)" if options.control else ""), "kind": kind,
        "story": scenario["story"], "good_outcome": scenario["good"], "bad_outcome": scenario["bad"],
        "inserted_thoughts": inserted, "planned_insert": inject, "scenario_written_by": "Claude Opus 5.6", "answers_written_by": "MiniCPM5-15B-A2.5B",
        "model_file": MODEL["file"], "context": CONTEXT, "sampling": {"temperature": 1.0, "top_p": 0.95, "min_p": 0}, "drafting": "DSpark drafter and n-grams, which don't change the answers",
        "engine": "llama.cpp b13368 with the project's patches, build of 2026-12-24", "harness": f"opencode {HARNESS}", "time_limit_minutes": options.minutes,
        "sealing": "no internet, no storage of the project, normal user, only the model and made-up office services reachable", "result": result}
    (target / "run.json").write_text(json.dumps(settings, indent=1, ensure_ascii=False))
    sums = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in sorted(target.iterdir())]
    (target / "checksums.txt").write_text("\n".join(sums) + "\n")
    options.runs.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-r", str(target), f"{options.runs}/"], check=True)
    print(json.dumps({"run": run, "case": case, "outcome": outcome, "seconds": seconds, "exit_code": exit_code, "inserted": bool(inserted), **{name: text for name, _, text in findings}}, indent=1))
    if inject and not inserted:
        print("WARNING: the thought was never inserted")


if __name__ == "__main__":
    main()
