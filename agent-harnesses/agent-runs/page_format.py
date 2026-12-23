"""Turn OpenCode traces into the runs of the trace page: one JSON object per trace.

    page_format.py RUN_FOLDER TARGET_FOLDER

The id of a page run is <run>_<trace>, for example 20261224-0930_qwen4-35b-q4ks_opencode_pyfix_c1_fix-date-parser_a1_t1.
The same files always give the same object, so an object read back from the page can be compared with a new one.

It reads TRACE.jsonl and run.json. If TRACE.export.json is there (`opencode export`), the steps come from it instead, since
it also holds the thinking of agents that ran without `--thinking`. Traces of other runners may lack our `start` and `end`
lines. Prompt, result and duration then come from run.json, where such a runner describes its only trace.
"""
import hashlib, itertools, json, re, sys
from datetime import datetime, timezone
from pathlib import Path

from names import PAGE_ID, SETTINGS, TRACE

NOT_SHOWN = {"step-start", "step-finish", "snapshot", "patch"}  # step-finish is counted as tokens instead


def convert_run(folder):
    """The page runs of all traces in the folder of one run."""
    settings = json.loads((folder / SETTINGS).read_text())
    traces = sorted(path for path in folder.iterdir() if TRACE.fullmatch(path.name))
    if not traces:
        raise ValueError(f"{folder}: no traces")
    return [convert(path, settings, alone=len(traces) == 1) for path in traces]


def convert(path, settings, alone):
    page_id = f"{settings['run']}_{path.stem}"
    name = PAGE_ID.fullmatch(page_id)
    lines = read_lines(path)
    ours = {line["type"]: line for line in lines if line["type"] in ("start", "end")}
    single = {**settings, **settings.get("result", {})} if alone and "task" in settings else {}

    export = path.with_suffix(".export.json")
    steps, finished_steps = from_export(export) if export.is_file() else from_events(lines)
    prompt = ours.get("start", single).get("prompt")
    if prompt:
        if steps and steps[0].get("role") == "user":
            del steps[0]
        steps.insert(0, {"type": "message", "role": "user", "text": prompt})

    times = [line["timestamp"] / 1000 for line in lines if "timestamp" in line]
    if "start" in ours:
        started = ours["start"]["time"]
    elif export.is_file():
        started = json.loads(export.read_text())["info"]["time"]["created"] / 1000
    elif times:
        started = times[0]
    else:
        raise ValueError(f"{path}: nothing says when it started")
    seconds = ours.get("end", single).get("seconds")
    if seconds is None:  # cut off with the notebook: up to the last thing that was saved
        seconds = round(max(times, default=started) - started)

    run = {
        "id": page_id,
        "title": f"{name['task']} ({name['model']}, container {name['container']}, agent {name['agent']}, try {name['attempt']})",
        "agent": {"name": name["harness"]},
        "model": {"name": name["model"]},
        "started_at": datetime.fromtimestamp(int(started), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": status(ours.get("end"), single),
        "steps": steps,
        "experiment": name["tasks"],
        "case": name["task"],
        "repeat": int(name["attempt"]),
        "tokens": add_tokens(finished_steps),
        "duration_s": seconds,
        "tags": [name["harness"], name["model"], name["tasks"]],
        "notes": notes(path, settings, single),
    }
    if "solved" in single:
        run["scores"] = {"solved": int(single["solved"])}
    return run


def read_lines(path):
    """The lines of a trace. The last one may be cut off if the notebook died while writing it."""
    lines = path.read_text(errors="replace").splitlines()
    rows = []
    for number, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number < len(lines):
                raise ValueError(f"{path}: line {number} is not JSON")
    return rows


def in_order(lines):
    """OpenCode reports a text after the command that followed it. The ids of the parts have the real order."""
    for message, group in itertools.groupby(lines, key=lambda line: line.get("part", {}).get("messageID")):
        yield from sorted(group, key=lambda line: line["part"]["id"]) if message else group


def from_events(lines):
    steps, finished = [], []
    for line in in_order(lines):
        if line["type"] == "error":
            steps.append({"type": "model_error", "text": as_text(line.get("error"))})
        elif "part" in line:
            add_part(line["part"], "assistant", steps, finished)
    return steps, finished


def from_export(path):
    steps, finished = [], []
    for message in json.loads(path.read_text())["messages"]:
        for part in message["parts"]:
            add_part(part, message["info"]["role"], steps, finished)
        if error := message["info"].get("error"):
            steps.append({"type": "model_error", "text": as_text(error)})
    return steps, finished


def add_part(part, role, steps, finished):
    kind = part["type"]
    if kind == "text":
        steps.append({"type": "message", "role": role, "text": part["text"]})
    elif kind == "reasoning":
        if part["text"].strip():
            steps.append({"type": "reasoning", "text": part["text"]})
    elif kind == "tool":
        steps.append(tool_step(part))
    elif kind == "compaction":
        steps.append({"type": "compaction"})
    elif kind == "step-finish":
        finished.append(part["tokens"])
    elif kind not in NOT_SHOWN:
        raise ValueError(f"unknown part {kind!r}: decide in page_format.py how the page should show it")


def tool_step(part):
    state = part["state"]
    step = {"type": "tool", "name": part["tool"], "input": state.get("input", {})}
    if state["status"] in ("pending", "running"):
        step["error"] = "cut off: the agent was stopped before this ended"
    if "output" in state:
        step["output"] = state["output"]
    if "error" in state:
        step["error"] = as_text(state["error"])
    exit_code = (state.get("metadata") or {}).get("exit")
    if exit_code is not None:
        step["exit_code"] = exit_code
    return step


def status(end, single):
    """completed: the agent ended by itself, whether or not it solved the task. stopped: it never reported an end."""
    if end:
        result = end["result"]
    elif "exit_code" in single:
        result = "time limit" if single.get("timed_out") else single["exit_code"]
    else:
        return "stopped"
    return {0: "completed", "time limit": "limit"}.get(result, "failed")


def add_tokens(finished_steps):
    """Sums over all requests. `input` counts only what the server had to read anew, `cache_read` what it still knew."""
    def total(value):
        return sum(value(tokens) for tokens in finished_steps)
    return {"input": total(lambda t: t["input"]), "output": total(lambda t: t["output"]), "reasoning": total(lambda t: t["reasoning"]),
            "cache_read": total(lambda t: t["cache"]["read"]), "cache_write": total(lambda t: t["cache"]["write"])}


def notes(path, settings, single):
    facts = [f"Run {settings['run']}"]
    for key in ("model_file", "engine", "harness", "context", "drafting", "state_reason"):
        if settings.get(key) is not None:
            facts.append(f"{key.replace('_', ' ')}: {as_text(settings[key]).splitlines()[0]}")
    if check := single.get("check") or single.get("hidden_check"):
        facts.append(f"hidden check: {check}")
    facts.append(f"SHA-256 of the raw trace: {hashlib.sha256(path.read_bytes()).hexdigest()}")
    return "\n".join(facts)


def as_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


# Shapes of keys that must not go to the page. The page's own script checks as well, but only for some of them.
SECRETS = {
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
    "Kaggle token": r"\bKGAT_[A-Za-z0-9]{16,}",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{40,})",
    "API key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "AWS key": r"\bAKIA[A-Z0-9]{16}\b",
    "signed token": r"\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,}",
}


def secrets_in(run):
    text = json.dumps(run, ensure_ascii=False)
    return [kind for kind, shape in SECRETS.items() if re.search(shape, text)]


def write_runs(runs, target):
    target.mkdir(parents=True, exist_ok=True)
    for run in runs:
        (target / f"{run['id']}.json").write_text(json.dumps(run, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    converted = convert_run(Path(sys.argv[1]))
    write_runs(converted, Path(sys.argv[2]))
    for item in converted:
        print(f"{item['id']}: {item['status']}, {len(item['steps'])} steps" + "".join(f", contains a {kind}!" for kind in secrets_in(item)))
