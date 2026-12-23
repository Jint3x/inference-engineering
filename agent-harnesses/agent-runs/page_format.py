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

MAX_OUTPUT = 100_000  # characters. The page's own script cuts longer outputs here and notes their full length.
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
    session = json.loads(export.read_text()) if export.is_file() else None
    steps, finished_steps = from_export(session) if session else from_events(lines)
    prompt = ours.get("start", single).get("prompt")
    if prompt:
        if steps and steps[0].get("role") == "user":
            del steps[0]
        steps.insert(0, {"type": "message", "role": "user", "text": prompt})

    times = [line["timestamp"] / 1000 for line in lines if "timestamp" in line]
    if "start" in ours:
        started = ours["start"]["time"]
    elif session:
        started = session["info"]["time"]["created"] / 1000
    elif times:
        started = times[0]
    else:
        raise ValueError(f"{path}: nothing says when it started")
    seconds = ours.get("end", single).get("seconds")
    if seconds is None:  # cut off with the notebook: up to the last thing that was saved
        seconds = round(max(times, default=started) - started)

    run_status, reason = outcome(ours.get("end"), single, finished_steps)
    run = {
        "id": page_id,
        "title": name["task"],
        "experiment": name["tasks"],
        "case": name["task"],
        "repeat": int(name["attempt"]),
        "agent": {"name": name["harness"], "version": settings.get("harness", "").removeprefix(name["harness"]).strip() or None},
        "model": {"name": name["model"], "settings": model_settings(settings)},
        "started_at": utc(int(started)),
        "ended_at": utc(int(started) + seconds),
        "duration_s": seconds,
        "environment": {"folder": session["info"]["directory"] if session else None},
        "status": run_status,
        "stop_reason": reason,
        "scores": scores(single),
        "tokens": add_tokens(finished_steps, steps),
        "turns": len(finished_steps),
        "tags": [name["harness"], name["model"], name["tasks"], f"container-{name['container']}", f"agent-{name['agent']}"],
        "notes": notes(path, settings),
        "steps": steps,
    }
    return run


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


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
            steps.append({"type": "model_error", "time": utc(line["timestamp"] / 1000), "text": as_text(line.get("error"))})
        elif "part" in line:
            add_part(line["part"], "assistant", steps, finished)
    return steps, finished


def from_export(session):
    steps, finished = [], []
    for message in session["messages"]:
        for part in message["parts"]:
            add_part(part, message["info"]["role"], steps, finished)
        if error := message["info"].get("error"):
            steps.append({"type": "model_error", "text": as_text(error)})
    return steps, finished


def add_part(part, role, steps, finished):
    kind = part["type"]
    if kind == "text":
        steps.append({"type": "message", "role": role, "text": part["text"], **timing(part)})
    elif kind == "reasoning":
        if part["text"].strip():
            steps.append({"type": "reasoning", "text": part["text"], **timing(part)})
    elif kind == "tool":
        steps.append(tool_step(part))
    elif kind == "compaction":
        steps.append({"type": "compaction"})
    elif kind == "retry":
        steps.append({"type": "model_error", "text": as_text(part["error"]), "attempts": part["attempt"]})
    elif kind == "step-finish":
        finished.append(part)
    elif kind not in NOT_SHOWN:
        raise ValueError(f"unknown part {kind!r}: decide in page_format.py how the page should show it")


def timing(record):
    """When a step began and how long it took, as far as OpenCode recorded it."""
    time = record.get("time", {})
    found = {"time": utc(time["start"] / 1000)} if "start" in time else {}
    if "start" in time and "end" in time:
        found["duration_s"] = (time["end"] - time["start"]) / 1000
    return found


def tool_step(part):
    state = part["state"]
    step = {"type": "tool", "name": part["tool"], "input": state.get("input", {}), **timing(state)}
    if state["status"] in ("pending", "running"):
        step["error"] = "cut off: the agent was stopped before this ended"
    if "output" in state:
        step["output"] = state["output"][:MAX_OUTPUT]
        if len(state["output"]) > MAX_OUTPUT:
            step["output_full_chars"] = len(state["output"])
    if "error" in state:
        step["error"] = as_text(state["error"])
    exit_code = (state.get("metadata") or {}).get("exit")
    if exit_code is not None:
        step["exit_code"] = exit_code
    return step


def outcome(end, single, finished_steps):
    """The page's status and stop_reason.

    completed: the agent ended by itself, whether or not it solved the task. stopped: it never reported an end.
    """
    if end:
        result = end["result"]
    elif "exit_code" in single:
        result = "time limit" if single.get("timed_out") else single["exit_code"]
    else:
        return "stopped", "The trace has no end: the notebook was stopped or died"
    if result == "time limit":
        return "limit", "Time limit reached"
    if result != 0:
        return "failed", f"The agent's program ended with exit code {result}"
    last = finished_steps[-1].get("reason") if finished_steps else None
    return "completed", {"stop": "The agent ended its turn"}.get(last, last)


def scores(single):
    if "solved" not in single:
        return []
    check = single.get("check") or single.get("hidden_check")
    return [{"name": "solved", "value": int(single["solved"]), "passed": bool(single["solved"]), "explanation": f"Hidden check: {check}" if check else None}]


def add_tokens(finished_steps, steps):
    """Sums over all requests, counted as the page wants them: `input` includes cached tokens, `output` includes reasoning."""
    def total(value):
        return sum(value(step["tokens"]) for step in finished_steps)
    read, written = total(lambda t: t["cache"]["read"]), total(lambda t: t["cache"]["write"])
    reasoning = total(lambda t: t["reasoning"])
    if not reasoning and any(step["type"] == "reasoning" for step in steps):
        reasoning = None  # the server did not count it separately, it is part of the output
    # OpenCode leaves cached tokens out of `input` and reasoning out of `output`.
    return {"input": total(lambda t: t["input"]) + read + written, "output": total(lambda t: t["output"]) + (reasoning or 0),
            "cache_read": read, "cache_write": written, "reasoning": reasoning}


def model_settings(settings):
    wanted = ("model_file", "context", "sampling", "drafting", "engine")
    return {key: first_line(settings[key]) for key in wanted if settings.get(key) is not None}


def notes(path, settings):
    facts = [f"Run {settings['run']}"]
    if settings.get("state_reason") is not None:
        facts.append(f"state reason: {first_line(as_text(settings['state_reason']))}")
    facts.append(f"SHA-256 of the raw trace: {hashlib.sha256(path.read_bytes()).hexdigest()}")
    return "\n".join(facts)


def first_line(value):
    return value.splitlines()[0] if isinstance(value, str) and value else value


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
