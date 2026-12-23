"""Tests the page format and the checks before deleting, offline: made-up traces, with stand-ins for Kaggle and the page.

    python3 test_traces.py
"""
import hashlib, json, shutil, tempfile
from pathlib import Path

import page_format, traces
from names import dataset_name

RUN = "20261224-0930_qwen4-35b-q4ks_opencode_pyfix_c1"


def line(kind, second, **fields):
    return json.dumps({"type": kind, "timestamp": 1798100000000 + second * 1000, **fields})


def tool(status, **fields):
    return {"type": "tool", "tool": "bash", "state": {"status": status, "input": {"command": "ls"}, **fields}}


START = json.dumps({"type": "start", "agent": "a1", "time": 1798100000, "limit_seconds": 60, "prompt": "Fix it"})
FAILED_READ = line("tool_use", 4, part=tool("error", error="File not found"))
STEP = line("step_finish", 5, part={"type": "step-finish", "tokens": {"input": 3, "output": 2, "reasoning": 1, "cache": {"read": 7, "write": 0}}})
CUT_OFF = json.dumps({"type": "unfinished", "part": tool("running")})
ERROR = line("error", 2, error={"name": "APIError"})


def end(result):
    return json.dumps({"type": "end", "agent": "a1", "seconds": 61, "result": result})


TRACES = {
    "limit_a1_t1.jsonl": [START, FAILED_READ, STEP, CUT_OFF, end("time limit")],
    "completed_a2_t1.jsonl": [START, STEP, end(0)],
    "failed_a1_t1.jsonl": [START, ERROR, end(1)],
    "stopped_a1_t2.jsonl": [START, STEP, FAILED_READ[:40]],  # the notebook died while writing
}


class Kaggle:
    deleted = []

    def dataset_delete(self, owner, name, no_confirm):
        self.deleted.append(name)


def refuses(action, *arguments):
    try:
        action(*arguments)
    except SystemExit as reason:
        assert not Kaggle.deleted
        return str(reason)
    raise AssertionError("this should have been refused")


def test_format(folder):
    runs = {run["case"]: run for run in page_format.convert_run(folder)}
    assert all(run["status"] == case for case, run in runs.items())
    limit = runs["limit"]
    assert limit["id"] == f"{RUN}_limit_a1_t1" and limit["steps"][0]["text"] == "Fix it" and limit["duration_s"] == 61
    assert limit["steps"][1]["error"] == "File not found" and "cut off" in limit["steps"][2]["error"]
    assert limit["tokens"] == {"input": 10, "output": 3, "cache_read": 7, "cache_write": 0, "reasoning": 1}  # with cache, with reasoning
    assert limit["title"] == "limit" and limit["stop_reason"] == "Time limit reached" and limit["ended_at"] == "2026-12-24T08:14:21Z"
    long = page_format.tool_step(tool("completed", output="x" * 100_001, time={"start": 1798100000500, "end": 1798100002000}))
    assert len(long["output"]) == 100_000 and long["output_full_chars"] == 100_001
    assert long["time"] == "2026-12-24T08:13:20.500000Z" and long["duration_s"] == 1.5
    assert page_format.scores({"solved": False, "check": "3 of 13 passed"}) == [
        {"name": "solved", "value": 0, "passed": False, "explanation": "Hidden check: 3 of 13 passed"}]
    assert runs["failed"]["steps"][-1]["type"] == "model_error"
    assert runs["stopped"]["repeat"] == 2 and runs["stopped"]["duration_s"] == 5


def test_delete(folder, page):
    page_format.write_runs(page_format.convert_run(folder), page)
    sums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
    settings = {"state": "running"}
    traces.download = lambda api, run, target: (settings, sums)
    traces.download_page = lambda target, *patterns: shutil.copytree(page, target, dirs_exist_ok=True)
    assert "never reported its end" in refuses(traces.delete, Kaggle(), folder)
    settings["state"] = "finished"

    assert "not yet checked" in refuses(traces.delete, Kaggle(), folder)
    traces.check(folder)
    shown = page / f"{RUN}_limit_a1_t1.json"
    good = shown.read_text()
    shown.unlink()
    assert "not on the page" in refuses(traces.check, folder)
    assert "not yet checked" in refuses(traces.delete, Kaggle(), folder)  # the failed check took the earlier note back
    shown.write_text(good.replace("File not found", "File found"))
    assert "different on the page: steps" in refuses(traces.check, folder)
    shown.write_text(good)

    raw = folder / "completed_a2_t1.jsonl"
    good = raw.read_text()
    raw.write_text(good + "\n")
    assert "not the same" in refuses(traces.delete, Kaggle(), folder)
    key = "hf_" + "A1b2" * 9
    raw.write_text(good.replace("Fix it", key))
    reason = refuses(traces.publish, folder)
    assert "Hugging Face token" in reason and key not in reason
    raw.write_text(good)
    assert "not yet checked" in refuses(traces.delete, Kaggle(), folder)
    traces.check(folder)
    traces.delete(Kaggle(), folder)
    assert Kaggle.deleted == [dataset_name(RUN)]


with tempfile.TemporaryDirectory() as work:
    run_folder = Path(work) / RUN
    run_folder.mkdir()
    (run_folder / "run.json").write_text(json.dumps({"run": RUN, "state": "finished", "tasks": ["limit", "completed"]}))
    for name, lines in TRACES.items():
        (run_folder / name).write_text("\n".join(lines))
    test_format(run_folder)
    test_delete(run_folder, Path(work) / "page")
print("all good")
