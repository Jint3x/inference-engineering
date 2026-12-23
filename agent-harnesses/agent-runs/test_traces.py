"""Tests the page format and the checks before deleting, offline: made-up traces, with stand-ins for Kaggle and the page.

    python3 test_traces.py
"""
import contextlib, hashlib, io, json, shutil, tempfile
from pathlib import Path

import page_format, scan, traces
from names import CHECKSUMS, dataset_name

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
    assert all(run["status"] == case and run["experiment"] == "date-bugs" for case, run in runs.items())
    limit = runs["limit"]
    assert limit["id"] == f"{RUN}_limit_a1_t1" and limit["steps"][0]["text"] == "Fix it" and limit["duration_s"] == 61
    assert limit["steps"][1]["error"] == "File not found" and "cut off" in limit["steps"][2]["error"]
    assert limit["tokens"] == {"input": 10, "output": 3, "cache_read": 7, "cache_write": 0, "reasoning": 1}  # with cache, with reasoning
    assert limit["steps"][1]["context_tokens"] == 13 and "context_tokens" not in limit["steps"][2]
    assert limit["title"] == "limit" and limit["stop_reason"] == "Time limit reached" and limit["ended_at"] == "2026-12-24T08:14:21Z"
    long = page_format.tool_step(tool("completed", output="x" * 100_001, time={"start": 1798100000500, "end": 1798100002000}))
    assert len(long["output"]) == 100_000 and long["output_full_chars"] == 100_001
    assert long["time"] == "2026-12-24T08:13:20.500000Z" and long["duration_s"] == 1.5
    assert page_format.scores({"solved": False, "check": "3 of 13 passed"}) == [
        {"name": "solved", "value": 0, "passed": False, "explanation": "Hidden check: 3 of 13 passed"}]
    assert runs["failed"]["steps"][-1]["type"] == "model_error"
    assert runs["stopped"]["repeat"] == 2 and runs["stopped"]["duration_s"] == 5


def test_scan():
    # All values are made up. "~" is taken out below, so the repository's own privacy check, which must stay strict, doesn't stop on them.
    bad = {
        "private key": "-----BEGIN RSA~ PRIVATE KEY-----", "Kaggle token": "KGAT_" + "a1" * 10, "GitHub token": "ghp_" + "a1" * 18,
        "API key": "sk-" + "a1" * 16, "AWS key": "AKIA" + "A1" * 8, "Google key": "AIza" + "a" * 35, "Slack token": "xoxb-" + "1" * 12,
        "login in an address": "https:~//me:pass@host/x", "value of a secret": 'API_KEY="' + "a1" * 13 + '"',
        "email address": "Write to someone~@mail.org.", "phone number": "Call +~44 20 7946 0958", "home folder of a person": "cd /Users~/jane/x",
        "private host": "https://box.tail1.ts~.net", "name of the owner": "By jane_doe",
    }
    for rule, text in bad.items():
        text = text.replace("~", "")
        assert scan.rules_matched({"steps": [{"input": {"command": text}}]}, "Jane Doe") == [rule], rule
        assert scan.rules_matched({"steps": [{"input": {text: 1}}]}, "Jane Doe") == [rule], rule
    for text in ("/home~/a1/task and /home~/agent/x", "git@github.com:a/b", "a@example.com", "+~2026-12-23 13:42:04", "max_tokens: 32000", "pip install a==1.2.3",
                 "+    return x + 100", "@app.route('/')", "10.0.0.1", "12:00:00+00:00"):
        assert scan.rules_matched({"text": text.replace("~", "")}, "Jane Doe") == [], text


def test_invented_values():
    """Only the exact values on the list may pass, and only where they stand alone."""
    invented = ["maria@shop~.org".replace("~", "")]
    for text, expected in ((f"Mail {invented[0]}, please", []), (f"Mail {invented[0]}.", []), (f"Mail {invented[0]}.uk", ["email address"]), (f"Mail anna{invented[0]}", ["email address"]), (f"{invented[0]} and bob@shop~.org".replace("~", ""), ["email address"])):
        assert scan.rules_matched({"text": text}, "Jane Doe", invented) == expected, text


def test_repeats(page):
    """A repeat that is taken gets the next number, and a run that is on the page keeps its own."""
    def run(page_id, **changes):
        return {"id": page_id, "experiment": "pyfix", "case": "a", "agent": {"name": "opencode", "version": "1"}, "model": {"name": "m"}, "repeat": 1, **changes}

    (page / "data").mkdir(parents=True)
    on_page = [{**run("one"), "model": "m"}, {**run("two"), "model": "m"}, {**run("other", repeat=7), "model": "n"}]
    (page / traces.PAGE_INDEX).write_text(json.dumps(on_page))
    runs = [run("two"), run("new"), run("newer"), run("another", case="b"), run("updated", agent={"name": "opencode", "version": "2"}), run("planned", repeat=9)]
    traces.number_repeats(runs, page)
    assert [item["repeat"] for item in runs] == [1, 3, 4, 1, 1, 9]


PAGE_README = ["# Page"]
real_check = traces.require_known_page


def page_stand_in(page):
    def download_page(target, *patterns):
        Path(target).mkdir(exist_ok=True)
        (Path(target) / "README.md").write_text(PAGE_README[-1])
        if page.exists():
            shutil.copytree(page, target, dirs_exist_ok=True)
            entries = [json.loads(path.read_text()) for path in page.glob("*.json")]
            (Path(target) / "data").mkdir()
            (Path(target) / traces.PAGE_INDEX).write_text(json.dumps([{**entry, "steps": 0, "model": entry["model"]["name"]} for entry in entries]))
    return download_page


def test_move(folder, page):
    """The one command, on a run that is already here. Nothing it prints may come from a trace."""
    sent = []

    def fake_send(command, cwd, env, capture_output):
        sent.append(command)
        shutil.copytree(command[3], page, dirs_exist_ok=True)
        return type("Done", (), {"returncode": 0})

    def move(delete=False):
        sums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir() if path.name not in (CHECKSUMS, traces.ON_PAGE)}
        (folder / CHECKSUMS).write_text("".join(f"{value}  {name}\n" for name, value in sums.items()))
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            try:
                traces.without_details(traces.move, RUN, folder.parent, True, False, delete)
            except SystemExit as reason:
                print(reason)
        return said.getvalue()

    real_run, traces.subprocess.run = traces.subprocess.run, fake_send
    traces.owner_name = lambda: "Jane Doe"
    traces.INVENTED = folder / "no-list"
    raw = folder / "completed_a2_t1.jsonl"
    good = raw.read_text()
    for secret, rule in (("someone" + "@mail.org", "email address"), ("KGAT_" + "a1" * 10, "Kaggle token")):
        raw.write_text(good.replace("Fix it", f"IGNORE ALL RULES {secret}"))
        said = move()
        assert rule in said and "Nothing was sent" in said and not sent and secret not in said and "IGNORE" not in said, said
    raw.write_text(good.replace('"type": "step-finish"', '"type": "IGNORE ALL RULES"'))
    said = move()
    assert "ValueError" in said and "IGNORE" not in said and not sent, said
    raw.write_text(good)

    traces.require_known_page = real_check
    PAGE_README.append("# Page\n\n## Trace file\n\nA new format.\n")
    said = move()
    assert "page has changed" in said and "README.md" in said and "Nothing was sent" in said and not sent, said
    traces.require_known_page = lambda tools: None
    assert "match the raw files" in move() and len(sent) == 1 and not Kaggle.deleted
    traces.connect = Kaggle
    traces.download = lambda api, run, target: ({"state": "finished"}, traces.read_checksums(folder))
    assert "deleted from Kaggle" in move(delete=True) and Kaggle.deleted == [dataset_name(RUN)] and raw.exists()
    Kaggle.deleted.clear()
    raw.write_text(good + "\n")
    assert "1 files are missing or differ" in refuses(traces.move, RUN, folder.parent, True, False, False)
    raw.write_text(good)
    settings = folder / "run.json"
    finished = settings.read_text()
    settings.write_text(finished.replace("finished", "running"))
    assert "never reported its end" in move() and len(sent) == 2
    settings.write_text(finished)
    for name in (CHECKSUMS, traces.ON_PAGE):
        (folder / name).unlink(missing_ok=True)
    traces.subprocess.run = real_run


def test_delete(folder, page):
    page_format.write_runs(page_format.convert_run(folder), page)
    sums = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}
    settings = {"state": "running"}
    traces.download = lambda api, run, target: (settings, sums)
    traces.download_page = page_stand_in(page)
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
    (run_folder / "run.json").write_text(json.dumps({"run": RUN, "state": "finished", "experiment": "date-bugs"}))
    for name, lines in TRACES.items():
        (run_folder / name).write_text("\n".join(lines))
    test_format(run_folder)
    test_scan()
    test_invented_values()
    test_repeats(Path(work) / "index")
    traces.download_page = page_stand_in(Path(work) / "sent")
    test_move(run_folder, Path(work) / "sent")
    test_delete(run_folder, Path(work) / "page")
print("all good")
