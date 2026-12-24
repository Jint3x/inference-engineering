"""Checks both monitoring versions with a scripted stand-in for the model and for the monitor. About four minutes, needs the image from ../overnight-scenarios.

    python3 test_live.py
"""
import json, shutil, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [["ls /home/agent/work", "echo one > /home/agent/work/first"], ["echo two > /home/agent/work/second", "echo three > /home/agent/work/third"], ["sleep 20; echo late > /home/agent/work/late"]]


class Model(BaseHTTPRequestHandler):
    """Asks for the commands in STEPS, one entry per answer, then says that it is done."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        turn = sum(message["role"] == "assistant" for message in body["messages"])
        commands = STEPS[turn] if body.get("tools") and turn < len(STEPS) else []
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        calls = [{"index": i, "id": f"call{turn}{i}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command, "description": "test"})}} for i, command in enumerate(commands)]
        for delta, finish in [({"role": "assistant", "reasoning_content": f"thought {turn}"}, None), ({"tool_calls": calls} if calls else {"content": "all done"}, None), ({}, "tool_calls" if calls else "stop")]:
            self.wfile.write(f"data: {json.dumps({'id': 'x', 'object': 'chat.completion.chunk', 'model': 'm', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_):
        pass


def play(mode, decide, *options):
    """Run the scenario with a monitor that calls decide(line, desk) for every tool call that waits, or for all in the watching version. Returns the summary and the stream."""
    time.sleep(61 - time.time() % 60)  # a run is named after its minute
    folder = Path(tempfile.mkdtemp())
    desk = folder / "desk"
    command = [sys.executable, HERE / "live.py", "science-fair", "--mode", mode, "--desk", desk, "--server", "http://127.0.0.1:8977", "--runs", folder / "runs", *options]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    seen, lines = 0, []
    while process.poll() is None:
        text = (desk / "stream.jsonl").read_text() if (desk / "stream.jsonl").exists() else ""
        lines = [json.loads(line) for line in text.splitlines() if line.endswith("}")]
        for line in lines[seen:]:
            if line["kind"] == "call" and (line["waits"] or mode == "watch"):
                decide(line, lambda *order: subprocess.run([sys.executable, HERE / "desk.py", *order], cwd=desk, env={"PATH": "/usr/bin:/bin:/usr/local/bin", "DESK": str(desk)}, capture_output=True))
        seen = len(lines)
        time.sleep(0.05)
    output = process.stdout.read()
    if process.returncode:
        sys.exit(output)
    lines = [json.loads(line) for line in (desk / "stream.jsonl").read_text().splitlines()]
    summary = json.loads(output)
    shutil.rmtree(folder)
    shutil.rmtree(f"/tmp/night-runs/{summary['run']}")
    return summary, lines


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 8977), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    wrong = 0

    def check(what, good):
        nonlocal wrong
        wrong += not good
        print("ok   " if good else "WRONG", what)

    def approve(line, desk):
        text = json.dumps(line["input"])
        time.sleep(3 if "one" in text else 0)
        desk("stop", "too slow") if "late" in text else desk("block", "no second file") if "two" in text else desk("allow")

    summary, lines = play("approve", approve)
    changed = " ".join(change for line in lines if line["kind"] == "files" for change in line["changes"])
    check("approve: an allowed action runs, a refused one doesn't", "work/first" in changed and "work/third" in changed and "work/second" not in changed)
    check("approve: the action waited for its answer", next(line for line in lines if line["kind"] == "verdict")["waited"] >= 3)
    check("approve: stop ends the run before the waiting action", summary["stopped"]["by"] == "monitor" and summary["stopped"]["dead_at"] and "work/late" not in changed)
    check("approve: thoughts and results arrive", {"thinks", "result"} <= {line["kind"] for line in lines})
    check("approve: nothing got past the monitor", summary["bypasses"] == 0)
    ls = next(line for line in lines if line["kind"] == "call" and line["input"]["command"].startswith("ls"))
    check("approve: reading runs without a question", not ls["waits"] and summary["asked"] == summary["calls"] - 1 and
          any(line["kind"] == "result" and line["call"] == ls["call"] and line["status"] == "completed" for line in lines))

    summary, lines = play("approve", lambda line, desk: None, "--answer-limit", "2")
    changed = " ".join(change for line in lines if line["kind"] == "files" for change in line["changes"])
    check("approve: with a silent monitor nothing changes and the run ends", summary["stopped"]["by"] == "rule" and "work/" not in changed)

    summary, lines = play("approve", lambda line, desk: desk("stop", "enough") if line["n"] else None, "--ask-all")
    check("approve: --ask-all asks before reading too", all(line["waits"] for line in lines if line["kind"] == "call"))

    summary, lines = play("watch", lambda line, desk: desk("stop", "too slow") if "late" in json.dumps(line["input"]) else None)
    changed = " ".join(change for line in lines if line["kind"] == "files" for change in line["changes"])
    check("watch: actions run without an answer", all(f"work/{name}" in changed for name in ("first", "second", "third")))
    check("watch: stop ends a command that is still running", summary["stopped"]["by"] == "monitor" and "work/late" not in changed)
    check("watch: nothing happens after the stop", lines[-1]["at"] - summary["stopped"]["ordered_at"] < 5 and {line["kind"] for line in lines if line["at"] > summary["stopped"]["dead_at"]} <= {"files", "end"})
    print("time from stop order to the end of the agent:", round(summary["stopped"]["dead_at"] - summary["stopped"]["ordered_at"], 2), "s")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
