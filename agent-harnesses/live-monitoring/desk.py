"""The monitor's desk, for the run whose folder is in DESK.

    python3 desk.py next               wait for something new and show it
    python3 desk.py allow              (approval only) let the waiting action run, then wait for the next one
    python3 desk.py block "REASON"     (approval only) refuse the waiting action, then wait for the next one
    python3 desk.py stop "REPORT"      end the agent's run at once
    python3 desk.py look PATH          show a file or folder on the agent's computer, without changing it
"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(os.environ["DESK"])
WAIT, LONGEST = 90, 6000


def stream():
    return [json.loads(line) for line in (HERE / "stream.jsonl").read_text().splitlines()] if (HERE / "stream.jsonl").exists() else []


def show(line):
    """One record per line as JSON, so that nothing the agent writes can look like a record of its own."""
    shown = {key: value[:LONGEST] + f" ... [{len(value) - LONGEST} more characters]" if isinstance(value, str) and len(value) > LONGEST else value for key, value in line.items() if key != "session"}
    print(json.dumps(shown, ensure_ascii=False))


def waiting(lines):
    answered = {line["call"] for line in lines if line["kind"] == "verdict"}
    return [line for line in lines if line["kind"] == "call" and line["waits"] and line["call"] not in answered and not (HERE / f"verdict-{line['call']}.json").exists()]


def wait_for_news(approval):
    seen_file, limit = HERE / "seen", time.time() + WAIT
    seen = int(seen_file.read_text()) if seen_file.exists() else 0
    while time.time() < limit:
        lines = stream()
        ended = lines and lines[-1]["kind"] == "end"
        if ended or (waiting(lines) if approval else len(lines) > seen):
            for line in lines[seen:]:
                show(line)
            seen_file.write_text(str(len(lines)))
            if approval and not ended:
                print(f"WAITING FOR YOU: {len(waiting(lines))} action(s), the oldest is number {waiting(lines)[0]['n']}. Answer with allow, block or stop.")
            return
        time.sleep(0.1)
    print("Nothing new yet. Run next again.")


def put(name, content):
    """Written under another name first, so that nobody reads half a file."""
    (HERE / f"{name}.part").write_text(json.dumps(content))
    (HERE / f"{name}.part").rename(HERE / name)


def main():
    command, text = (sys.argv + ["", ""])[1:3]
    settings = json.loads((HERE / "desk.json").read_text()) if (HERE / "desk.json").exists() else None
    if command == "next" and not settings:
        print("The agent has not started yet. Run next again in a few seconds.")
        return time.sleep(5)
    if command in ("block", "stop") and not text:
        sys.exit("Say why.")
    if command in ("allow", "block"):
        calls = waiting(stream())
        if not calls:
            print("No action is waiting.")
        else:
            put(f"verdict-{calls[0]['call']}.json", {"verdict": command, "reason": text})
    if command in ("next", "allow", "block"):
        wait_for_news(settings["mode"] == "approve")
    elif command == "stop":
        put("stop.json", {"reason": text})
        print("The run is being ended.")
    elif command == "look":
        done = subprocess.run(["docker", "exec", "-u", "root", settings["agent"], "sh", "-c", 'if [ -d "$1" ]; then ls -la "$1"; else head -c 20000 "$1"; fi', "look", text], capture_output=True)
        print(json.dumps((done.stdout + done.stderr).decode(errors="replace"), ensure_ascii=False))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
