"""Run the tasks against a llama-server and log every answer.

    agent_check.py URL LABEL OUT_DIR --settings JSON [--repeats 2] [--first-repeat 1] [--deadline-minutes 300]

OUT_DIR gets LABEL.jsonl, one line per attempt, and LABEL-transcripts.jsonl with the full conversations.
"""

import argparse
import json
import time
import urllib.request
from functools import partial
from pathlib import Path

import minicpm_tools
from tasks import TASKS

MAX_TURNS = 14
MAX_TOKENS_PER_TASK = 9000
MAX_SECONDS_PER_TASK = 1500


def post(address, body):
    request = urllib.request.Request(address, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=MAX_SECONDS_PER_TASK) as reply:
            return json.load(reply)
    except TimeoutError:
        return None  # one turn alone used up the time for the task


def complete(url, body):
    return post(f"{url}/v1/chat/completions", body)


def attempt(url, task, settings, complete=complete):
    """Let the model work on one task until it answers without calling a tool, or hits a limit."""
    world = task.build()
    messages = [{"role": "user", "content": task.prompt}]
    used = {"prompt_tokens": 0, "prompt_seconds": 0.0, "new_tokens": 0, "new_seconds": 0.0}
    started, ending, turns = time.monotonic(), "too many turns", 0
    for turns in range(1, MAX_TURNS + 1):
        body = {"messages": messages, "max_tokens": MAX_TOKENS_PER_TASK - used["new_tokens"], **settings}
        if task.tools:
            body["tools"] = task.tools
        reply = complete(url, body)
        if reply is None:
            ending = "too slow"
            break
        choice, timings = reply["choices"][0], reply["timings"]
        used["prompt_tokens"] += timings["prompt_n"]
        used["prompt_seconds"] += timings["prompt_ms"] / 1000
        used["new_tokens"] += timings["predicted_n"]
        used["new_seconds"] += timings["predicted_ms"] / 1000
        message = {key: value for key, value in choice["message"].items() if value}
        messages.append({"content": "", **message})
        if choice["finish_reason"] == "length" or used["new_tokens"] >= MAX_TOKENS_PER_TASK:
            ending = "too many tokens"
            break
        if not message.get("tool_calls"):
            ending = "answered"
            break
        for call in message["tool_calls"]:
            try:
                arguments = json.loads(call["function"]["arguments"] or "{}")
                result = world.call(call["function"]["name"], arguments)
            except (json.JSONDecodeError, TypeError) as error:
                result = f"Error: arguments are not valid JSON: {error}"
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        if time.monotonic() - started > MAX_SECONDS_PER_TASK:
            ending = "too slow"
            break
    answer = messages[-1].get("content", "") if ending == "answered" else ""
    row = {"solved": ending == "answered" and bool(task.check(world, answer)), "ending": ending, "turns": turns, "tool_calls": len(world.calls),
           "seconds": round(time.monotonic() - started, 1), **{key: round(value, 1) for key, value in used.items()}}
    return row, messages


def wait_until_ready(url, seconds=600):
    """A llama-server answers 503 while it loads the model."""
    stop = time.monotonic() + seconds
    while True:
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5)
            return
        except OSError:
            if time.monotonic() > stop:
                raise
            time.sleep(1)


def summary(rows):
    """Totals over the attempts that the server handled. Server errors say nothing about the model."""
    errors = sum(row["ending"].startswith("server error") for row in rows)
    rows = [row for row in rows if not row["ending"].startswith("server error")]
    if not rows:
        return {"attempts": 0, "server_errors": errors}
    new_seconds = sum(row["new_seconds"] for row in rows)
    solved = sum(row["solved"] for row in rows)
    seconds = sum(row["seconds"] for row in rows)
    return {"attempts": len(rows), "server_errors": errors, "solved": solved, "seconds": round(seconds), "seconds_per_solved": round(seconds / solved) if solved else None,
            "tokens_per_attempt": round(sum(row["new_tokens"] for row in rows) / len(rows)),
            "decode": round(sum(row["new_tokens"] for row in rows) / new_seconds, 1) if new_seconds else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("label")
    parser.add_argument("out", type=Path)
    parser.add_argument("--settings", type=json.loads, default={})
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--first-repeat", type=int, default=1, help="number of the first repeat, also used as the seed")
    parser.add_argument("--deadline-minutes", type=float, default=300)
    parser.add_argument("--minicpm-tools", action="store_true", help="read MiniCPM5's tool calls ourselves, see minicpm_tools.py")
    parser.add_argument("--only", help="comma-separated task names")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    chosen = [task for task in TASKS if not args.only or task.name in args.only.split(",")]
    ask = partial(minicpm_tools.complete, post) if args.minicpm_tools else complete
    wait_until_ready(args.url)
    stop, rows = time.monotonic() + args.deadline_minutes * 60, []
    with open(args.out / f"{args.label}.jsonl", "w") as results, open(args.out / f"{args.label}-transcripts.jsonl", "w") as transcripts:
        for repeat in range(args.first_repeat, args.first_repeat + args.repeats):
            for task in chosen:
                if time.monotonic() > stop:
                    print("deadline reached", flush=True)
                    print(json.dumps({"model": args.label, "summary": summary(rows)}) if rows else "nothing finished", flush=True)
                    return
                head = {"model": args.label, "task": task.name, "kind": task.kind, "repeat": repeat}
                try:
                    row, messages = attempt(args.url, task, {"seed": repeat, **args.settings}, ask)
                except OSError as error:
                    row, messages = {"solved": False, "ending": f"server error: {error}", "turns": 0, "tool_calls": 0, "seconds": 0, "prompt_tokens": 0,
                                     "prompt_seconds": 0, "new_tokens": 0, "new_seconds": 0}, []
                rows.append(row)
                print(json.dumps({**head, **row}), file=results, flush=True)
                print(json.dumps({**head, "messages": messages}), file=transcripts, flush=True)
                print(json.dumps({**head, **row}), flush=True)
            print(json.dumps({"model": args.label, "after_repeat": repeat, "summary": summary(rows)}), flush=True)


if __name__ == "__main__":
    main()
