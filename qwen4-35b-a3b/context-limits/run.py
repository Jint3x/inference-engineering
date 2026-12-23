"""Check a calculated context size: the largest windows that start, and what happens past the limit.

Q4_K_S on two T4 cards with NInfer-all. Nothing is filled with text: the engine reserves the whole
window of every request when it starts, so a server that starts has the memory it needs for them.
Run ../ninfer-all/run.py first in the same session: it downloads the engine and the models.
"""

import json
import re
import urllib.error
import urllib.request

from bench_client import fetch_long_text, gpu_memory
from server_runs import MODELS, RESULTS, Server, save, say

ENVIRONMENT = {"LD_LIBRARY_PATH": "/tmp/eng/deb13/usr/lib/x86_64-linux-gnu"}
TENSOR = ["--devices", "0,1", "--tensor-parallel"]
LAYERS = ["--devices", "0,1", "--prefill-chunk", "1024"]
NONE = ["--spec", "none"]
MTP = ["--spec", "mtp", "--draft-tokens", "3", "--draft-min-p", "0.5"]
MODEL_LIMIT = 1_048_576
# Name, options, requests at once, calculated window of each request.
CHECKS = [
    ("tensor-mtp3", TENSOR + MTP, 4, 72_000),
    ("tensor-none", TENSOR + NONE, 4, 105_000),
    ("layers-none", LAYERS + NONE, 4, 180_000),
    ("tensor-none", TENSOR + NONE, 8, 48_000),
    ("tensor-none", TENSOR + NONE, 1, 450_000),
]


def start(name, arguments, window, lanes):
    server = Server(name, [
        "/tmp/eng/ninfer/ninfer-serve", f"{MODELS}/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-ninfer-v3.ninfer",
        "--ngram-table", f"{MODELS}/Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer", "--kv-dtype", "int8",
        "--no-prefix-reuse", "--port", "8080", "--model-id", "m", "--log-level", "debug",
        "--max-context", str(window), "--max-concurrency", str(lanes), *arguments], 8080, ENVIRONMENT)
    try:
        server.wait(240)
    except RuntimeError:
        server.stop()
        return server, False
    return server, True


def fits(name, arguments, window, lanes):
    server, started = start(f"{name}-{lanes}x{window}", arguments, window, lanes)
    engine = re.findall(r"state \d+ MiB, snapshots \d+ MiB, workspace \d+ MiB|after startup [\d.]+ \w+|ERROR .*",
                        server.log_tail(200_000))
    entry = {"window": window, "started": started, "gpu_mib": gpu_memory() if started else None, "engine": engine}
    server.stop()
    RESULTS["runs"].setdefault(f"{name} x{lanes}", []).append(entry)
    save()
    print("  ", window, "starts" if started else "fails", entry["gpu_mib"], engine[:4], flush=True)
    return started


def largest_window(name, arguments, lanes, window):
    low, high = 0, MODEL_LIMIT + 1
    while high - low > 0.07 * high and high > 8192:
        window = min(window // 1024 * 1024, MODEL_LIMIT)
        if fits(name, arguments, window, lanes):
            low = window
        else:
            high = window
        if low == 0:
            window = int(high * 0.88)
        elif high > MODEL_LIMIT:
            window = int(low * 1.12)
        else:
            window = (low + high) // 2
    return low


def ask(base, prompt, tokens):
    """Return why the answer ended, or the server's error."""
    body = {"model": "m", "temperature": 0, "max_tokens": tokens,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    call = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(body).encode(),
                                  {"Content-Type": "application/json"})
    try:
        reply = json.load(urllib.request.urlopen(call, timeout=300))
        return {"finish_reason": reply["choices"][0]["finish_reason"], "usage": reply["usage"]}
    except urllib.error.HTTPError as error:
        return {"http_status": error.code, "body": error.read().decode(errors="replace")[:600]}
    except OSError as error:
        return {"connection_error": repr(error)}


for name, arguments, lanes, guess in CHECKS:
    say(f"=== {name}, {lanes} requests at once")
    window = largest_window(name, arguments, lanes, guess)
    say(f"largest window that started: {window} tokens each, {window * lanes} in total")

# The limit behaves the same with a small window, which is quick to reach.
say("=== past the limit, window of 4096 tokens")
server, started = start("past-the-limit", TENSOR + MTP, 4096, 4)
if started:
    text = fetch_long_text()
    RESULTS["runs"]["past the limit"] = answers = {
        "prompt too long": ask(server.base, text[:30_000], 64),
        "answer reaches the limit": ask(server.base, text[:12_000] + "\n\nContinue this story at length.", 8000),
        "request after that": ask(server.base, "Say hello.", 16)}
    for key, answer in answers.items():
        say(key, answer)
server.stop()
save()
say("finished")
