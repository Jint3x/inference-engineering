"""Two agents at once with a window of 200,000 tokens each: does it fit, and how fast is it?

Q4_K_S on two T4 cards with NInfer-all. The engine reserves the whole window of every request when it
starts, so a server that starts has the memory it needs, and nothing has to be filled to find out.
Run ../ninfer-all/run.py first in the same session: it downloads the engine and the models.
"""

import glob
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from bench_client import DECODE_PROMPTS, fetch_long_text, gpu_memory, public, request
from server_runs import MODELS, RESULTS, Server, save, say, shell

ENVIRONMENT = {"LD_LIBRARY_PATH": "/tmp/eng/deb13/usr/lib/x86_64-linux-gnu"}
WINDOW = 196 * 1024
AGENTS = 2
SMALLER_STEPS = [["--prefill-chunk", "1024"], ["--prefill-chunk", "512"]]
# Name -> drafting options, ways to fit the window from fastest to smallest, tokens read before answering.
SETUPS = {
    "none": (["--spec", "none"], [[], *SMALLER_STEPS], [2_000, 32_000, 100_000]),
    "dflash6": (["--spec", "dflash2", "--draft-tokens", "6", "--draft-min-p", "0.6"], [[], *SMALLER_STEPS],
                [2_000, 32_000, 100_000]),
    "mtp3": (["--spec", "mtp", "--draft-tokens", "3", "--draft-min-p", "0.5"], [[], *SMALLER_STEPS],
             [2_000, 32_000]),
}
SECOND_TURN = "Add type hints and a docstring to every function, and write out the complete module again."


def start(name, window, options, table="disk"):
    server = Server(name, [
        "/tmp/eng/ninfer/ninfer-serve", f"{MODELS}/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-ninfer-v3.ninfer",
        "--ngram-table", f"{MODELS}/Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer", "--ngram-residency", table,
        "--devices", "0,1", "--tensor-parallel", "--kv-dtype", "int8", "--port", "8080", "--model-id", "m",
        "--log-level", "debug", "--max-context", str(window), "--max-concurrency", str(AGENTS), *options],
        8080, ENVIRONMENT)
    try:
        server.wait(420)
        started = True
    except RuntimeError:
        server.stop()
        started = False
    lines = re.findall(r"prompt chunks of \d+|state \d+ MiB, snapshots \d+ MiB, workspace \d+ MiB"
                       r"|after startup [\d.]+ \w+|(?:ERROR|error).*", server.log_tail(200_000))
    say(name, "started" if started else "FAILED", options, gpu_memory() if started else "", lines[:5])
    return server, {"options": options, "started": started, "engine": lines[:8],
                    "gpu_mib": gpu_memory() if started else None}


def fit(name, drafting, steps):
    """Return the first options that start with the full window, trying them with the table on disk."""
    tries = RESULTS["runs"].setdefault("fit", {})[name] = []
    for step in steps:
        for reuse in (["--host-cache-mib", "4096"], ["--no-prefix-reuse"]):
            began = time.time()
            server, entry = start(f"fit-{name}", WINDOW, drafting + step + reuse)
            server.stop()
            tries.append(entry)
            save()
            if entry["started"]:
                return drafting + step + reuse
            if time.time() - began > 5:  # Too little memory. A refused option fails at once.
                break
    return None


def source_code():
    """Python's own library as the code base that the agents have read."""
    folder = os.path.dirname(os.__file__)
    paths = sorted(glob.glob(f"{folder}/*.py") + glob.glob(f"{folder}/[a-s]*/*.py"))
    text = []
    for path in paths:
        if "/site-packages/" not in path and "/dist-packages/" not in path:
            with open(path, encoding="utf-8", errors="replace") as handle:
                text.append(f"# File: {os.path.relpath(path, folder)}\n{handle.read()}")
    return "\n\n".join(text)


def together(base, chats):
    """One turn of every chat at the same time."""
    began = time.perf_counter()
    with ThreadPoolExecutor(len(chats)) as pool:
        rows = list(pool.map(lambda chat: request(base, "", 512, {"messages": chat}), chats))
    result = {"prompt_tokens": [row["prompt_tokens"] for row in rows],
              "ttft_s": [round(row["ttft_s"], 1) for row in rows],
              "decode_tok_s": [round(row["decode_tok_s"], 1) for row in rows],
              "wall_s": round(time.perf_counter() - began, 1), "runs": [public(row) for row in rows]}
    say({key: value for key, value in result.items() if key != "runs"})
    return result, rows


def agents(base, code, tokens):
    size = int(tokens * 3.4)
    chats = [[{"role": "user", "content": f"Agent {time.time_ns()}. The code base:\n\n{code[i * 2_000_000:][:size]}"
                                         f"\n\n{DECODE_PROMPTS['code']}"}] for i in range(AGENTS)]
    first, rows = together(base, chats)
    for chat, row in zip(chats, rows):
        chat += [{"role": "assistant", "content": row["text"]}, {"role": "user", "content": SECOND_TURN}]
    second, rows = together(base, chats)
    chats[0] += [{"role": "assistant", "content": rows[0]["text"]},
                 {"role": "user", "content": "Now write three more unit tests for it."}]
    alone, _ = together(base, chats[:1])
    return {"first turn": first, "second turn": second, "third turn, one agent": alone}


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


fitting = {name: fit(name, drafting, steps) for name, (drafting, steps, _) in SETUPS.items()}
say("fits two windows of", WINDOW, "tokens:", fitting)

# The limit behaves the same with a small window, which is quick to reach.
server, entry = start("past-the-limit", 4096, SETUPS["mtp3"][0])
if entry["started"]:
    text = fetch_long_text()
    RESULTS["runs"]["past the limit"] = answers = {
        "prompt too long": ask(server.base, text[:30_000], 64),
        "answer reaches the limit": ask(server.base, text[:12_000] + "\n\nContinue this story at length.", 8000),
        "request after that": ask(server.base, "Say hello.", 16)}
    for key, answer in answers.items():
        say(key, answer)
server.stop()
save()

code = source_code()
say("code base:", len(code), "characters")
for name, options in fitting.items():
    if not options:
        continue
    server, entry = start(f"two-agents-{name}", WINDOW, options, "ram")
    RESULTS["runs"][f"two agents {name}"] = entry
    try:
        for tokens in SETUPS[name][2]:
            say(f"=== {name}, about {tokens} tokens read by each agent")
            entry[f"{tokens} tokens"] = agents(server.base, code, tokens)
            save()
        shell("free -g; top -b -n 1 | head -12")
    except Exception as error:
        entry["error"] = repr(error)
        say(repr(error), server.log_tail())
    finally:
        entry["gpu_mib_end"] = gpu_memory()
        server.stop()
        save()
say("finished")
