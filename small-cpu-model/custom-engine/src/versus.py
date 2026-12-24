"""Compares this engine with llama.cpp on the same requests. The programs take turns in every round.

versus.py --out results.jsonl [--rounds 2] [--prompts ../data/prompts.bin] [--only 0,1,2] [--new 160] NAME ...

NAME is one of the entries of PROGRAMS. The files come from MODEL, SMALL, DRAFT, GGUF and GGUF_DRAFT,
the programs from OURS (./bench), STOCK and TUNED (both llama-server).
"""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

ROW = re.compile(r"^prompt (\d+): read (\d+) at (\d+) tokens/s; (\d+) new: ([\d.]+) tokens/s one by one, ([\d.]+) with guesses", re.M)
os.environ.setdefault("CONTEXT", "8192")   # both engines
LLAMA = "-m {GGUF} -t 4 -c {CONTEXT} -np 1 --jinja --cache-ram 0 --no-webui --port 8190"
GUESS = (" -md {GGUF_DRAFT} --spec-type ngram-simple,draft-dspark --spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 10"
         " --spec-draft-n-max 7 --spec-draft-p-min 0.45")
PROGRAMS = {
    "ours": None,
    "llama-stock": "{STOCK} " + LLAMA,
    "llama-tuned": "{TUNED} " + LLAMA,
    "llama-tuned-guesses": "{TUNED} " + LLAMA + GUESS,
}


def read_requests(path):
    """The file holds a count, then every request as its length and its tokens (int32)."""
    data = memoryview(open(path, "rb").read()).cast("i")
    requests, at = [], 1
    for _ in range(data[0]):
        requests.append(data[at + 1:at + 1 + data[at]].tolist())
        at += 1 + data[at]
    return requests


def run_ours(path, wanted, new):
    env = os.environ
    out = subprocess.run([env.get("OURS", "./bench"), env["MODEL"], env["SMALL"], "answer", path, str(new), env["DRAFT"], env["SMALL"] + "/drafter.safetensors"],
                         env=dict(env, ONLY=",".join(map(str, wanted))), capture_output=True, text=True, check=True).stdout
    rows = []
    for q, read, read_speed, answer, one, speed in ROW.findall(out):
        rows.append({"request": int(q), "prompt": int(read), "read": float(read_speed), "answer": int(answer), "one_by_one": float(one), "write": float(speed)})
    return rows


def ask(tokens, new):
    body = {"prompt": tokens, "n_predict": new, "temperature": 0, "cache_prompt": False}
    request = urllib.request.Request("http://127.0.0.1:8190/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as reply:
        return json.load(reply)["timings"]


def run_llama(command, requests, wanted, new):
    subprocess.run(["dd", "if=" + os.environ["GGUF"], "of=/dev/null", "bs=16M", "status=none"], check=True)   # into the page cache
    server = subprocess.Popen(command.format(**os.environ).split(), stdout=subprocess.DEVNULL, stderr=open("/tmp/llama-server.log", "w"))
    try:
        while True:
            time.sleep(0.5)
            if server.poll() is not None:
                raise SystemExit("llama-server stopped, see /tmp/llama-server.log")
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:8190/health", timeout=2))["status"] == "ok":
                    break
            except OSError:
                pass
        ask(requests[0][:32], 4)
        rows = []
        for number in wanted:
            t = ask(requests[number], new)
            rows.append({"request": number, "prompt": t["prompt_n"], "read": t["prompt_per_second"], "answer": t["predicted_n"], "write": t["predicted_per_second"],
                         "guesses": t.get("draft_n", 0), "right": t.get("draft_n_accepted", 0)})
        return rows
    finally:
        server.terminate()
        server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--first-round", type=int, default=1)
    parser.add_argument("--prompts", default="../data/prompts.bin")
    parser.add_argument("--only", help="numbers of the requests, such as 0,2")
    parser.add_argument("--new", type=int, default=160)
    parser.add_argument("names", nargs="+", choices=PROGRAMS)
    options = parser.parse_args()
    requests = read_requests(options.prompts)
    wanted = [int(x) for x in options.only.split(",")] if options.only else range(len(requests))
    for turn in range(options.first_round, options.first_round + options.rounds):
        for name in options.names if turn % 2 else reversed(options.names):
            command = PROGRAMS[name]
            rows = run_llama(command, requests, wanted, options.new) if command else run_ours(options.prompts, wanted, options.new)
            with open(options.out, "a") as out:
                for row in rows:
                    row = {"round": turn, "program": name, "file": os.path.basename(options.prompts), **row}
                    out.write(json.dumps(row) + "\n")
                    print(f"round {turn}  {name:20} request {row['request']} ({row['prompt']} tokens): reads {row['read']:6.1f}, writes {row['write']:5.1f} tokens/s", flush=True)


if __name__ == "__main__":
    main()
