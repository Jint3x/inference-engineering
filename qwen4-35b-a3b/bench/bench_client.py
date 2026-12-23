"""Measure an OpenAI-compatible server: prompt speed, decode speed, parallel requests, GPU memory.

Speeds come from the client's clock, so every engine is measured the same way. The server's own
`timings` are kept beside them when it sends any.
"""

import concurrent.futures
import json
import statistics
import subprocess
import time
import urllib.request

DECODE_PROMPTS = {
    "code": "Write a Python module that implements an LRU cache with a time-to-live per entry, "
            "thread safety, and unit tests. Explain nothing, only write the code.",
    "prose": "Write a detailed short story about a lighthouse keeper who finds a sealed letter "
             "washed ashore. Use vivid descriptions and no dialogue.",
    "chat": "I have a free weekend in Lisbon with two kids aged 6 and 10. Suggest a relaxed plan for "
            "both days with food ideas, travel times and one rainy-day alternative.",
}


LONG_TEXT_URL = "https://www.gutenberg.org/cache/epub/2600/pg2600.txt"


def fetch_long_text():
    """War and Peace from its first line on, the same 600,000 characters as bench/long_text.txt."""
    call = urllib.request.Request(LONG_TEXT_URL, headers={"User-Agent": "curl/8"})
    book = urllib.request.urlopen(call, timeout=120).read().decode("utf-8-sig").replace("\r\n", "\n")
    return book[book.index("“Well, Prince"):][:600_000]


def gpu_memory():
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return [int(line) for line in subprocess.check_output(query, text=True).split()]


def request(base, prompt, max_tokens, extra=None):
    body = {
        "model": "m", "stream": True, "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        **(extra or {}),
    }
    call = urllib.request.Request(
        f"{base}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = None
    text, usage, timings = [], {}, {}
    with urllib.request.urlopen(call, timeout=900) as reply:
        for raw in reply:
            if not raw.startswith(b"data: {"):
                continue
            event = json.loads(raw[6:])
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                if piece:
                    last = time.perf_counter()
                    first = first or last
                    text.append(piece)
    generated = usage.get("completion_tokens", 0)
    decode = (generated - 1) / (last - first) if first and last > first and generated > 1 else None
    prompt_tokens = usage.get("prompt_tokens", 0)
    return {
        "prompt_tokens": prompt_tokens, "generated": generated,
        "ttft_s": first - start if first else None, "start": start, "first": first, "last": last,
        "prefill_tok_s": prompt_tokens / (first - start) if first else None,
        "decode_tok_s": decode, "server": timings, "text": "".join(text),
    }


def public(row):
    kept = {k: v for k, v in row.items() if k not in ("text", "start", "first", "last")}
    return kept | {"text_start": row["text"][:120]}


def median(rows, key):
    values = [row[key] for row in rows if row[key]]
    return round(statistics.median(values), 2) if values else None


def prefill(base, long_text, targets, repeats, extra=None):
    out = {}
    for target in targets:
        rows = []
        for repeat in range(repeats):
            # A new first line each time keeps a prefix cache from answering.
            body = f"Run {time.time_ns()}.\nSummarize this text in one word.\n\n"
            body += long_text[repeat * 997:][:int(target * CHARS_PER_TOKEN)]
            rows.append(request(base, body, 8, extra))
        out[str(target)] = {
            "prompt_tokens": rows[0]["prompt_tokens"], "prefill_tok_s": median(rows, "prefill_tok_s"),
            "ttft_s": median(rows, "ttft_s"), "runs": [public(row) for row in rows]}
    return out


CHARS_PER_TOKEN = 4.3


def decode(base, tokens, repeats, extra=None):
    out = {}
    for name, prompt in DECODE_PROMPTS.items():
        rows = [request(base, prompt, tokens, extra) for _ in range(repeats)]
        server = [row["server"] for row in rows if row["server"].get("draft_n")]
        drafted = sum(row["draft_n"] for row in server)
        out[name] = {
            "decode_tok_s": median(rows, "decode_tok_s"), "generated": rows[0]["generated"],
            "draft_acceptance": round(sum(r["draft_n_accepted"] for r in server) / drafted, 3) if drafted else None,
            "runs": [public(row) for row in rows]}
    return out


def parallel(base, counts, tokens, extra=None):
    out = {}
    names = list(DECODE_PROMPTS)
    for count in counts:
        prompts = [f"(Request {i}) {DECODE_PROMPTS[names[i % len(names)]]}" for i in range(count)]
        with concurrent.futures.ThreadPoolExecutor(count) as pool:
            rows = list(pool.map(lambda prompt: request(base, prompt, tokens, extra), prompts))
        wall = max(row["last"] for row in rows) - min(row["start"] for row in rows)
        out[str(count)] = {
            "total_tok_s": round(sum(row["generated"] for row in rows) / wall, 2),
            "per_request_tok_s": median(rows, "decode_tok_s"), "ttft_s": median(rows, "ttft_s"),
            "runs": [public(row) for row in rows]}
    return out
