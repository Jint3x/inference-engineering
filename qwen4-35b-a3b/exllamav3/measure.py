"""Measure one ExLlamaV3 setup in this process. Takes ExLlamaV3's own loader arguments.

The output has the same fields as bench_client.py, and speeds are timed the same way: from when a
request is handed over until its first and last tokens come back.
"""

import argparse
import json
import statistics
import time

from bench_client import CHARS_PER_TOKEN, DECODE_PROMPTS, fetch_long_text, gpu_memory
from exllamav3 import Generator, GreedySampler, Job, model_init


def generate(generator, tokenizer, stop_tokens, prompts, tokens):
    """Run the prompts together and return one row per prompt."""
    jobs, rows = [], {}
    begin = time.perf_counter()
    for prompt in prompts:
        ids = tokenizer.hf_chat_template([{"role": "user", "content": prompt}], enable_thinking=False)
        job = Job(input_ids=ids, max_new_tokens=tokens, sampler=GreedySampler(),
                  stop_conditions=stop_tokens)
        jobs.append(job)
        rows[id(job)] = {"prompt_tokens": ids.shape[-1], "generated": 0, "start": begin, "first": None, "text": ""}
    begin = time.perf_counter()  # Leaves out tokenizing, which a server would count.
    generator.enqueue(jobs)
    while generator.num_remaining_jobs():
        for event in generator.iterate():
            if event["stage"] != "streaming":
                continue
            now, row = time.perf_counter(), rows[id(event["job"])]
            row["text"] += event.get("text", "")
            if event.get("token_ids") is not None and event["token_ids"].numel():
                row["first"] = row["first"] or now
                row["last"] = now
            if event["eos"]:
                row["generated"] = event["new_tokens"]
                row["accepted"] = event.get("accepted_draft_tokens")
                row["rejected"] = event.get("rejected_draft_tokens")
    out = []
    for job in jobs:
        row = rows[id(job)]
        row["start"] = begin
        row["ttft_s"] = row["first"] - begin
        row["prefill_tok_s"] = row["prompt_tokens"] / row["ttft_s"]
        spread = row["last"] - row["first"]
        row["decode_tok_s"] = (row["generated"] - 1) / spread if spread and row["generated"] > 1 else None
        out.append(row)
    return out


def median(rows, key):
    values = [row[key] for row in rows if row[key]]
    return round(statistics.median(values), 2) if values else None


def public(row):
    return {k: v for k, v in row.items() if k not in ("text", "start", "first", "last")} | {
        "text_start": row["text"][:120]}


def save(result, path, part, key, summary, rows):
    print("  ", part, key, summary, flush=True)
    result.setdefault(part, {})[key] = summary | {"runs": [public(row) for row in rows]}
    result["gpu_mib_end"] = gpu_memory()
    with open(path, "w") as handle:
        json.dump(result, handle, indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--prefill", default="", help="prompt sizes in tokens, comma-separated")
    parser.add_argument("--decode", type=int, default=0, help="tokens to generate per prompt")
    parser.add_argument("--parallel", default="", help="request counts, comma-separated")
    parser.add_argument("--repeats", type=int, default=1)
    model_init.add_args(parser, add_draft_model_args=True, default_cache_size=40960)
    args = parser.parse_args()

    start = time.perf_counter()
    model, config, cache, tokenizer, draft_model, _, draft_cache = model_init.init(args, progress=False)
    generator = Generator(
        model=model, cache=cache, tokenizer=tokenizer, draft_model=draft_model, draft_cache=draft_cache,
        num_draft_tokens=args.num_draft_tokens, ngram_match_min=args.ngram_match_min,
        dynamic_draft_tokens=args.dynamic_draft, max_batch_size=args.autosplit_max_batch_size,
        max_chunk_size=args.chunk_size)
    result = {"startup_s": round(time.perf_counter() - start, 1)}

    def run(prompts, tokens):
        return generate(generator, tokenizer, config.eos_token_id_list, prompts, tokens)

    run(["Say hello."], 32)
    result["gpu_mib_start"] = gpu_memory()
    if args.prefill:
        long_text = fetch_long_text()
        for size in map(int, args.prefill.split(",")):
            rows = []
            for repeat in range(args.repeats):
                text = long_text[repeat * 997:][:int(size * CHARS_PER_TOKEN)]
                rows += run([f"Run {time.time_ns()}.\nSummarize this text in one word.\n\n{text}"], 8)
            save(result, args.out, "prefill", str(size), {"prompt_tokens": rows[0]["prompt_tokens"],
                 "prefill_tok_s": median(rows, "prefill_tok_s"), "ttft_s": median(rows, "ttft_s")}, rows)
    if args.decode:
        for name, prompt in DECODE_PROMPTS.items():
            rows = [run([prompt], args.decode)[0] for _ in range(args.repeats)]
            accepted = sum(row["accepted"] or 0 for row in rows)
            drafted = accepted + sum(row["rejected"] or 0 for row in rows)
            save(result, args.out, "decode", name, {
                 "decode_tok_s": median(rows, "decode_tok_s"), "generated": rows[0]["generated"],
                 "draft_acceptance": round(accepted / drafted, 3) if drafted else None}, rows)
            print("   text", name, repr(rows[0]["text"][:120]), flush=True)
    for count in map(int, filter(None, args.parallel.split(","))):
        names = list(DECODE_PROMPTS)
        rows = run([f"(Request {i}) {DECODE_PROMPTS[names[i % len(names)]]}" for i in range(count)], 384)
        wall = max(row["last"] for row in rows) - rows[0]["start"]
        save(result, args.out, "parallel", str(count), {
             "total_tok_s": round(sum(row["generated"] for row in rows) / wall, 2),
             "per_request_tok_s": median(rows, "decode_tok_s"), "ttft_s": median(rows, "ttft_s")}, rows)
    print("   memory", result["gpu_mib_start"], result["gpu_mib_end"], "startup", result["startup_s"], flush=True)


# Tensor parallelism starts worker processes that import this file again.
if __name__ == "__main__":
    main()
