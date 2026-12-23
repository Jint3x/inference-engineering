"""Qwen4-35B-A3B on Kaggle's T4 x2 for `run_job`: the server, started by fast_start.py, and OpenCode's settings for it."""
import json, subprocess, sys, threading, time, urllib.request
from pathlib import Path

ADDRESS = "http://127.0.0.1:8080/v1"
CONTEXT = 180224  # per agent. Two of these fit with DFlash2
SERVER_OPTIONS = ("--devices 0,1 --tensor-parallel --kv-dtype int8 --max-concurrency 2 --host-cache-mib 4096 "
                  f"--max-context {CONTEXT} --spec dflash2 --draft-tokens 6 --draft-min-p 0.6").split()
# The model expects its earlier thinking back in every request, which also lets the server reuse what it has already read.
MODEL = {"id": "m", "name": "Qwen4-35B-A3B", "reasoning": True, "interleaved": {"field": "reasoning_content"}, "temperature": True, "tool_call": True,
         "options": {"top_k": 20}, "limit": {"output": 32768}}
SAMPLING = {"temperature": 1.0, "top_p": 0.95}  # with top_k from the model card, for thinking
SETTINGS = {"model": "Qwen4-35B-A3B", "model_file": "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-ninfer-v3.ninfer", "engine": "NInfer-all",
            "sampling": {**SAMPLING, **MODEL["options"]}, "drafting": "dflash2", "server_arguments": SERVER_OPTIONS}
READY = Path("/tmp/model-server-ready.json")


def start_server(folder, minutes=15):
    """Start the server, with its logs in `folder`, and return (process, address) once it answers correctly."""
    READY.unlink(missing_ok=True)
    script = Path(__file__).parent / "fast_start.py"
    with open(folder / "start.log", "w") as log:
        server = subprocess.Popen([sys.executable, str(script), *SERVER_OPTIONS], cwd=folder, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    threading.Thread(target=log_memory, args=(folder / "memory.log", server), daemon=True).start()
    try:
        end = time.time() + minutes * 60
        while not READY.exists():
            if server.poll() is not None or time.time() > end:
                raise RuntimeError("the model server did not start: " + (folder / "start.log").read_text()[-1500:])
            time.sleep(0.5)
        try_tools(folder / "tool-test.log")
    except BaseException:
        from run_job import stop
        stop(server)
        raise
    return server, ADDRESS


def log_memory(path, server):
    """Memory in use, in GB, every 10 seconds. The model server leaves only about 4 GB for the agents."""
    while server.poll() is None:
        try:
            rows = dict(line.split() for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
            used = {name: round(int(rows[name]) / 1e9, 2) for name in ("anon", "shmem", "file")}
            processes = subprocess.run(["ps", "-eo", "user,rss"], capture_output=True, text=True).stdout.splitlines()[1:]
            for user, size in map(str.split, processes):
                if user != "root":  # the agents
                    used[user] = round(used.get(user, 0) + int(size) * 1024 / 1e9, 2)
            with open(path, "a") as log:
                log.write(json.dumps({"time": round(time.time()), **used}) + "\n")
        except (OSError, KeyError, ValueError):
            return
        time.sleep(10)


def try_tools(path):
    """One tool call and its answer, to see in the log whether the server understands tools and reuses the first request."""
    tool = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    messages = [{"role": "system", "content": "Use the tools. " + "This sentence only makes the prompt longer. " * 200}, {"role": "user", "content": "What is the weather in Oslo?"}]
    with open(path, "w") as log:
        try:
            for _ in range(2):
                body = {"model": "m", "messages": messages, "tools": [tool], "max_tokens": 600, "temperature": 0}
                request = urllib.request.Request(ADDRESS + "/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"})
                began = time.time()
                with urllib.request.urlopen(request, timeout=180) as reply:
                    answer = json.load(reply)
                message = answer["choices"][0]["message"]
                log.write(json.dumps({"seconds": round(time.time() - began, 2), "message": message, "usage": answer.get("usage")}) + "\n")
                if not message.get("tool_calls"):
                    break
                messages += [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "3 degrees, rain"}]
        except Exception as error:  # only a test, the agents may still work
            log.write(f"{error!r}\n")
