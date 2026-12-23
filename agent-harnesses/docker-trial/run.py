"""Give OpenCode one coding task inside a Docker container, with the model served next to it on the host.

    python3 run.py --server LLAMA_SERVER --model FILE.gguf --opencode OPENCODE --name MODEL --out DIR

The agent is a normal user in its own container, built from the Dockerfile here. It can reach the model server, and
it cannot see the server's files or stop it. The results go to OUT/<date-time>_<name>_opencode_<task set>_<container>/.
"""
import argparse, hashlib, json, re, shutil, subprocess, sys, tempfile, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
BRIDGE = "172.17.0.1"  # the host, as seen from Docker's default network
TRACE = "fix-date-parser_a1_t1"
CA_VARIABLES = ("SSL_CERT_FILE", "CURL_CA_BUNDLE", "GIT_SSL_CAINFO", "PIP_CERT", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")


def docker(*parts, **options):
    return subprocess.run(["docker", *parts], text=True, **options)


def metrics(port):
    text = urllib.request.urlopen(f"http://{BRIDGE}:{port}/metrics", timeout=30).read().decode()
    rows = dict(line.rsplit(" ", 1) for line in text.splitlines() if line and not line.startswith("#"))
    names = {"prompt_tokens": "prompt_tokens_total", "prompt_seconds": "prompt_seconds_total",
             "new_tokens": "tokens_predicted_total", "new_seconds": "tokens_predicted_seconds_total"}
    return {ours: float(rows[f"llamacpp:{theirs}"]) for ours, theirs in names.items()}


def trust(ca):
    """Docker options that make the usual tools accept the certificates of a proxy between the machine and the internet."""
    return ["-v", f"{ca.resolve()}:/etc/ca.crt:ro", *(part for name in CA_VARIABLES for part in ("-e", f"{name}=/etc/ca.crt"))] if ca else []


def wait_until_ready(server, port):
    while True:
        if server.poll() is not None:
            sys.exit("the model server stopped, see server.log")
        try:
            if urllib.request.urlopen(f"http://{BRIDGE}:{port}/health", timeout=2).status == 200:
                return
        except OSError:
            time.sleep(1)


def opencode_config(port, context):
    model = {"name": "local", "limit": {"context": context, "output": 8192}}
    return {"$schema": "https://opencode.ai/config.json", "model": "local/local", "small_model": "local/local",
            "autoupdate": False, "share": "disabled",
            "provider": {"local": {"npm": "@ai-sdk/openai-compatible", "name": "local", "models": {"local": model},
                                   "options": {"baseURL": f"http://{BRIDGE}:{port}/v1", "apiKey": "local", "timeout": 1800000}}}}


def run_agent(box, prompt, out, minutes):
    """Returns the exit code, or None when the time limit was reached. The trace is written as it happens."""
    command = ["docker", "exec", "-e", "OPENCODE_DISABLE_MODELS_FETCH=1", box, "timeout", "-k", "10", str(minutes * 60),
               "opencode", "run", "--auto", "--format", "json", "--title", TRACE, prompt]
    with open(out / f"{TRACE}.jsonl", "w") as trace, open(out / f"{TRACE}.err", "w") as errors:
        code = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=trace, stderr=errors).returncode
    return None if code in (124, 137) else code


def export_session(box, out):
    """Save the whole conversation, which also holds the system prompt's settings and the model's thinking."""
    listed = docker("exec", box, "opencode", "session", "list", "--format", "json", capture_output=True)
    session = json.loads(listed.stdout)[0]["id"]
    with open(out / f"{TRACE}.export.json", "w") as file:
        docker("exec", box, "opencode", "export", session, stdout=file, stderr=subprocess.DEVNULL)


def speed(tokens, seconds):
    return round(tokens / seconds, 1) if seconds else None


def tool_calls(out):
    events = [json.loads(line) for line in (out / f"{TRACE}.jsonl").read_text().splitlines() if line.startswith("{")]
    return [event["part"]["tool"] for event in events if event["type"] == "tool_use"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("server", "model", "opencode", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--name", required=True, help="the model's short name, for the run's folder")
    parser.add_argument("--ca", type=Path, help="certificates to trust in the agent's container, for a machine behind a proxy")
    parser.add_argument("--container", default="c1")
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--context", type=int, default=65536)
    parser.add_argument("--minutes", type=int, default=20)
    options = parser.parse_args()

    began = datetime.now(timezone.utc)
    run = f"{began:%Y%m%d-%H%M}_{options.name}_opencode_pyfix_{options.container}"
    out = options.out / run
    out.mkdir(parents=True)
    server_flags = ["-t", "4", "-c", str(options.context), "-np", "1", "--jinja", "--metrics", "--temp", "1.0", "--top-p", "0.95"]
    server = subprocess.Popen([options.server, "-m", options.model, "--host", BRIDGE, "--port", str(options.port), *server_flags],
                              stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT)
    box = f"agent-{options.container}"
    prompt = (HERE / "task/prompt.txt").read_text().strip()
    with tempfile.TemporaryDirectory() as scratch:
        config = Path(scratch) / "opencode.json"
        config.write_text(json.dumps(opencode_config(options.port, options.context)))
        config.chmod(0o644)
        Path(scratch).chmod(0o755)
        try:
            wait_until_ready(server, options.port)
            docker("run", "-d", "--rm", "--name", box, "-v", f"{options.opencode.resolve()}:/usr/local/bin/opencode:ro",
                   "-v", f"{config}:/etc/opencode.json:ro", "-e", "OPENCODE_CONFIG=/etc/opencode.json", *trust(options.ca), "agent-box",
                   check=True, stdout=subprocess.DEVNULL)
            docker("cp", f"{HERE}/task/repo/.", f"{box}:/work", check=True, stdout=subprocess.DEVNULL)
            docker("exec", "-u", "root", box, "chown", "-R", "agent:agent", "/work", check=True)
            before, clock = metrics(options.port), time.time()
            code = run_agent(box, prompt, out, options.minutes)
            seconds = time.time() - clock
            used = {name: round(value - before[name], 1) for name, value in metrics(options.port).items()}
            check = docker("exec", "-i", box, "python3", "-", input=(HERE / "task/hidden_check.py").read_text(), capture_output=True)
            test_same = docker("exec", "-i", box, "diff", "-", "test_dates.py", input=(HERE / "task/repo/test_dates.py").read_text(),
                               capture_output=True).returncode == 0
            docker("cp", f"{box}:/work", str(out / "repo-after"), check=True, stdout=subprocess.DEVNULL)
            shutil.rmtree(out / "repo-after/__pycache__", ignore_errors=True)
            export_session(box, out)
        finally:
            docker("rm", "-f", box, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            server.terminate()
            server.wait()

    calls = tool_calls(out)
    result = {
        "run": run, "task": "fix-date-parser", "agent": "a1", "try": 1, "solved": check.returncode == 0 and test_same,
        "hidden_check": (check.stderr.strip().splitlines() or ["passed"])[-1], "test_unchanged": test_same,
        "seconds": round(seconds), "timed_out": code is None, "exit_code": code, **used,
        "prompt_tokens_per_second": speed(used["prompt_tokens"], used["prompt_seconds"]),
        "new_tokens_per_second": speed(used["new_tokens"], used["new_seconds"]),
        "tool_calls": calls,
        "model_file": options.model.name, "context": options.context, "drafting": None, "server_flags": server_flags,
        "engine": subprocess.run([options.server, "--version"], capture_output=True, text=True).stderr.strip().splitlines()[0],
        "harness": "opencode " + subprocess.run([options.opencode, "--version"], capture_output=True, text=True).stdout.strip(),
        "prompt": prompt, "cpu": re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1],
    }
    (out / "run.json").write_text(json.dumps(result, indent=1) + "\n")
    files = sorted(path for path in out.rglob("*") if path.is_file())
    (out / "checksums.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
