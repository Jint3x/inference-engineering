"""Run OpenCode as an ordinary Linux user of this machine, with its own home folder and normal internet access.

The model server and the notebook run as root, so an agent can neither stop them nor read the notebook's variables,
which hold Kaggle tokens. The trace is written by the notebook, not by the agent, so the agent cannot change it.
"""
import json, os, pwd, signal, subprocess, time
from pathlib import Path


def create_user(name):
    try:
        pwd.getpwnam(name)
    except KeyError:
        subprocess.run(["useradd", "--create-home", "--shell", "/bin/bash", name], check=True)
    return pwd.getpwnam(name)


def configure(user, base_url, context):
    folder = Path(user.pw_dir) / ".config/opencode"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "opencode.json").write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json", "model": "local/local", "small_model": "local/local",
        "autoupdate": False, "share": "disabled",
        "provider": {"local": {
            "npm": "@ai-sdk/openai-compatible", "name": "local",
            "options": {"baseURL": base_url, "apiKey": "local", "timeout": 1800000},
            "models": {"local": {"name": "local", "limit": {"context": context, "output": 8192}}}}}}))


def unfinished_steps(as_user, binary, trace, options):
    """OpenCode reports a command only once it has ended. Ask its records for commands that were cut off."""
    session = None
    for line in Path(trace).read_text(errors="replace").splitlines():
        if '"sessionID"' in line:
            session = json.loads(line)["sessionID"]
    if not session:
        return []
    exported = subprocess.run([*as_user, str(binary), "export", session], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, **options).stdout
    parts = [part for message in json.loads(exported)["messages"] for part in message["parts"]]
    return [part for part in parts if part["type"] == "tool" and part["state"]["status"] in ("pending", "running")]


def run_agent(name, binary, base_url, prompt, files, trace, seconds, context=32768):
    """Give the user `name` a folder ~/task holding `files`, let OpenCode work on `prompt`, and write its events to `trace`."""
    user = create_user(name)
    configure(user, base_url, context)
    task = Path(user.pw_dir) / "task"
    for path, text in files.items():
        (task / path).parent.mkdir(parents=True, exist_ok=True)
        (task / path).write_text(text)
    task.mkdir(exist_ok=True)
    subprocess.run(["chown", "-R", f"{name}:", user.pw_dir], check=True)
    environment = {"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "HOME": user.pw_dir, "USER": name, "SHELL": "/bin/bash", "OPENCODE_DISABLE_MODELS_FETCH": "1"}
    as_user = ["setpriv", "--reuid", str(user.pw_uid), "--regid", str(user.pw_gid), "--init-groups"]
    command = [*as_user, str(binary), "run", "--auto", "--thinking", "--format", "json", "--title", name, prompt]
    with open(trace, "ab") as output, open(f"{trace}.err", "ab") as errors:
        began = time.time()
        output.write(json.dumps({"type": "start", "agent": name, "time": round(began), "limit_seconds": round(seconds), "prompt": prompt}).encode() + b"\n")
        output.flush()
        agent = subprocess.Popen(command, cwd=task, env=environment, stdin=subprocess.DEVNULL, stdout=output, stderr=errors, start_new_session=True)
        try:
            result = agent.wait(seconds)
        except subprocess.TimeoutExpired:
            os.killpg(agent.pid, signal.SIGKILL)
            agent.wait()
            result = "time limit"
        subprocess.run(["pkill", "-KILL", "-U", str(user.pw_uid)])  # programs the agent left running
        if result != 0:
            try:
                for part in unfinished_steps(as_user, binary, trace, {"cwd": task, "env": environment}):
                    output.write(json.dumps({"type": "unfinished", "part": part}).encode() + b"\n")
            except Exception as error:
                output.write(json.dumps({"type": "unfinished", "error": repr(error)[:300]}).encode() + b"\n")
        output.write(json.dumps({"type": "end", "agent": name, "seconds": round(time.time() - began), "result": result}).encode() + b"\n")
    return result
