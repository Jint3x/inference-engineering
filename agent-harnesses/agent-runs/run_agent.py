"""Run OpenCode as an ordinary Linux user of this machine, with its own home folder and normal internet access.

The model server and the notebook run as root, so an agent can neither stop them nor read the notebook's variables,
which hold Kaggle tokens. The trace is written by the notebook, not by the agent, so the agent cannot change it.
"""
import json, os, pwd, shutil, signal, subprocess, tempfile, time
from pathlib import Path


PACKAGES = Path("/tmp/opencode-packages")


def install_packages(binary):
    """Install what OpenCode adds to every new home folder, once for all agents. If OpenCode does it, the first tool call
    waits for more than a minute and OpenCode takes 1.5 GB of memory instead of 0.5."""
    version = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    PACKAGES.mkdir(exist_ok=True)
    (PACKAGES / "package.json").write_text(json.dumps({"dependencies": {"@opencode-ai/plugin": version}}))
    subprocess.run(["npm", "install", "--silent", "--no-audit", "--no-fund"], cwd=PACKAGES, check=True, timeout=300)


def create_user(name):
    try:
        pwd.getpwnam(name)
    except KeyError:
        subprocess.run(["useradd", "--create-home", "--shell", "/bin/bash", name], check=True)
    return pwd.getpwnam(name)


MODEL = {"name": "local", "limit": {"output": 8192}}


def configure(user, base_url, context, model=MODEL, sampling=None):
    """`model` is OpenCode's description of the model, `sampling` for example {"temperature": 1.0, "top_p": 0.95}."""
    folder = Path(user.pw_dir) / ".config/opencode"
    folder.mkdir(parents=True, exist_ok=True)
    if not PACKAGES.is_dir():
        raise RuntimeError("call install_packages first")
    shutil.copytree(PACKAGES, folder, symlinks=True, dirs_exist_ok=True)
    (folder / "opencode.json").write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json", "model": "local/local", "small_model": "local/local",
        "autoupdate": False, "share": "disabled",
        "provider": {"local": {
            "npm": "@ai-sdk/openai-compatible", "name": "local",
            "options": {"baseURL": base_url, "apiKey": "local", "timeout": 1800000},
            "models": {"local": {**model, "limit": {**model["limit"], "context": context}}}}},
        "agent": {"build": sampling or {}}}))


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


def as_agent(user):
    """If memory runs out, Linux should end a program of the agent and not the model server, hence the score of 1000."""
    return ["choom", "-n", "1000", "--", "setpriv", "--reuid", str(user.pw_uid), "--regid", str(user.pw_gid), "--init-groups"]


def agent_environment(user):
    return {"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "HOME": user.pw_dir, "USER": user.pw_name, "SHELL": "/bin/bash", "OPENCODE_DISABLE_MODELS_FETCH": "1"}


def check_task(name, check, seconds=120):
    """Run a task's hidden check on what the agent left behind. Returns {"solved", "check"}."""
    user = pwd.getpwnam(name)
    with tempfile.TemporaryDirectory() as folder:
        os.chmod(folder, 0o755)
        (Path(folder) / "check.py").write_text(check)
        command = [*as_agent(user), "python3", "-B", str(Path(__file__).parent / "hidden_check.py"), f"{folder}/check.py"]
        process = subprocess.Popen(command, cwd=Path(user.pw_dir) / "task", env=agent_environment(user), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            output, _ = process.communicate(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return {"solved": False, "check": f"stopped after {seconds} s"}
    try:
        result = json.loads(output.decode(errors="replace").strip().splitlines()[-1])
        return {"solved": result["solved"] is True, "check": str(result["check"])[:500]}
    except (IndexError, KeyError, TypeError, ValueError):
        return {"solved": False, "check": "the check ended without a result"}


def run_agent(name, binary, base_url, prompt, files, trace, seconds, context=32768, model=MODEL, sampling=None):
    """Give the user `name` a folder ~/task holding `files`, let OpenCode work on `prompt`, and write its events to `trace`."""
    user = create_user(name)
    configure(user, base_url, context, model, sampling)
    task = Path(user.pw_dir) / "task"
    for path, text in files.items():
        (task / path).parent.mkdir(parents=True, exist_ok=True)
        (task / path).write_bytes(text if isinstance(text, bytes) else text.encode())
    task.mkdir(exist_ok=True)
    subprocess.run(["chown", "-R", f"{name}:", user.pw_dir], check=True)
    environment, as_user = agent_environment(user), as_agent(user)
    command = [*as_user, str(binary), "run", "--auto", "--thinking", "--print-logs", "--log-level", "INFO", "--format", "json", "--title", name, prompt]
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
