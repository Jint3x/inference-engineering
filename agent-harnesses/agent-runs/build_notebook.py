"""Write a Kaggle notebook folder for an agent run with Qwen4: one agent per task.

    python3 build_notebook.py FOLDER --set medium --container 1 --fast-start fast_start.py TASK[:REPEAT] [TASK[:REPEAT]]

Then start it: kaggle_run.py start FOLDER --accelerator NvidiaTeslaT4 --timeout 6300
"""
import argparse, base64, json
from pathlib import Path

from run_job import kaggle_timeout

HERE = Path(__file__).parent
SCRIPTS = ["names.py", "run_agent.py", "run_job.py", "trace_store.py", "hidden_check.py", "tasks.py", "qwen4.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("tasks", nargs="+")
    parser.add_argument("--set", required=True, help="name of the task set, at most 9 characters")
    parser.add_argument("--container", type=int, default=1)
    parser.add_argument("--fast-start", type=Path, required=True, help="fast_start.py from qwen4-35b-a3b/fast-start")
    options = parser.parse_args()
    tasks = [(name, int(repeat or 1)) for name, _, repeat in (task.partition(":") for task in options.tasks)]

    paths = {name: HERE / name for name in SCRIPTS} | {"fast_start.py": options.fast_start}
    for name, _ in tasks:
        paths |= {path.relative_to(HERE).as_posix(): path for path in (HERE / "tasks" / name).rglob("*") if path.is_file() and "__pycache__" not in path.parts}
    files = {name: base64.b64encode(path.read_bytes()).decode() for name, path in paths.items()}
    marker = "FILES, JOB = {}, {}  # filled in by build_notebook.py"
    code = (HERE / "notebook.py").read_text()
    assert marker in code
    options.folder.mkdir(parents=True, exist_ok=True)
    job = {"task_set": options.set, "container": options.container, "tasks": tasks}
    (options.folder / "run.py").write_text(code.replace(marker, f"FILES, JOB = {files!r}, {job!r}"))
    name = f"agent-run-{options.set}-c{options.container}"
    (options.folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"jint3x/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "kernel_sources": ["jint3x/qwen4-p2-engines"]}, indent=1))
    print(f"{options.folder}: start it with --accelerator NvidiaTeslaT4 --timeout {kaggle_timeout()}")


main()
