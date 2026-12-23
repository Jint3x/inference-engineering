"""The tasks for agents. Each one is a folder in tasks/ with prompt.txt, files/ and check.py, the hidden check."""
from pathlib import Path

FOLDER = Path(__file__).parent / "tasks"


def load(name, repeat=1):
    folder = FOLDER / name
    files = {path.relative_to(folder / "files").as_posix(): path.read_bytes()
             for path in sorted((folder / "files").rglob("*")) if path.is_file() and "__pycache__" not in path.parts}
    return {"name": name, "prompt": (folder / "prompt.txt").read_text().strip(), "files": files, "check": (folder / "check.py").read_text(), "repeat": repeat}
