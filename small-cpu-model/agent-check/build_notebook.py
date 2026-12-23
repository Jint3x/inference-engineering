"""Write run.py: notebook.py with the task files embedded, because Kaggle takes one code file."""
from pathlib import Path

here = Path(__file__).parent
files = {name: (here / name).read_text() for name in ("tasks.py", "minicpm_tools.py", "agent_check.py")}
source = (here / "notebook.py").read_text()
(here / "run.py").write_text(source.replace("FILES = {}  # filled in by build_notebook.py", f"FILES = {files!r}"))
