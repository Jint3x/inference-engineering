"""Write a Kaggle notebook folder: python3 build_test.py limits|dies|kaggle FOLDER"""
import json, sys
from pathlib import Path

here, mode, target = Path(__file__).parent, sys.argv[1], Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
files = {name: (here / name).read_text() for name in ("names.py", "run_agent.py", "run_job.py", "stand_in_model.py", "trace_store.py")}
marker = 'FILES, MODE = {}, "limits"  # filled in by build_test.py'
code = (here / "test_notebook.py").read_text()
assert marker in code
(target / "run.py").write_text(code.replace(marker, f"FILES, MODE = {files!r}, {mode!r}"))
(target / "kernel-metadata.json").write_text(json.dumps({
    "id": f"jint3x/agent-runs-test-{mode}", "title": f"agent-runs-test-{mode}", "code_file": "run.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": False, "enable_internet": True}, indent=1))
