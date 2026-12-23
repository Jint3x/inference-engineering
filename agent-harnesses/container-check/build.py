"""Write run.py, the single file that Kaggle takes."""
from pathlib import Path

here = Path(__file__).parent
code = (here / "check.py").read_text()
(here / "run.py").write_text(code.replace('LANDLOCK = ""  # filled in by build.py', f"LANDLOCK = {(here / 'landlock.py').read_text()!r}"))
