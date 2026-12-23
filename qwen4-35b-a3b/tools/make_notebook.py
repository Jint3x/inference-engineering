"""Pack several scripts into one Kaggle notebook that runs them in order.

    python make_notebook.py OUTPUT_FOLDER SLUG --file bench/bench_client.py --run gpu-link/gpu_link.py \
        --run "llamacpp-split-modes/sweep.py --minutes 60" [--source jint3x/qwen4-llamacpp-build] [--cpu]

Each --file is written next to the scripts, so they can import it. Each --run is written and executed. The
notebook can be submitted with kaggle_run.py, or opened on Kaggle and started by hand with Run All.
"""

import argparse
import json
from pathlib import Path

CONTAINER = 'import os; print(os.environ["KAGGLE_CONTAINER_NAME"], flush=True)'


def cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def write_cell(path):
    return cell(f"%%writefile /tmp/{path.name}\n{path.read_text()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("slug")
    parser.add_argument("--file", type=Path, action="append", default=[])
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--source", action="append", default=[], help="notebook whose output is needed")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    commands = [command.split() for command in args.run]
    cells = [cell(CONTAINER)]
    cells += [write_cell(path) for path in [*args.file, *(Path(command[0]) for command in commands)]]
    # "|| true": a script that fails must not keep the later ones from running.
    cells += [cell(f"!cd /kaggle/working && python -u /tmp/{' '.join([Path(command[0]).name, *command[1:]])} || true")
              for command in commands]
    notebook = {
        "cells": cells, "nbformat": 4, "nbformat_minor": 4,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    }
    # enable_gpu alone gives GPU T4 x2.
    metadata = {
        "id": f"jint3x/{args.slug}", "title": args.slug, "code_file": "notebook.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": "true", "enable_gpu": str(not args.cpu).lower(),
        "enable_internet": "true", "dataset_sources": [], "competition_sources": [],
        "kernel_sources": args.source, "model_sources": [],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "notebook.ipynb").write_text(json.dumps(notebook, indent=1))
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1))


if __name__ == "__main__":
    main()
