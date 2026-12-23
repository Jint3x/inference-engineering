"""The names of runs, agents and traces. Change them here and nowhere else.

Run:    20261224-0930_qwen4-35b-q4ks_opencode_pyfix_c1    UTC start, model, harness, task set, container
Trace:  fix-date-parser_a1_t1.jsonl                       task, agent, try
Page:   both joined by an underscore, without .jsonl      the id on the trace page
"""
import re, time

PART = r"[a-z0-9]+(?:-[a-z0-9]+)*"
RUN = re.compile(rf"\d{{8}}-\d{{4}}_{PART}_{PART}_(?P<tasks>{PART})_c\d+")
TRACE = re.compile(rf"{PART}_a\d+_t\d+\.jsonl")
PAGE_ID = re.compile(  # run and trace in one name, the id on the trace page
    rf"\d{{8}}-\d{{4}}_(?P<model>{PART})_(?P<harness>{PART})_(?P<tasks>{PART})_c(?P<container>\d+)"
    rf"_(?P<task>{PART})_a(?P<agent>\d+)_t(?P<attempt>\d+)")
SETTINGS, CHECKSUMS, PACKAGE = "run.json", "checksums.txt", "traces.tgz"
ON_PAGE = "on-page.json"  # written next to the raw traces once the page was compared with them


def run_name(model, harness, tasks, container, start=None):
    name = f"{time.strftime('%Y%m%d-%H%M', time.gmtime(start))}_{model}_{harness}_{tasks}_c{container}"
    if not RUN.fullmatch(name):
        raise ValueError(f"{name}: use lowercase letters, numbers and dashes in each part")
    if len(name) > 50:  # the longest name Kaggle takes for a dataset
        raise ValueError(f"{name} has {len(name)} characters, 50 is the limit")
    return name


def trace_name(task, agent, attempt=1):
    name = f"{task}_a{agent}_t{attempt}.jsonl"
    if not TRACE.fullmatch(name):
        raise ValueError(f"{name}: use lowercase letters, numbers and dashes in the task's name")
    return name


def dataset_name(run):
    """Kaggle allows no underscores, so the run's real name is also in run.json."""
    return run.replace("_", "-")
