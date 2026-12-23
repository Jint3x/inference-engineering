"""Bring traces home from Kaggle and put them on the trace page.

    traces.py list
    traces.py fetch RUN         download a run to FOLDER/RUN and compare every file with its checksum
    traces.py publish RUN       convert the run's traces and send them to the trace page
    traces.py check RUN         compare the trace page with the traces in FOLDER/RUN, and note the result there
    traces.py delete RUN        delete a run from Kaggle, once its traces are safe

FOLDER is the project's storage, or the one given with --folder. `fetch` also takes runs that are still going or ended
badly, and says so. `publish` replaces what the page has under the same ids. `delete` cannot be undone. It refuses unless
the run is over, FOLDER/RUN holds the same files as Kaggle, and `check` found every one of these traces on the page.

The two sides can run on different machines that share FOLDER:
- `list`, `fetch` and `delete` need a Python with the kaggle package, and access to Kaggle.
- `publish` and `check` need huggingface_hub and inspect-ai, the name of the page in TRACE_PAGE, and access to it: a token in
  HF_TOKEN, or one that is added to requests on their way out.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, tempfile, time
from pathlib import Path

from names import CHECKSUMS, ON_PAGE, PACKAGE, RUN, SETTINGS, TRACE, dataset_name
from page_format import convert_run, secrets_in, write_runs

OWNER = "jint3x"
FOLDER = Path("/mnt/project-files/agent-traces")
PAGE = os.environ.get("TRACE_PAGE", "")  # OWNER/SPACE. The page is private, so its name is not in this public repository.
PAGE_TOOLS = ["traces.py", "inspect_logs.py", "index.html", "README.md"]


def connect():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def read_checksums(folder):
    lines = (folder / CHECKSUMS).read_text().splitlines()
    return {name: digest for digest, name in (line.split("  ", 1) for line in lines)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def changed_files(folder, sums):
    """Files that are missing in `folder` or differ from their checksums."""
    return [name for name, value in sums.items() if not (folder / name).is_file() or digest(folder / name) != value]


def download(api, run, target):
    """Unpack a run into `target` and check it. Returns its settings and checksums."""
    with tempfile.TemporaryDirectory() as raw:
        raw = Path(raw)
        api.dataset_download_files(f"{OWNER}/{dataset_name(run)}", path=str(raw), force=True, quiet=True, unzip=True)
        package = next(raw.rglob(PACKAGE), None)
        if package:
            with tarfile.open(package) as archive:
                archive.extractall(target, filter="data")
        else:  # Kaggle unpacks some archives by itself
            for path in raw.rglob("*"):
                if path.is_file():
                    shutil.copy(path, target)
        shutil.copy(next(raw.rglob(CHECKSUMS)), target)
    sums = read_checksums(target)
    if wrong := changed_files(target, sums):
        raise SystemExit(f"{run}: missing or changed: {', '.join(wrong)}. Nothing was saved or deleted, try again in a minute.")
    settings = json.loads((target / SETTINGS).read_text())
    if settings["run"] != run:
        raise SystemExit(f"this dataset belongs to {settings['run']}, not to {run}")
    return settings, sums


def list_runs(api):
    """Datasets named like a run."""
    rows = []
    for item in api.dataset_list(mine=True, search=None) or []:
        slug = item.ref.split("/")[1]
        if re.match(r"\d{8}-\d{4}-.*-c\d+$", slug):
            rows.append((slug, item.last_updated, item.total_bytes))
    for slug, updated, size in sorted(rows):
        print(f"{slug}  updated {updated}  {size or 0:,} bytes")
    return rows


def fetch(api, run, folder):
    with tempfile.TemporaryDirectory() as fresh:
        fresh = Path(fresh)
        settings, sums = download(api, run, fresh)
        target = folder / run
        target.mkdir(parents=True, exist_ok=True)
        for path in fresh.iterdir():
            shutil.copy(path, target)
    print(f"{target}: {len(sums)} files, all checksums match. The run is {settings['state']}, uploaded {settings['uploaded']}.")


def page_environment():
    """The Hugging Face tools want a token before they start. If the real one is added on the way out, any text will do."""
    return {**os.environ, "HF_TOKEN": os.environ.get("HF_TOKEN") or "hf_" + "x" * 34}


def download_page(target, *patterns):
    if not PAGE:
        raise SystemExit("Set TRACE_PAGE to the trace page's Space, as OWNER/SPACE.")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        snapshot_download(PAGE, repo_type="space", local_dir=target, allow_patterns=patterns, token=page_environment()["HF_TOKEN"])
    except RepositoryNotFoundError:  # also the answer for a private page without a valid token
        raise SystemExit(f"Hugging Face does not let us see {PAGE}. Is the token saved, and does it cover this Space?")


def publish(folder):
    runs = convert_run(folder)
    for run in runs:
        if found := secrets_in(run):
            raise SystemExit(f"{run['id']} contains a {' and a '.join(found)}. Nothing was sent.")
    with tempfile.TemporaryDirectory() as work:
        tools, converted = Path(work) / "trace-page", Path(work) / "runs"
        write_runs(runs, converted)
        download_page(tools, *PAGE_TOOLS)
        subprocess.run([sys.executable, "traces.py", "publish", str(converted), "--space", PAGE], cwd=tools, check=True, env=page_environment())
    print(f"{len(runs)} traces sent, now checking.")
    check(folder)


def runs_in(folder):
    """All page runs in the JSON files of `folder`, by id, wherever the page keeps them."""
    found = {}

    def look(value):
        if isinstance(value, dict) and "id" in value and "steps" in value:
            found[value["id"]] = value
        elif isinstance(value, (dict, list)):
            for item in value.values() if isinstance(value, dict) else value:
                look(item)

    for path in folder.rglob("*.json"):
        look(json.loads(path.read_text()))
    return found


def check(folder):
    """Stop unless the page has every trace of `folder`, with each field as it converts from the raw file. Note the success."""
    (folder / ON_PAGE).unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as page:
        download_page(page, "data/*")
        shown = runs_in(Path(page))
    runs = convert_run(folder)
    for run in runs:
        on_page = shown.get(run["id"])
        if on_page is None:
            raise SystemExit(f"{run['id']} is not on the page.")
        if wrong := [field for field in run if on_page.get(field) != run[field]]:
            raise SystemExit(f"{run['id']} is different on the page: {', '.join(wrong)}.")
    checked = {path.name: digest(path) for path in folder.iterdir() if TRACE.fullmatch(path.name)}
    (folder / ON_PAGE).write_text(json.dumps({"checked": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "traces": checked}, indent=1))
    print(f"{folder.name}: all {len(runs)} traces are on the page and match the raw files.")


def not_checked_on_page(folder, sums):
    """Traces that `check` has not found on the page with their present content."""
    note = folder / ON_PAGE
    checked = json.loads(note.read_text())["traces"] if note.is_file() else {}
    return [name for name, value in sums.items() if TRACE.fullmatch(name) and checked.get(name) != value]


def delete(api, folder, still_running=False):
    run = folder.name
    with tempfile.TemporaryDirectory() as fresh:
        settings, sums = download(api, run, Path(fresh))
    if settings["state"] == "running" and not still_running:
        raise SystemExit(f"{run} never reported its end. If the notebook is really over, add --ended-badly.")
    if wrong := changed_files(folder, sums):
        raise SystemExit(f"not the same in {folder}: {', '.join(wrong)}. Fetch the run again. Nothing was deleted.")
    if missing := not_checked_on_page(folder, sums):
        raise SystemExit(f"not yet checked on the page: {', '.join(missing)}. Run `check` first. Nothing was deleted.")
    api.dataset_delete(OWNER, dataset_name(run), no_confirm=True)
    print(f"{run}: {len(sums)} files checked in {folder}, deleted from Kaggle.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("fetch", "publish", "check", "delete"):
        command = commands.add_parser(name)
        command.add_argument("run")
        command.add_argument("--folder", type=Path, default=FOLDER)
        if name == "delete":
            command.add_argument("--ended-badly", action="store_true")
    options = parser.parse_args()
    if options.command == "list":
        return list_runs(connect())
    if not RUN.fullmatch(options.run):
        sys.exit(f"{options.run} is not the name of a run")
    folder = options.folder / options.run
    if options.command == "fetch":
        fetch(connect(), options.run, options.folder)
    elif options.command == "publish":
        publish(folder)
    elif options.command == "check":
        check(folder)
    else:
        delete(connect(), folder, options.ended_badly)


if __name__ == "__main__":
    main()
