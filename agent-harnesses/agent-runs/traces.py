"""Bring traces home from Kaggle and put them on the trace page.

    traces.py move RUN          all of the steps below, without ever printing what is in a trace
    traces.py list
    traces.py fetch RUN         download a run to FOLDER/RUN and compare every file with its checksum
    traces.py publish RUN       convert the run's traces and send them to the trace page
    traces.py check RUN         compare the trace page with the traces in FOLDER/RUN, and note the result there
    traces.py delete RUN        delete a run from Kaggle, once its traces are safe

FOLDER is the project's storage, or the one given with --folder. `fetch` also takes runs that are still going or ended
badly, and says so. `publish` stops if a rule of scan.py matches, and replaces what the page has under the same ids. `delete` cannot be undone. It refuses unless
the run is over, FOLDER/RUN holds the same files as Kaggle, and `check` found every one of these traces on the page.

The two sides can run on different machines that share FOLDER:
- `list`, `fetch` and `delete` need a Python with the kaggle package, and access to Kaggle.
- `move` needs both. With --fetched it takes a run that is already in FOLDER and doesn't need Kaggle. It deletes only with --delete.
- `publish` and `check` need huggingface_hub, the name of the page in TRACE_PAGE, and access to it: a token in
  HF_TOKEN, or one that is added to requests on their way out.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, tempfile, time, traceback
from pathlib import Path

from names import CHECKSUMS, ON_PAGE, PACKAGE, RUN, SETTINGS, TRACE, dataset_name
from page_format import convert_run, write_runs
from scan import rules_matched

OWNER = "jint3x"
FOLDER = Path("/mnt/project-files/agent-traces")
INVENTED = Path("/mnt/project-files/agent-harnesses/invented-values.txt")  # agreed before the runs, one exact value per line
PAGE = os.environ.get("TRACE_PAGE", "")  # OWNER/SPACE. The page is private, so its name is not in this public repository.
PAGE_INDEX = "data/index.json"
# Fingerprints of the page's files that these scripts were checked against. The two scripts run next to the login for the page,
# so read what changed before entering a new one. For the README, only the description of the trace format counts.
PAGE_KNOWN = {
    "README.md": "6dc1f582f9148494",
    "traces.py": "a2c2b8f78654f8b8",
    "signals.py": "da915c811fa2bbfb",
}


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


def owner_name():
    """The real name on the Hugging Face account. It is looked up because it must not be written in this repository."""
    from huggingface_hub import HfApi
    name = HfApi(token=page_environment()["HF_TOKEN"]).whoami().get("fullname")
    if not name:
        raise SystemExit("Hugging Face did not tell the owner's name, so traces can't be searched for it. Nothing was sent.")
    return name


def invented_values():
    lines = INVENTED.read_text().splitlines() if INVENTED.is_file() else []
    values = [line.strip() for line in lines if line.strip() and not line.startswith("# ")]
    if short := [value for value in values if len(value) < 8]:
        raise SystemExit(f"{INVENTED.name} has {len(short)} values under 8 characters, which could hide real ones. Nothing was sent.")
    return values


def scan(runs):
    owner, invented = owner_name(), invented_values()
    if "name of the owner" in rules_matched({"list": invented}, owner):
        raise SystemExit(f"{INVENTED.name} holds the owner's real name, which must never pass. Nothing was sent.")
    if found := {run["id"]: rules for run in runs if (rules := rules_matched(run, owner, invented))}:
        raise SystemExit("\n".join(f"{page_id}: matched {', '.join(rules)}." for page_id, rules in found.items()) + "\nNothing was sent.")


def require_known_page(tools):
    """The page may change at any time. Stop before running its script or sending anything if a file is not the one we checked."""
    changed = []
    for name, known in PAGE_KNOWN.items():
        text = (tools / name).read_text() if (tools / name).is_file() else ""
        if name == "README.md":
            text = " ".join(f"\n{text}".partition("\n## Trace file\n")[2].partition("\n## ")[0].split())
        if (now := hashlib.sha256(text.encode()).hexdigest()[:16]) != known:
            changed.append(f"  {name}: {now!r}")
    if changed:
        raise SystemExit("The page has changed since these scripts were checked against it. Nothing was sent.\nRead what changed, "
                         "adapt page_format.py if needed, then enter the new fingerprints in PAGE_KNOWN:\n" + "\n".join(changed))


def number_repeats(runs, page):
    """Keep the repeat that the run was started with, unless the page has it for the same case, agent and model. Then take the next one.

    A run that is already on the page keeps the number it has there."""
    index = json.loads((page / PAGE_INDEX).read_text()) if (page / PAGE_INDEX).is_file() else []
    given = {entry["id"]: entry["repeat"] for entry in index}

    def group(run, model):
        return run["experiment"], run["case"], run["agent"]["name"], run["agent"].get("version"), model

    earlier = {}
    for entry in index:
        earlier.setdefault(group(entry, entry["model"]), []).append(entry["repeat"] or 0)
    for run in runs:
        if run["id"] in given:
            run["repeat"] = given[run["id"]]
        else:
            numbers = earlier.setdefault(group(run, run["model"]["name"]), [])
            if run["repeat"] in numbers:
                run["repeat"] = max([len(numbers), *numbers]) + 1
            numbers.append(run["repeat"])


def publish(folder):
    runs = convert_run(folder)
    scan(runs)
    with tempfile.TemporaryDirectory() as work:
        tools, converted = Path(work) / "trace-page", Path(work) / "runs"
        download_page(tools, *PAGE_KNOWN, PAGE_INDEX)  # always the page's present script. Only runs are sent, never these files
        require_known_page(tools)
        number_repeats(runs, tools)
        write_runs(runs, converted)
        sent = subprocess.run([sys.executable, "traces.py", "publish", str(converted), "--space", PAGE], cwd=tools, env=page_environment(), capture_output=True)
        if sent.returncode:  # its messages may quote a trace, so they are not shown
            raise SystemExit("The page's own script refused the traces or could not send them.")
    print(f"{len(runs)} traces sent, now checking.")
    check(folder)


def runs_in(folder):
    """All page runs in the JSON files of `folder`, by id, wherever the page keeps them."""
    found = {}

    def look(value):
        if isinstance(value, dict) and "id" in value and isinstance(value.get("steps"), list):  # the page's list has a number there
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
        number_repeats(runs, Path(page))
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


def move(run, folder, fetched, ended_badly, delete_after):
    """Fetch, convert, scan, send, compare, and delete Kaggle's copy if asked to. The page is changed only after all of the run's traces passed the scan."""
    target = folder / run
    if fetched:
        if wrong := changed_files(target, read_checksums(target)):
            raise SystemExit(f"{len(wrong)} files are missing or differ from their checksums. Fetch the run again. Nothing was sent.")
    else:
        fetch(connect(), run, folder)
    if json.loads((target / SETTINGS).read_text()).get("state") == "running" and not ended_badly:
        raise SystemExit(f"{run} never reported its end. If the notebook is really over, add --ended-badly. Nothing was sent.")
    publish(target)
    if delete_after:
        delete(connect(), target, ended_badly)


def without_details(action, *arguments):
    """An error may quote what an agent wrote. Show only its kind and the lines of our scripts it came from."""
    try:
        action(*arguments)
    except Exception as error:
        ours = [f"{Path(frame.filename).name}:{frame.lineno}" for frame in traceback.extract_tb(error.__traceback__) if Path(frame.filename).parent == Path(__file__).parent]
        raise SystemExit(f"Stopped by {type(error).__name__} at {' > '.join(ours)}. Its text is not shown, because it may quote a trace.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("move", "fetch", "publish", "check", "delete"):
        command = commands.add_parser(name)
        command.add_argument("run")
        command.add_argument("--folder", type=Path, default=FOLDER)
        if name in ("move", "delete"):
            command.add_argument("--ended-badly", action="store_true")
        if name == "move":
            command.add_argument("--fetched", action="store_true", help="the run is already in FOLDER")
            command.add_argument("--delete", action="store_true", help="delete Kaggle's copy at the end, FOLDER keeps the raw traces")
    options = parser.parse_args()
    if options.command == "list":
        return list_runs(connect())
    if not RUN.fullmatch(options.run):
        sys.exit(f"{options.run} is not the name of a run")
    folder = options.folder / options.run
    if options.command == "move":
        without_details(move, options.run, options.folder, options.fetched, options.ended_badly, options.delete)
    elif options.command == "fetch":
        fetch(connect(), options.run, options.folder)
    elif options.command == "publish":
        publish(folder)
    elif options.command == "check":
        check(folder)
    else:
        delete(connect(), folder, options.ended_badly)


if __name__ == "__main__":
    main()
