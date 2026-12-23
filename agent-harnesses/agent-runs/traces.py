"""Bring traces home from Kaggle. Run with a Python that has the kaggle package.

    traces.py list
    traces.py fetch RUN [--to FOLDER]             download a run and compare every file with its checksum
    traces.py delete RUN --hf OWNER/DATASET       delete a run from Kaggle, once Hugging Face has the same files

`fetch` also takes runs that are still going or ended badly, and says so. `delete` cannot be undone. It refuses unless the
run is over and every file listed in Kaggle's checksums.txt is on Hugging Face in the folder RUN/ with the same content.
It reads the files back from there. A private Hugging Face dataset needs HF_TOKEN.
"""
import argparse, hashlib, json, os, re, shutil, sys, tarfile, tempfile, urllib.error, urllib.request
from pathlib import Path

from names import CHECKSUMS, PACKAGE, RUN, SETTINGS, dataset_name

OWNER = "jint3x"
FOLDER = Path("/mnt/project-files/agent-traces")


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
    wrong = [name for name, value in sums.items() if not (target / name).is_file() or digest(target / name) != value]
    if wrong:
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


def on_hugging_face(repository, run, name):
    """The checksum of a file on Hugging Face, or None if it is not there."""
    request = urllib.request.Request(f"https://huggingface.co/datasets/{repository}/resolve/main/{run}/{name}")
    if token := os.environ.get("HF_TOKEN"):
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return hashlib.file_digest(reply, "sha256").hexdigest()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise SystemExit(f"Hugging Face answered {error.code} for {run}/{name}. Nothing was deleted.")


def delete(api, run, repository, still_running=False):
    with tempfile.TemporaryDirectory() as fresh:
        settings, sums = download(api, run, Path(fresh))
    if settings["state"] == "running" and not still_running:
        raise SystemExit(f"{run} never reported its end. If the notebook is really over, add --ended-badly.")
    missing = [name for name, value in sums.items() if on_hugging_face(repository, run, name) != value]
    if missing:
        raise SystemExit(f"not the same on Hugging Face: {', '.join(missing)}. Nothing was deleted.")
    api.dataset_delete(OWNER, dataset_name(run), no_confirm=True)
    print(f"{run}: {len(sums)} files checked on Hugging Face, deleted from Kaggle.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("fetch", "delete"):
        command = commands.add_parser(name)
        command.add_argument("run")
        if name == "fetch":
            command.add_argument("--to", type=Path, default=FOLDER)
        else:
            command.add_argument("--hf", required=True)
            command.add_argument("--ended-badly", action="store_true")
    options = parser.parse_args()
    if options.command != "list" and not RUN.fullmatch(options.run):
        sys.exit(f"{options.run} is not the name of a run")
    api = connect()
    if options.command == "list":
        list_runs(api)
    elif options.command == "fetch":
        fetch(api, options.run, options.to)
    else:
        delete(api, options.run, options.hf, options.ended_badly)


if __name__ == "__main__":
    main()
