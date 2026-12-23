"""Keep a run's traces in a private Kaggle dataset while the agents work. Used inside the notebook.

    with TraceStore(run, OWNER, settings) as store:
        run_agent(..., trace=store.trace("fix-date-parser", agent=1))

Each run has its own dataset. A new version with everything so far is uploaded every few minutes and once more at the
end. Until then the files are also in /kaggle/working, which survives a cancelled or timed-out run. They are removed from
there once Kaggle lists the last upload with the right sizes, because a notebook's output is harder to delete.
"""
import hashlib, json, logging, os, shutil, tarfile, tempfile, threading, time
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"  # upload progress bars would fill the notebook's log

from names import CHECKSUMS, PACKAGE, SETTINGS, dataset_name, trace_name


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pack(folder, target, settings):
    """Copy the traces as they are now, up to the last complete line, and pack them with settings and checksums."""
    with tempfile.TemporaryDirectory() as copy:
        copy = Path(copy)
        for path in sorted(folder.glob("*.jsonl")):
            data = path.read_bytes()
            (copy / path.name).write_bytes(data[:data.rfind(b"\n") + 1])
        (copy / SETTINGS).write_text(json.dumps(settings, indent=1) + "\n")
        files = sorted(copy.iterdir())
        sums = "".join(f"{sha256(path)}  {path.name}\n" for path in files)
        with tarfile.open(target / PACKAGE, "w:gz") as archive:
            for path in files:
                archive.add(path, path.name)
        shutil.copy(copy / SETTINGS, target)
    (target / CHECKSUMS).write_text(sums)


class TraceStore:
    def __init__(self, run, owner, settings, folder="/kaggle/working/traces", minutes=3):
        self.run, self.handle, self.folder = run, f"{owner}/{dataset_name(run)}", Path(folder) / run
        self.settings = {"run": run, "state": "running", "started": self._now(), **settings}
        self.seconds, self.stopping = minutes * 60, threading.Event()
        self.thread = threading.Thread(target=self._keep_uploading, daemon=True)

    def trace(self, task, agent, attempt=1):
        return self.folder / trace_name(task, agent, attempt)

    def __enter__(self):
        self.folder.mkdir(parents=True)
        self.thread.start()
        return self

    def __exit__(self, kind, error, _):
        self.stopping.set()
        self.thread.join()
        self.settings.setdefault("state_reason", None)
        self.settings.update(state="failed" if kind else "finished", ended=self._now())
        if kind:
            self.settings["state_reason"] = repr(error)[:500]
        for wait in (0, 30, 60, 120):
            time.sleep(wait)
            if (sizes := self._attempt(self.upload)) and self._attempt(lambda: self._arrived(sizes)):
                shutil.rmtree(self.folder)
                print("traces: the last upload arrived complete", flush=True)
                return
        print(f"traces: the last upload is not confirmed, the files stay in {self.folder}", flush=True)

    @staticmethod
    def _now():
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def _keep_uploading(self):
        while not self.stopping.wait(self.seconds):
            self._attempt(self.upload)

    @staticmethod
    def _attempt(action):
        try:
            return action()
        except Exception as error:  # a failed upload must not stop the agents
            print(f"traces: {error!r}"[:600], flush=True)

    def upload(self):
        import kagglehub
        logging.getLogger("kagglehub").setLevel(logging.ERROR)
        began = time.time()
        with tempfile.TemporaryDirectory() as target:
            pack(self.folder, Path(target), {**self.settings, "uploaded": self._now()})
            sizes = {path.name: path.stat().st_size for path in Path(target).iterdir()}
            kagglehub.dataset_upload(self.handle, target, version_notes=self.settings["state"])
        print(f"traces: uploaded {sum(sizes.values()):,} bytes in {time.time() - began:.0f} s", flush=True)
        return sizes

    def _arrived(self, sizes):
        """Ask Kaggle for the files of the newest version until they are the ones just uploaded."""
        from kagglehub.clients import build_kaggle_client
        from kagglesdk.datasets.types.dataset_api_service import ApiListDatasetFilesRequest
        request = ApiListDatasetFilesRequest()
        request.owner_slug, request.dataset_slug = self.handle.split("/")
        for _ in range(12):
            time.sleep(10)
            with build_kaggle_client() as client:
                files = client.datasets.dataset_api_client.list_dataset_files(request).dataset_files
            if {file.name: file.total_bytes for file in files} == sizes:
                return True
        raise TimeoutError(f"Kaggle still lists {[(file.name, file.total_bytes) for file in files]}, expected {sizes}")
