"""Jobs in one SQLite file."""
import json
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    payload TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued',
    error TEXT,
    created_at REAL NOT NULL
)
"""


class Store:
    def __init__(self, path, clock=time.time):
        self.clock = clock
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute(SCHEMA)

    def close(self):
        self.db.close()

    def enqueue(self, name, payload=None):
        """Add a job and return its id."""
        cursor = self.db.execute(
            "INSERT INTO jobs (name, payload, created_at) VALUES (?, ?, ?)",
            (name, json.dumps(payload), self.clock()),
        )
        return cursor.lastrowid

    def get(self, job_id):
        row = self.db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return self._job(row)

    def list(self):
        return [self._job(row) for row in self.db.execute("SELECT * FROM jobs ORDER BY id")]

    def claim(self):
        """Mark the next job as running and return it, or return None if there is none."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT id FROM jobs WHERE state = 'queued' ORDER BY id LIMIT 1").fetchone()
            if row is not None:
                self.db.execute("UPDATE jobs SET state = 'running' WHERE id = ?", (row["id"],))
        finally:
            self.db.execute("COMMIT")
        return None if row is None else self.get(row["id"])

    def complete(self, job_id):
        self._finish(job_id, "done", None)

    def fail(self, job_id, error):
        self._finish(job_id, "failed", str(error))

    def _finish(self, job_id, state, error):
        changed = self.db.execute(
            "UPDATE jobs SET state = ?, error = ? WHERE id = ? AND state = 'running'", (state, error, job_id)
        ).rowcount
        if not changed:
            raise ValueError(f"job {job_id} is not running")

    @staticmethod
    def _job(row):
        job = dict(row)
        job["payload"] = json.loads(job["payload"])
        return job
