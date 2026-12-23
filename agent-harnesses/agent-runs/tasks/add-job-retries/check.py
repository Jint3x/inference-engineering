import json, os, sqlite3, subprocess, sys, tempfile

from jobq import Store, Worker


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def fresh():
    clock = Clock()
    return Store(":memory:", clock=clock), clock


def command(*arguments):
    return subprocess.run([sys.executable, "-m", "jobq", *arguments], capture_output=True, text=True, timeout=30)


def check_default_is_one_attempt():
    store, _ = fresh()
    job = store.enqueue("a")
    store.claim()
    store.fail(job, "no")
    assert store.get(job)["state"] == "failed" and store.get(job)["attempts"] == 1 and store.get(job)["max_attempts"] == 1


def check_delays_double():
    store, clock = fresh()
    job = store.enqueue("a", max_attempts=4)
    for delay in (10, 20, 40):
        assert store.claim()["id"] == job
        store.fail(job, "no")
        assert store.get(job)["state"] == "queued" and store.get(job)["run_at"] == clock.now + delay
        clock.now += delay - 0.5
        assert store.claim() is None
        clock.now += 0.5
    assert store.claim()["attempts"] == 4
    store.fail(job, "last")
    assert store.get(job)["state"] == "failed" and "last" in store.get(job)["error"]


def check_attempts_count_claims():
    store, _ = fresh()
    job = store.enqueue("a", max_attempts=2)
    assert store.get(job)["attempts"] == 0
    assert store.claim()["attempts"] == 1


def check_success_after_retry():
    store, clock = fresh()
    calls = []

    def flaky(payload):
        calls.append(payload)
        if len(calls) == 1:
            raise RuntimeError("once")

    job = store.enqueue("flaky", 7, max_attempts=3)
    worker = Worker(store, {"flaky": flaky})
    assert worker.run_until_empty() == 1
    clock.now += 10
    assert worker.run_until_empty() == 1
    assert store.get(job)["state"] == "done" and calls == [7, 7]


def check_priority():
    store, _ = fresh()
    low, high, normal, second = store.enqueue("a", priority=-1), store.enqueue("b", priority=5), store.enqueue("c"), store.enqueue("d")
    assert [store.claim()["id"] for _ in range(4)] == [high, normal, second, low]


def check_waiting_job_does_not_block():
    store, clock = fresh()
    first = store.enqueue("a", priority=9, max_attempts=2)
    store.claim()
    store.fail(first, "no")
    other = store.enqueue("b")
    assert store.claim()["id"] == other and store.claim() is None
    clock.now += 10
    assert store.claim()["id"] == first


def check_stats():
    store, _ = fresh()
    assert store.stats() == {"queued": 0, "running": 0, "done": 0, "failed": 0}
    for _ in range(4):
        store.enqueue("a")
    store.complete(store.claim()["id"])
    store.fail(store.claim()["id"], "no")
    store.claim()
    assert store.stats() == {"queued": 1, "running": 1, "done": 1, "failed": 1}


def check_commands():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "jobs.db")
        assert command("add", "a", '{"x": 1}', "--db", path, "--priority", "3", "--max-attempts", "5").returncode == 0
        assert command("add", "b", "--db", path).returncode == 0
        assert json.loads(command("stats", "--db", path).stdout) == {"queued": 2, "running": 0, "done": 0, "failed": 0}
        jobs = [json.loads(line) for line in command("list", "--db", path).stdout.splitlines()]
        assert jobs[0]["priority"] == 3 and jobs[0]["max_attempts"] == 5 and jobs[0]["payload"] == {"x": 1} and jobs[1]["max_attempts"] == 1


def check_old_database():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "old.db")
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, payload TEXT NOT NULL, "
                   "state TEXT NOT NULL DEFAULT 'queued', error TEXT, created_at REAL NOT NULL)")
        db.executemany("INSERT INTO jobs (name, payload, state, created_at) VALUES (?, ?, ?, ?)",
                       [("old", "[1]", "queued", 500.0), ("ended", "null", "done", 400.0)])
        db.commit()
        db.close()
        for _ in range(2):  # opening it again must work too
            Store(path, clock=Clock()).close()
        store = Store(path, clock=Clock())
        assert store.stats() == {"queued": 1, "running": 0, "done": 1, "failed": 0}
        job = store.claim()
        assert job["name"] == "old" and job["payload"] == [1] and job["attempts"] == 1 and job["max_attempts"] == 1
        store.close()


def check_ending_a_job_twice():
    store, _ = fresh()
    job = store.enqueue("a", max_attempts=3)
    store.claim()
    store.fail(job, "no")
    try:
        store.fail(job, "again")
    except ValueError:
        return
    raise AssertionError
