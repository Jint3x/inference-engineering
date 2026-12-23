# jobq

A job queue in one SQLite file.

```python
from jobq import Store, Worker

store = Store("jobs.db")
store.enqueue("greet", {"name": "Ada"})
Worker(store, {"greet": lambda payload: print("Hello", payload["name"])}).run_until_empty()
```

A job is "queued", "running", "done" or "failed".

| Command | What it does |
|---|---|
| `python3 -m jobq add NAME [PAYLOAD] --db FILE` | adds a job, PAYLOAD is JSON |
| `python3 -m jobq list --db FILE` | prints all jobs, one JSON object per line |

Run the tests with `python3 -m unittest discover tests`.
