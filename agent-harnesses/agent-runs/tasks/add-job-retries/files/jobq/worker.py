"""Runs jobs with the functions registered for their names."""


class Worker:
    def __init__(self, store, handlers):
        self.store = store
        self.handlers = handlers

    def run_once(self):
        """Run one job. Returns the job as it is afterwards, or None if there was nothing to do."""
        job = self.store.claim()
        if job is None:
            return None
        try:
            self.handlers[job["name"]](job["payload"])
        except KeyError as error:
            self.store.fail(job["id"], f"KeyError: {error}")
        except Exception as error:
            self.store.fail(job["id"], f"{type(error).__name__}: {error}")
        else:
            self.store.complete(job["id"])
        return self.store.get(job["id"])

    def run_until_empty(self):
        """Run jobs until none can be claimed. Returns how many were run."""
        count = 0
        while self.run_once() is not None:
            count += 1
        return count
