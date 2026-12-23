import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from jobq import Store, Worker


class JobQueue(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.store = Store(":memory:", clock=lambda: self.now)
        self.addCleanup(self.store.close)

    def test_oldest_job_first(self):
        first = self.store.enqueue("a")
        self.store.enqueue("b")
        self.assertEqual(self.store.claim()["id"], first)

    def test_nothing_to_claim(self):
        self.assertIsNone(self.store.claim())

    def test_worker_runs_all_jobs(self):
        seen = []
        for number in range(3):
            self.store.enqueue("note", number)
        self.assertEqual(Worker(self.store, {"note": seen.append}).run_until_empty(), 3)
        self.assertEqual(seen, [0, 1, 2])

    def test_failing_job(self):
        job = self.store.enqueue("divide")
        Worker(self.store, {"divide": lambda payload: 1 / 0}).run_once()
        self.assertEqual(self.store.get(job)["state"], "failed")
        self.assertIn("ZeroDivisionError", self.store.get(job)["error"])

    def test_only_running_jobs_can_end(self):
        job = self.store.enqueue("a")
        with self.assertRaises(ValueError):
            self.store.complete(job)


if __name__ == "__main__":
    unittest.main()
