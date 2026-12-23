# One GPU session for many experiments

Kaggle can keep a T4 x2 run queued for hours. `worker.py` is a private Kaggle script that waits in
the queue once, then runs whatever `queue.txt` lists, in order. New lines pushed to the branch while
the session runs are picked up within half a minute, so an experiment can be fixed and run again
without queueing again.

- Only add lines at the end of `queue.txt`. The worker counts lines, so changing old ones has no effect.
- Empty `queue.txt` before starting a new session: a new worker runs every line in it.
- Each experiment gets its own output folder and its own time limit.
- The session ends at a `stop` line, after 12 minutes with nothing to do, or after 6 hours.

The Kaggle notebook needs a T4 x2 accelerator, internet access, and the outputs of two CPU
notebooks as data sources: `../ninfer-all/pack_engine.py` and `../ninfer-all/convert_gguf.py`.

Kaggle returned an empty log for the first session, so the worker now also saves its output as
`worker.log`. Keep an eye on the disk and memory lines after each experiment: the session above ended
early with over 100 GB of models in `/tmp`.

Files attached from other notebooks (`/kaggle/input`) were read at only about 20 to 45 MB/s, so a 14 GiB
model did not load within 7 minutes. Load models from `/tmp`, which reached about 240 MB/s.
