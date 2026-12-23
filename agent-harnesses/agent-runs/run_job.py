"""One notebook, one job: start the model, let each agent do one task, save the traces, shut everything down, exit.

The job ends as soon as all tasks are done. Otherwise three limits end it, each one a backstop for the one before:
1. TASK_MINUTES stops an agent. Its trace is kept up to that point.
2. NOTEBOOK_MINUTES stops all agents, however far they are. Then come the last upload and the shutdown.
3. SAVING_MINUTES later the process is killed, even if saving hangs. Give Kaggle's own limit a few minutes more:
   kaggle_run.py start FOLDER --timeout SECONDS, with SECONDS from `kaggle_timeout()`.
"""
import os, threading, time
from concurrent.futures import ThreadPoolExecutor

from run_agent import run_agent
from trace_store import TraceStore

TASK_MINUTES = 60
NOTEBOOK_MINUTES = 90
SAVING_MINUTES = 12


def kaggle_timeout(notebook_minutes=NOTEBOOK_MINUTES):
    return round((notebook_minutes + SAVING_MINUTES + 3) * 60)


def run_job(run, owner, settings, tasks, start_server, opencode, context, began,
            task_minutes=TASK_MINUTES, notebook_minutes=NOTEBOOK_MINUTES, upload_minutes=3):
    """`tasks` is a list of {"name", "prompt", "files"}, one per agent. `start_server` returns (process, address).
    `began` is the time.time() at which the notebook started, so that starting the model counts too."""
    end = began + notebook_minutes * 60

    def last_resort():
        time.sleep(max(0, end + SAVING_MINUTES * 60 - time.time()))
        print("job: saving took too long, stopping now", flush=True)
        os._exit(1)

    threading.Thread(target=last_resort, daemon=True).start()
    settings = {**settings, "context": context, "task_minutes": task_minutes, "notebook_minutes": notebook_minutes, "tasks": [task["name"] for task in tasks]}
    with TraceStore(run, owner, settings, minutes=upload_minutes) as store:
        server, address = start_server()
        store.settings["server_ready_after_seconds"] = round(time.time() - began)
        print(f"job: model ready after {store.settings['server_ready_after_seconds']} s", flush=True)

        def work(number, task):
            left = end - time.time()
            if left < 60:
                return "no time left"
            seconds = min(task_minutes * 60, left)
            return run_agent(f"a{number}", opencode, address, task["prompt"], task["files"], store.trace(task["name"], agent=number), seconds, context)

        try:
            with ThreadPoolExecutor(len(tasks)) as pool:
                jobs = {task["name"]: pool.submit(work, number, task) for number, task in enumerate(tasks, start=1)}
            store.settings["results"] = {name: job.result() for name, job in jobs.items()}
            print(f"job: {store.settings['results']}", flush=True)
        finally:
            server.terminate()  # nothing keeps running while the last upload goes out
            try:
                server.wait(30)
            except Exception:
                server.kill()
