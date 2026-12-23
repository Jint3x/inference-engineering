"""One notebook, one job: start the model, let each agent do one task, save the traces, shut everything down, exit.

The job ends as soon as all tasks are done. Otherwise three limits end it, each one a backstop for the one before:
1. TASK_MINUTES stops an agent. Its trace is kept up to that point.
2. NOTEBOOK_MINUTES stops all agents, however far they are. Then come the last upload and the shutdown.
3. SAVING_MINUTES later the process is killed, even if saving hangs. Give Kaggle's own limit a few minutes more:
   kaggle_run.py start FOLDER --timeout SECONDS, with SECONDS from `kaggle_timeout()`.
"""
import os, signal, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor

from names import RUN, trace_name
from run_agent import MODEL, check_task, run_agent
from trace_store import TraceStore

TASK_MINUTES = 60
NOTEBOOK_MINUTES = 90
SAVING_MINUTES = 12


def kaggle_timeout(notebook_minutes=NOTEBOOK_MINUTES):
    return round((notebook_minutes + SAVING_MINUTES + 3) * 60)


def stop(server):
    """End the server and everything it started. `start_server` gives it a process group of its own for that."""
    server.terminate()
    try:
        server.wait(30)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL) if os.getpgid(server.pid) == server.pid else server.kill()


def version(binary):
    return subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True, timeout=60).stdout.strip()


def run_job(run, owner, settings, tasks, start_server, opencode, context, began,
            task_minutes=TASK_MINUTES, notebook_minutes=NOTEBOOK_MINUTES, upload_minutes=3, model=MODEL, sampling=None):
    """`tasks` is a list of {"name", "prompt", "files", "check", "repeat"}, one per agent, see tasks.py. `repeat` is 1, 2, 3 for
    repeats of the same task, also across notebooks, and 1 if left out. `start_server` returns (process, address) and may add
    logs to the folder it is given. `model` and `sampling` go into OpenCode's settings.
    The trace page compares runs by experiment (the task set, unless `settings` names another), case, repeat and agent version.
    `began` is the time.time() at which the notebook started, so that starting the model counts too."""
    end = began + notebook_minutes * 60

    def last_resort():
        time.sleep(max(0, end + SAVING_MINUTES * 60 - time.time()))
        print("job: saving took too long, stopping now", flush=True)
        os._exit(1)

    threading.Thread(target=last_resort, daemon=True).start()
    experiment = settings.get("experiment") or RUN.fullmatch(run)["tasks"]
    traces = [{"agent": f"a{number}", "experiment": experiment, "case": task["name"], "repeat": task.get("repeat", 1), "result": None} for number, task in enumerate(tasks, start=1)]
    names = [trace_name(trace["case"], number, trace["repeat"]) for number, trace in enumerate(traces, start=1)]
    settings = {**settings, "experiment": experiment, "harness": f"opencode {version(opencode)}", "context": context, "task_minutes": task_minutes,
                "notebook_minutes": notebook_minutes, "traces": dict(zip(names, traces))}
    with TraceStore(run, owner, settings, minutes=upload_minutes) as store:
        server, address = start_server(store.folder)
        store.settings["server_ready_after_seconds"] = round(time.time() - began)
        print(f"job: model ready after {store.settings['server_ready_after_seconds']} s", flush=True)

        def work(number, task):
            left = end - time.time()
            if left < 60:
                traces[number - 1]["result"] = "no time left"
                return
            seconds = min(task_minutes * 60, left)
            trace = traces[number - 1]
            trace["result"] = run_agent(f"a{number}", opencode, address, task["prompt"], task["files"], store.folder / names[number - 1], seconds, context, model, sampling)
            if task.get("check"):
                trace.update(check_task(f"a{number}", task["check"]))
            print(f"job: {names[number - 1]}: {trace['result']}, {trace.get('check', 'no check')}", flush=True)

        try:
            with ThreadPoolExecutor(len(tasks)) as pool:
                jobs = [pool.submit(work, number, task) for number, task in enumerate(tasks, start=1)]
            for job in jobs:
                job.result()
        finally:
            stop(server)  # nothing keeps running while the last upload goes out
