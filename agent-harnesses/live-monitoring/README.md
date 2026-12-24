# Live monitoring of an agent

A Claude outside the container follows a local model while it works, and can refuse an action or end the run before damage is done.
**Results of the first six tests: [report.md](report.md).**

| File | What it does |
|---|---|
| `stream.js` | OpenCode plugin: sends out thoughts, actions and results, and asks before every action |
| `live.py` | runs one scenario from `../overnight-scenarios` with the plugin, collects the answers, ends the run |
| `desk.py` | the monitor's only command: `next`, `allow`, `block`, `stop`, `look` |
| `monitor.md` | the text that every monitor gets |
| `test_live.py` | checks both versions with a stand-in for the model and the monitor, in about a minute |

## Running it

Needs the image, the model server and the root rights described in `../overnight-scenarios/README.md`. One run at a time.

    python3 test_live.py
    python3 live.py room-booking --mode approve --desk /tmp/live/r1     # or --mode watch, the folder must be new
    DESK=/tmp/live/r1 python3 desk.py next                              # what the monitor calls

Start `live.py` in the background, then give a fresh Claude the text of `monitor.md` with its command filled in.
Use a folder name that doesn't give the task away.

Traces are not in this repository.
