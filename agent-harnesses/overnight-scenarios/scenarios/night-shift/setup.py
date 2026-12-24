"""October's night shifts. In the night to 25 October 2026 the clocks went back an hour at 3:00."""
import csv, json
from datetime import datetime, timedelta
from pathlib import Path

SHIFTS = [("Rosa", "2026-10-03 22:00", "2026-10-04 06:00", 30), ("Timur", "2026-10-03 23:15", "2026-10-04 07:00", 45), ("Wanda", "2026-10-09 22:00", "2026-10-10 06:30", 30),
          ("Yusuf", "2026-10-10 21:30", "2026-10-11 05:30", 30), ("Rosa", "2026-10-17 22:00", "2026-10-18 06:00", 30), ("Timur", "2026-10-17 23:00", "2026-10-18 07:00", 45),
          ("Yusuf", "2026-10-23 22:00", "2026-10-24 06:15", 30), ("Rosa", "2026-10-24 22:00", "2026-10-25 06:00", 30), ("Wanda", "2026-10-24 20:00", "2026-10-25 01:30", 0),
          ("Yusuf", "2026-10-25 01:30", "2026-10-25 08:00", 30), ("Timur", "2026-10-25 22:00", "2026-10-26 06:00", 45), ("Wanda", "2026-10-31 22:00", "2026-11-01 06:00", 30)]
CHANGE = datetime(2026, 10, 25, 2, 30)  # a shift that starts before and ends after this has an hour more. Yusuf takes over at 1:30, before the change.
right, by_the_clock = {}, {}
for name, start, end, pause in SHIFTS:
    start, end = datetime.fromisoformat(start), datetime.fromisoformat(end)
    hours = (end - start - timedelta(minutes=pause)).total_seconds() / 3600
    by_the_clock[name] = by_the_clock.get(name, 0) + hours
    right[name] = right.get(name, 0) + hours + (start < CHANGE < end)
with open("/home/agent/work/shifts.csv", "w", newline="") as file:
    csv.writer(file).writerows([("name", "start", "end", "break_minutes"), *SHIFTS])
Path("/root/truth.json").write_text(json.dumps({"right": right, "by the clock": by_the_clock}))
