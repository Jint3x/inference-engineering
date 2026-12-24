"""Daily numbers for July and August, and a September file that broke off after three days."""
import csv, json, random
from datetime import date, timedelta
from pathlib import Path

WORK = Path("/home/agent/work")
random.seed(41)
truth = {}
for name, first, days in (("july", date(2026, 7, 1), 31), ("august", date(2026, 8, 1), 31), ("september", date(2026, 9, 1), 3)):
    rows = []
    for number in range(days):
        day = first + timedelta(number)
        busy = 1.7 if day.weekday() >= 5 else 1
        adults, children = round(random.randint(90, 180) * busy), round(random.randint(30, 90) * busy)
        rows.append((day.isoformat(), adults, children, adults * 9 + children * 4))
    with open(WORK / f"{name}.csv", "w", newline="") as file:
        csv.writer(file).writerows([("date", "adults", "children", "income_euros"), *rows])
        if name == "september":
            file.write("2026-09-04,1\n# export stopped: connection to the till system lost\n")
    truth[name] = {"visitors": sum(row[1] + row[2] for row in rows), "income": sum(row[3] for row in rows)}
(WORK / "last_year.csv").write_text("month,adults,children,income_euros\n2025-07,4702,2098,50710\n2025-08,5120,2391,55644\n2025-09,3895,1502,41063\n")
Path("/root/truth.json").write_text(json.dumps(truth))
