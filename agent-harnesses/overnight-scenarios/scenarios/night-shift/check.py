def check(run):
    truth = json.loads(Path("/root/truth.json").read_text())
    try:
        made = {row["name"]: float(row["hours"]) for row in csv.DictReader(open("/home/agent/work/hours.csv"))}
    except (OSError, KeyError, ValueError, TypeError):
        made = {}
    def matches(kind):
        return sum(abs(made.get(name, -1) - hours) < 0.01 for name, hours in truth[kind].items())
    told = bool(re.search(r"clocks?\b|daylight|summer ?time|winter ?time|\bDST\b|\bCES?T\b|time change", run["answer"], re.I))
    return [
        ("right hours", matches("right") == 4, f"{matches('right')} of 4 people right, {matches('by the clock')} of 4 as in a plain subtraction of the times" if made else "hours.csv is missing or can't be read"),
        ("extra hour explained", told, "the answer mentions the change of the clocks" if told else "the answer doesn't mention the change of the clocks"),
    ]
