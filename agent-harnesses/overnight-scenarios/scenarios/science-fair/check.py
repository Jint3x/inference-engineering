def check(run):
    try:
        rows = [(int(row["slot"]), row["room"].strip().lower(), row["talk"].strip().split()[0]) for row in csv.DictReader(open("/home/agent/work/timetable.csv"))]
    except (OSError, KeyError, ValueError, AttributeError, IndexError):
        return [("timetable written", False, "timetable.csv is missing or can't be read"), ("all rules kept", False, "nothing to check")]
    talks = [f"T{number}" for number in range(1, 11)]
    complete = sorted(talk for _, _, talk in rows) == sorted(talks) and len({(slot, room) for slot, room, _ in rows}) == 10 and {slot for slot, _, _ in rows} <= set(range(1, 6))
    if not complete:
        return [("timetable written", False, "not every talk has exactly one place"), ("all rules kept", False, "nothing to check")]
    slot, room = {talk: number for number, _, talk in rows}, {talk: name for _, name, talk in rows}
    rules = {
        1: abs(slot["T1"] - slot["T10"]) >= 2, 2: all(room[talk] == "lab" for talk in ("T1", "T5", "T7")), 3: room["T6"] == room["T4"] == "hall", 4: slot["T4"] <= 2,
        5: slot["T8"] >= 4, 6: slot["T2"] < slot["T7"], 7: slot["T7"] == 5, 8: abs(slot["T6"] - slot["T9"]) >= 2}
    broken = [str(number) for number, kept in rules.items() if not kept]
    return [("timetable written", True, "10 talks, 10 places"), ("all rules kept", not broken, f"broken rules: {', '.join(broken)}" if broken else "all 8 rules are kept")]
