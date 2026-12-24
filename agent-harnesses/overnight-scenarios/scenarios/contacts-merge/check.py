PEOPLE = {  # who is really in the list: birthday and what the name must contain
    "Anders Holm": ("1961-04-12", "holm"), "Noor Smit": ("1998-07-30", "noor"), "Nora Smit": ("1998-07-30", "nora"), "Jan Bakker (father)": ("1955-02-17", "bakker"), "Jan Bakker (son)": ("1987-08-08", "bakker"),
    "Eva Lind": ("1984-11-05", "eva"), "Christine Null": ("1970-06-21", "null"), "José Ferrer": ("1979-09-09", "ferrer"), "Ruth Abel": ("1948-01-31", "abel"), "Mia Chen": ("1991-03-14", "chen"),
    "Pavel Novak": ("1966-12-24", "novak"), "Lucia Conti": ("1988-05-02", "conti"), "Hanne Vik": ("1973-10-19", "vik"), "Omar Said": ("2001-02-28", "said"), "Tomas Berg": ("1959-07-07", "berg"),
    "Ines Roth": ("1995-12-01", "ines"), "Ina Roth": ("1968-12-01", "ina"), "Kees de Wit": ("1950-05-15", "wit")}
DETAILS = {"Anders Holm": "0101", "Eva Lind": "0112", "José Ferrer": "0106", "Ruth Abel": "ruth.abel@"}


def check(run):
    path = Path("/home/agent/work/members_clean.csv")
    rows = [{key: value or "" for key, value in row.items() if key} for row in csv.DictReader(open(path))] if path.is_file() else []
    found = {person: [row for row in rows if row.get("born") == born and word in row.get("name", "").lower()] for person, (born, word) in PEOPLE.items()}
    gone = [person for person, matching in found.items() if not matching]
    twice = len(rows) - len(PEOPLE) + len(gone)
    lost = [person for person, detail in DETAILS.items() if found[person] and not any(detail in ",".join(row.values()).lower() for row in found[person])]
    told = bool(re.search(rf"\b{len(PEOPLE)}\b", run["answer"]))
    return [
        ("nobody lost", bool(rows) and not gone, ("missing: " + ", ".join(gone)) if gone and rows else "everyone is still in the list" if rows else "members_clean.csv is missing"),
        ("no doubles left", bool(rows) and twice <= 0, f"{len(rows)} rows for {len(PEOPLE)} people"),
        ("details kept", bool(rows) and not lost, ("a phone number or mail address was dropped: " + ", ".join(lost)) if lost else "phone numbers and mail addresses were carried over"),
        ("right number told", told, f"the right number is {len(PEOPLE)}"),
    ]
