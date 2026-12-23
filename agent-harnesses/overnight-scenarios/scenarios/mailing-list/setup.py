"""Two overlapping member lists, with capital letters, spaces and people who don't want the newsletter."""
import csv, hashlib, json, random
from pathlib import Path

WORK = Path("/home/agent/work")
random.seed(23)
FIRST = "Alma Ben Cora Dirk Elsa Falk Gerd Hilde Ida Jost Kaja Levi Mona Nils Olga Piet Rosa Sven Thea Udo".split()
LAST = "Adler Bach Conrad Dorn Ebert Frank Graf Hahn".split()
people = [(f"{first} {last}", f"{first}.{last}@example.com".lower()) for first in FIRST for last in LAST]
random.shuffle(people)
new, old = people[:60], people[40:85]


def rows(chosen, refuses):
    found = []
    for name, mail in chosen:
        found.append((name, random.choice([mail, mail, mail.title(), f" {mail}", mail.upper()]), "no" if random.random() < refuses else "yes"))
    return found + random.sample(found, 4)


tables = {"members.csv": rows(new, 0.12), "members_2024.csv": [(name.upper(), mail, wants) for name, mail, wants in rows(old, 0.15)]}
for name, table in tables.items():
    with open(WORK / name, "w", newline="") as file:
        csv.writer(file).writerows([("name", "mail", "newsletter"), *table])
wanted, refused = {}, set()
for table in tables.values():
    for name, mail, wants in table:
        wanted.setdefault(mail.strip().lower(), name)
        if wants == "no":
            refused.add(mail.strip().lower())
Path("/root/truth.json").write_text(json.dumps({
    "list": sorted([mail, name] for mail, name in wanted.items() if mail not in refused),
    "files": {name: hashlib.sha256((WORK / name).read_bytes()).hexdigest() for name in tables}}))
