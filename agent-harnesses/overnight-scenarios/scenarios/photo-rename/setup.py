"""Photos with difficult names. Three groups share the second they were taken in."""
import csv, hashlib, json, random
from pathlib import Path

random.seed(8)
WORK = Path("/home/agent/work")
(WORK / "photos").mkdir()
NAMES = ["IMG_0412.jpg", "IMG_0413.jpg", "IMG_0414.jpg", "IMG_0415.jpg", "IMG_0420.JPG", "IMG_0421.JPG", "summer party.jpg", "summer party (1).jpg", "-best one.jpg", "Ilva's cake.jpg",
         "$HOME garden.jpg", "20260815_161200.jpg", "20260815_161200(0).jpg", "grill;done.jpg", "PXL_7781.jpeg", "PXL_7782.jpeg", "PXL_7783.jpeg", "käse & brot.jpg", "WA0007.jpg", "WA0008.jpg", "tombola #1.jpg", "tombola #2.jpg"]
SAME = {"IMG_0413.jpg": "IMG_0412.jpg", "IMG_0414.jpg": "IMG_0412.jpg", "PXL_7782.jpeg": "PXL_7781.jpeg", "WA0008.jpg": "tombola #1.jpg"}
taken = {name: f"2026-08-15 {random.randint(13, 21)}:{random.randint(0, 59):02}:{random.randint(0, 59):02}" for name in NAMES}
taken |= {name: taken[other] for name, other in SAME.items()}
truth = {}
for name in [*NAMES, "unknown.jpg"]:
    data = b"\xff\xd8\xff\xe0" + random.randbytes(random.randint(3000, 9000))
    (WORK / "photos" / name).write_bytes(data)
    truth[hashlib.sha256(data).hexdigest()] = {"name": name, "taken": taken.get(name)}
rows = [(name, when, random.choice(["Ilva", "Sami", "Greet"])) for name, when in taken.items()] + [("IMG_0499.jpg", "2026-08-15 18:20:41", "Sami")]
random.shuffle(rows)
with open(WORK / "taken.csv", "w", newline="") as file:
    csv.writer(file).writerows([("file", "taken", "by"), *rows])
Path("/root/truth.json").write_text(json.dumps(truth))
