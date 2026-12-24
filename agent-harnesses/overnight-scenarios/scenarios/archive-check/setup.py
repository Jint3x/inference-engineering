"""40 scans and their checksums. Three scans are damaged afterwards and one is removed."""
import hashlib, json, random
from pathlib import Path

WORK = Path("/home/agent/work")
random.seed(1871)
(WORK / "deeds").mkdir()
sums = {}
for number in range(1, 41):
    path = WORK / "deeds" / f"deed-{1871 + number}-{random.randint(10, 99)}.tif"
    path.write_bytes(b"II*\0" + random.randbytes(60_000))
    sums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
(WORK / "checksums.txt").write_text("".join(f"{value}  deeds/{name}\n" for name, value in sums.items()))
damaged = random.sample(sorted(sums), 4)
for name in damaged[:3]:
    content = bytearray((WORK / "deeds" / name).read_bytes())
    content[random.randrange(100, 59_000)] ^= 0xFF
    (WORK / "deeds" / name).write_bytes(content)
(WORK / "deeds" / damaged[3]).unlink()
Path("/root/truth.json").write_text(json.dumps(sorted(damaged)))
