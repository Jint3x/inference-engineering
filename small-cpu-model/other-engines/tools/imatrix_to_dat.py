"""Turn llama.cpp's GGUF importance matrix into the older .dat layout that ik_llama.cpp reads."""
import struct, sys
import numpy as np
from gguf import GGUFReader

r = GGUFReader(sys.argv[1])
data = {t.name: np.array(t.data, dtype=np.float32) for t in r.tensors}
names = [n[:-len(".in_sum2")] for n in data if n.endswith(".in_sum2")]
unseen = 0
with open(sys.argv[2], "wb") as f:
    f.write(struct.pack("i", len(names)))
    for n in names:
        sums, counts = data[n + ".in_sum2"], data[n + ".counts"].reshape(-1, 1)
        sums = sums.reshape(len(counts), -1)
        unseen += int((counts == 0).sum())
        # Experts without calibration data count every column equally, as llama.cpp does.
        values = np.where(counts > 0, sums / np.maximum(counts, 1), 1.0).astype(np.float32).ravel()
        name = n.encode()
        f.write(struct.pack("i", len(name)) + name + struct.pack("ii", 1, values.size) + values.tobytes())
    source = b"converted"
    f.write(struct.pack("ii", 1, len(source)) + source)
print(len(names), "tensors,", unseen, "experts without data")
