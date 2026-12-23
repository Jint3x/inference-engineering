import os, sys
from pathlib import Path
sys.path.insert(0, os.environ["BENCH_SCRIPT_DIR"])
import bench
bench.PORT = int(os.environ.get("PORT", 8099))
binaries, model = Path(sys.argv[1]), "local/local/" + sys.argv[2]
bench.SAMPLING[model] = eval(sys.argv[3])
for spec in sys.argv[4:]:
    drafter, _, options = spec.partition(":")
    bench.serve_and_measure(binaries, model, drafter and "local/local/" + drafter, options.split(), 256)
