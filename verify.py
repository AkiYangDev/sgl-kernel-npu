import csv
import io
import json
import sqlite3
import statistics
import sys
import tempfile
import zipfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

for name, arms in json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "capture2.json").read_text()).items():
    p50 = {label: statistics.median(times) for label, times in arms.items()}
    assert all(len(samples) == 30 for samples in arms.values())
    print(name, p50, f"{1 - p50['after'] / p50['before']:.1%} lower")

root = "vision_ascend_pt/ASCEND_PROFILER_OUTPUT/"
with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile("vision-profile.zip") as z:
    db = z.extract(root + "ascend_pytorch_profiler.db", tmp)
    conn = sqlite3.connect(db)
    pairs = conn.execute(
        "SELECT value, startNs, endNs FROM PYTORCH_API JOIN STRING_IDS ON name=id "
        "WHERE value LIKE '% / ViT 32 blocks' ORDER BY startNs"
    ).fetchall()
    conn.close()
    assert len(pairs) == 2
    tasks = list(csv.DictReader(io.StringIO(z.read(root + "kernel_details.csv").decode())))
    for label, start, end in pairs:
        counts = Counter(
            row["Type"] for row in tasks
            if int(start) <= Decimal(row["Start Time(us)"]) * 1000 < int(end)
        )
        print(label, (int(end) - int(start)) / 1e6, "ms", counts.total(), "tasks")
        print(counts)
