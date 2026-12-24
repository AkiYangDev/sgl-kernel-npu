"""Recompute all kernel counts and interval unions from the public extracts."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def union(spans):
    total = 0
    right = 0
    for a, b in sorted(spans):
        assert 0 <= a <= b
        total += max(0, b - max(a, right))
        right = max(right, b)
    return total


def rows(name):
    with (root / name).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


kernels = defaultdict(list)
with gzip.open(root / "compute.csv.gz", "rt", newline="") as f:
    for row in csv.DictReader(f):
        kernels[row["tag"]].append(
            (int(row["launch_ns"]), int(row["start_ns"]), int(row["end_ns"]),
             "attention" in (row["op"] + row["kernel"]).lower())
        )

samples = defaultdict(list)
matched = 0
windows = rows("windows.csv")
assert len({(w["tag"], w["case"], w["iteration"]) for w in windows}) == len(windows) == 54
for w in windows:
    t = w["tag"]
    a, b = int(w["start_ns"]), int(w["end_ns"])
    selected = [(x, y, attn) for h, x, y, attn in kernels[t] if a <= h < b]
    matched += len(selected)
    times = [(x, y) for x, y, _ in selected]
    attention = [(x, y) for x, y, keep in selected if keep]
    busy = union(times)
    gap = max(y for _, y in times) - min(x for x, _ in times) - busy
    samples[t, w["case"]].append(dict(
        wall_ms=(b-a) / 1e6, prepare_ms=int(w["prepare_ns"]) / 1e6,
        encode_ms=int(w["encode_ns"]) / 1e6, tasks=len(times), active_ms=busy / 1e6,
        gap_ms=gap / 1e6, attn_count=len(attention), attn_ms=union(attention) / 1e6,
    ))

assert matched == sum(map(len, kernels.values())) == 80628
for r in rows("timelines.csv"):
    data = samples.pop((r["tag"], r["case"]))
    assert len(data) == 3
    for key in data[0]:
        value = median(x[key] for x in data)
        assert abs(value - float(r[key])) <= 0.000501, (r, key, value)
assert not samples
print(f"Verified {len(windows)} windows and {matched} compute kernels.")
