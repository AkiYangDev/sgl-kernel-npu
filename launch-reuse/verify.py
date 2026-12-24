"""Recompute medians from every synchronized sample. Run with Python 3.10+."""

import csv
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


runs = [read("ab.json"), read("repeat.json")]
for case in ("single", "large"):
    medians = {}
    for arm in ("before", "previous", "after"):
        batches = [run[case][arm] for run in runs]
        assert all(len(values) == 30 for values in batches)
        medians[arm] = median(value for batch in batches for value in batch)
        print(case, arm, [median(batch) for batch in batches], medians[arm], "ms")
    for baseline in ("before", "previous"):
        change = medians["after"] / medians[baseline] - 1
        print(f"  latency change vs {baseline}: {change:+.2%}")

for rank in (0, 1):
    for size, replay, samples in read(f"tp2-{rank}.json"):
        assert size == 2 and set(samples) == {"previous", "after"}
        assert all(len(values) == 36 for values in samples.values())
        print(rank, "replay" if replay else "eager", {k: median(v) for k, v in samples.items()})

for impl in ("auto", "torch_native"):
    with (ROOT / f"final-{impl}.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            assert row["accuracy_checked"] == "True"
            print(impl, row["operator"], row["average_device_task_us"], "us")
