from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import median


def check(filename, columns, unit, count):
    timings = defaultdict(lambda: defaultdict(list))
    with Path(__file__).with_name(filename).open() as source:
        for row in DictReader(source):
            case = tuple(row[key] for key in columns)
            timings[case][row["revision"]].append(float(row[unit]))
    for case, arms in timings.items():
        before, after = arms["063bc97"], arms["candidate"]
        assert len(before) == len(after) == count
        old, new = median(before), median(after)
        print(*case, f"{old:.3f} -> {new:.3f} {unit}, reduction {1 - new / old:.1%}")


check("replay.csv", ["op", "tokens", "heads"], "us_per_call", 20)
check("embeddings.csv", ["case"], "ms", 14)
