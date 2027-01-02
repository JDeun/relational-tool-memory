"""WHEAT. Risk of frozen estimates against the seven population designs."""

import json
import sys
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path
from statistics import mean

LAWS = tuple(permutations((0, Q(1, 2), 1))) + ((Q(1, 2),) * 3,)


def risk(records, truth, method):
    errors = [
        [(Q(x) - y) ** 2 for x, y in zip(record[method], truth, strict=True)]
        for record in records
    ]
    return [mean(col) for col in zip(*errors, strict=True)]


def evaluate(table):
    report = {}
    for n, groups in table.items():
        rows = {}
        for method in groups[0][0]:
            values = [risk(z, t, method) for z, t in zip(groups, LAWS, strict=True)]
            means = [mean(col) for col in zip(*values, strict=True)]
            rows[method] = {"groups": values, "axes": means, "average": mean(means)}
        report[n] = rows
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            default=str,
            sort_keys=True,
        )
    )
