"""A canceled request carries no likelihood. A deadline is evidence."""

import json
from fractions import Fraction as Q


def cell(a, b, fidelity=Q(1)):
    joint = {}
    for x, w, p in [(1, Q(2, 3), a), (-1, Q(1, 3), b)]:
        for y in (-1, 0, 1):
            joint[x, y] = w * (
                p if y == 0 else (1 - p) * (fidelity if y == x else 1 - fidelity)
            )

    def mean(i, j):
        return sum(v * x**i * y**j for (x, y), v in joint.items())

    def plus(y):
        return joint[1, y] / (joint[1, y] + joint[-1, y])

    return {
        "plus": [plus(j) for j in (-1, 0, 1)],
        "cancel": (1 + mean(1, 0)) / 2,
        "short": [mean(1, 0), mean(0, 1), mean(1, 1)],
        "extra": [mean(0, 2), mean(1, 2)],
        "risk": sum(min(joint[1, j], joint[-1, j]) for j in (-1, 0, 1)),
        "missing": 1 - mean(0, 2),
    }


def study():
    a, b = Q(1, 8), Q(3, 4)
    rows = [
        cell(a, b),
        cell(b, a),
        cell(a, a),
        cell(a, b, Q(1, 2)),
        cell(b, a, Q(1, 2)),
    ]
    assert rows[3]["short"] == rows[4]["short"]
    assert rows[3]["plus"][1] < Q(1, 2) < rows[4]["plus"][1]
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
