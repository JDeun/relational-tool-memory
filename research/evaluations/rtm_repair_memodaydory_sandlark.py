"""A second report can change the relevance of the first."""

import json
from fractions import Fraction as Q
from itertools import product


def compare(p, a, b):
    x = p * a
    y = (1 - p) * b
    return {
        "posterior": str(x / (x + y)),
        "fixed": str(1 - y),
        "full": str(1 - min(x, y)),
        "flips": x <= y,
        "loss": str(max(Q(0), y - x)),
    }


def study():
    rows = [
        (i, a, b, compare(Q(i, 16), Q(a, 8), Q(b, 8)))
        for i, a, b in product(range(1, 16), range(1, 8), range(1, 8))
    ]
    skips = [v for i, a, b, v in rows if i > 8]
    return {
        "total": len(rows),
        "skip": len(skips),
        "changes": sum(v["flips"] for v in skips),
        "losses": sum(Q(v["loss"]) > 0 for v in skips),
        "maximum": str(max(Q(v["loss"]) for v in skips)),
        "edit": [compare(Q(i, 16), Q(1, 8), Q(7, 8)) for i in (15, 12)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
