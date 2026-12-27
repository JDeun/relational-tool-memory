"""Separate a hidden routing swap from a value reversal."""

import json
from itertools import pairwise, product
from statistics import NormalDist

SIG = (-1, 1)
HIDDEN = list(product(SIG, repeat=2))
ACTIONS = ("ordinary", "force", "mute", "invert")


def mean(a, b, m, n, act, r=1):
    x = a * r if act == "ordinary" else 1
    v = b * x * {"ordinary": 1, "force": 1, "mute": 0, "invert": -1}[act]
    return m * a * x + n * v


def accuracy(means):
    points = sorted(set(means))
    # Equal-prior normal components. A duplicate can only credit one label.
    edges = [
        -float("inf"),
        *[(a + b) / 2 for a, b in pairwise(points)],
        float("inf"),
    ]
    return sum(
        NormalDist(x).cdf(edges[i + 1]) - NormalDist(x).cdf(edges[i])
        for i, x in enumerate(points)
    ) / len(means)


def study():
    out = {}
    for m, n in product((0.5, 1, 2, 3), repeat=2):
        for a, b in HIDDEN:
            assert all(
                mean(a, b, m, n, "ordinary", r)
                == r * (m + n * a * b)
                == mean(-a, -b, m, n, "ordinary", r)
                for r in SIG
            )
        row = {}
        for act in ACTIONS:
            values = [mean(a, b, m, n, act) for a, b in HIDDEN]
            known = [accuracy([mean(a, a * g, m, n, act) for a in SIG]) for g in SIG]
            row[act] = {
                "distinct": len(set(values)),
                "joint": accuracy(values),
                "given": known,
                "avg": sum(known) / 2,
            }
        out[f"{m},{n}"] = row
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
