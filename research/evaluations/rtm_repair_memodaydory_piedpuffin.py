"""Matched and crossed calibration writes with persistent sensor interactions."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

S = (1, -1)


def corners(interact):
    return [t for t in product(S, repeat=4) if interact or prod(t) == 1]


def likelihood(writes, interact=False):
    signs = corners(interact)

    def score(a, r):
        return sum(
            prod(
                3 if o == t[i] * (a if contrast else 1) else 1
                for o, (i, contrast) in zip(r, writes, strict=True)
            )
            for t in signs
        )

    rows = {r: tuple(score(a, r) for a in S) for r in product(S, repeat=len(writes))}
    assert sum(map(sum, rows.values())) == len(signs) * 2 * 4 ** len(writes)
    return rows


def measure(writes, interact=False):
    t = likelihood(writes, interact)
    post = {r: Q(a, a + b) for r, (a, b) in t.items()}
    return {
        "n": len(writes),
        "posterior": sorted(set(post.values())),
        "accuracy": Q(sum(max(row) for row in t.values()), sum(map(sum, t.values()))),
    }


def study():
    results = []
    for z in (False, True):
        rows = []
        for use in product((0, 1), repeat=4):
            sites = [i for i, b in enumerate(use) if b]
            w = [(0, True)] + [(i, False) for i in sites]
            a = measure(w, z)
            control = measure([(i, True) for i, _ in w], z)
            assert control["posterior"] == [Q(1, 2)]
            rows.append({"sites": sites, "measured": a, "control": control["accuracy"]})
        results.append(rows)
    return results


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
