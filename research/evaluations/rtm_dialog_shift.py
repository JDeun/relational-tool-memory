"""Counterfactual reweighting of the entire finite population, not resampling."""

import json
import sys
from fractions import Fraction
from functools import lru_cache
from math import comb
from pathlib import Path


def _error(a, b, m, n):
    if not (m > 0 and 0 <= a <= m and 0 <= b <= m and n > 0):
        raise ValueError("invalid rates or trial count")
    overlap = sum(
        comb(n, k) * min(a**k * (m - a) ** (n - k), b**k * (m - b) ** (n - k))
        for k in range(n + 1)
    )
    return Fraction(overlap, 2 * m**n)


@lru_cache(None)
def detect(a, b, m):
    # Adding iid evidence cannot increase optimal error. Binary search the cut.
    lo, hi = 0, 129
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if _error(a, b, m, mid) <= Fraction(1, 20):
            hi = mid
        else:
            lo = mid
    return {"one": str(_error(a, b, m, 1)), "first_at_5pc": hi if hi < 129 else None}


def boundary(u, v):
    if u == v or u * v > 0:
        return None
    return str(Fraction(-v, u - v))


def cross(catalog, trial, rules):
    n = len(catalog["labels"])
    f, s, labels = (catalog[k] for k in ("first", "second", "labels"))
    mass = sum(map(sum, rules[0]))
    for rule in rules:
        for lines in (rule, zip(*rule, strict=True)):
            assert all(sum(line) * n == mass for line in lines)
    methods = {}
    for name, rows in trial["rows"].items():
        if name in ("oracle", "fixed"):
            continue
        assert len(rows) == n * n
        signal = [0, 0]
        both = [0, 0]
        for k, (i, j, mask, pred) in enumerate(rows):
            old, now = divmod(k, n)
            contradiction = f[i][old] != f[i][now] or s[i][j][old] != s[i][j][now]
            assert contradiction == ((mask & (1 << old)) == 0)
            for r, weights in enumerate(rules):
                signal[r] += weights[old][now] * contradiction
                both[r] += weights[old][now] * (labels[now] == labels[pred])
        own = ("A", "B").index(trial["tag"])
        assert both[own] == trial["metrics"][name]["both"]
        assert signal[own] == trial["metrics"][name]["rejected"]
        methods[name] = {"both": both, "signal": signal, **detect(*signal, mass)}
    uniform = methods["uniform"]["both"]
    assert uniform[0] == uniform[1]
    for entry in methods.values():
        delta = [u - v for u, v in zip(entry["both"], uniform, strict=True)]
        entry.update(gap=delta, boundary=boundary(*delta))
    return {"mass": mass, "methods": methods}


def main(protocol, a, b):
    rules = [protocol[tag]["weights"] for tag in ("A", "B")]
    # Deployment rule depends only on position within the codec x options product.
    for index, weights in enumerate(rules):
        spec = ((32, 5, 2, 1), (2, 1, 5, 2))[index]
        for i, row in enumerate(weights):
            for j, count in enumerate(row):
                assert (
                    count
                    == spec[
                        0
                        if i == j
                        else 1
                        if i // 4 == j // 4
                        else 2
                        if i % 4 == j % 4
                        else 3
                    ]
                )
    return {t["tag"]: cross(protocol[t["tag"]], t, rules) for t in (a, b)}


if __name__ == "__main__":
    print(
        json.dumps(
            main(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:])),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
