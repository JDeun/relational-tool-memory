"""KAMUT. Evaluate the first time a complete decision becomes irreversible."""

import json
import sys
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from math import comb
from pathlib import Path
from statistics import mean

import rtm_repair_memodaydory_rice as r

HORIZONS = (1000, 10000, 100000)


def read(data):
    return [tuple((a, tuple(ids)) for a, ids in rule) for rule in data["book"]]


def ranges(case):
    starts = {}
    at = 0
    for lo, hi, key in case["segments"]:
        if lo != at or hi < lo or (lo and starts[lo - 1][1] == key):
            raise ValueError("invalid decision intervals")
        starts.update({j: (hi, key) for j in range(lo, hi + 1)})
        at = hi + 1
    if at != case["n"] + 1:
        raise ValueError("incomplete coverage")
    return tuple(starts.values())


@cache
def integrate(table, p):
    n = len(table) - 1
    yes, den = p.numerator, p.denominator
    no = den - yes
    normalizer = den**n
    whole = Counter()
    for j, (_, key) in enumerate(table):
        whole[key] += comb(n, j) * yes**j * no ** (n - j)
    active = {0: 1}
    early = Counter()
    length = 0
    for t in range(n + 1):
        following = Counter()
        for j, mass in active.items():
            hi, key = table[j]
            if j + n - t <= hi:
                reach = mass * den ** (n - t)
                early[key] += reach
                length += t * reach
            else:
                following[j] += mass * no
                following[j + 1] += mass * yes
        active = following
        if not active:
            break
    if active or early != whole or sum(early.values()) != normalizer:
        raise ArithmeticError("early stopping changed terminal distribution")
    return {k: Q(v, normalizer) for k, v in early.items()}, Q(length, normalizer)


def row(book, table, law, p):
    freq, length = integrate(table, p)
    base = r.grade(law, book[0])
    results = [(m, r.grade(law, book[k])) for k, m in freq.items()]
    avg = tuple(sum(m * x[i] for m, x in results) for i in range(4))
    return (*avg, length, avg[3] - base[3])


def margins(rows, h, forced=None):
    diff = [v[-1] - Q(v[4] if forced is None else forced, 32 * h) for v in rows]
    return (
        mean(diff),
        (sum(diff) - max(diff)) / (len(diff) - 1),
        sum(d < 0 for d in diff),
    )


def small(row):
    return [round(float(x), 12) for x in row]


def summarize(rows, n):
    avg = [mean(col) for col in zip(*rows, strict=True)]
    return {
        "groups": list(map(small, rows)),
        "mean": small(avg),
        "early": {h: small(margins(rows, h)) for h in HORIZONS},
        "full": {h: small(margins(rows, h, n)) for h in HORIZONS},
    }


def evaluate(data):
    book = read(data)
    results = []
    ranks = {}
    for i, case in enumerate(data["cases"]):
        a, n = case["a"], case["n"]
        table = ranges(case)
        rows = []
        for law in r.w.LAWS:
            t = law[a % 3]
            p = Q(1, 2) + Q(t if a < 3 else 1 - t, 8)
            rows.append(row(book, table, law, p))
        results.append(
            {"index": i, "a": a, "n": n, "mode": case["mode"], **summarize(rows, n)}
        )
        if case["mode"] == "guard":
            ranks[i] = (margins(rows, 100000)[1], -n, -a)
    idx = max(ranks, key=ranks.get)
    return {
        "winner": idx,
        "winner_margin": str(ranks[idx][0]),
        "metrics": ["hit", "call", "reverse", "score", "length", "score_minus_base"],
        "gaps": ["mean", "minimum_delete_one", "losses"],
        "results": results,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
