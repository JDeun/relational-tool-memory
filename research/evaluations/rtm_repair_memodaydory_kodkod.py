"""KODKOD. Keep individual intervention records and estimate address distributions."""

import json
import random
from itertools import product

SEED = 1804101
BINS = tuple(product((-1, 1), repeat=4))


def observe(rng, a, b):
    s = rng.choice((-1, 1))
    means = (5 * a + s, 4 * b - 2 * s, 6 * a * b + s, 5 * s)
    return tuple(1 if rng.randrange(16) < 8 + k else -1 for k in means)


def aggregate(records):
    hist = [[0] * 4 for _ in BINS]
    for i, row in enumerate(records):
        if row["id"] != i or not 0 <= row["address"] < 4:
            raise ValueError("invalid observation lineage")
        k = BINS.index(tuple(row["reports"]))
        hist[k][row["address"]] += 1
    return hist


def collect(rng, count):
    out = []
    for j, (a, b) in enumerate(product((-1, 1), repeat=2)):
        for _ in range(count):
            reports = observe(rng, a, b)
            out.append({"id": len(out), "reports": reports, "address": j})
    return {"records": out, "counts": aggregate(out)}


if __name__ == "__main__":
    print(
        json.dumps(
            collect(random.Random(SEED), 64), sort_keys=True, separators=(",", ":")
        )
    )
