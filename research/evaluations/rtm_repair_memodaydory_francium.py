"""FRANCIUM. Forecast equivalence before and after one optional source check."""

import json
from collections import Counter
from itertools import combinations, product

SIGNS = (-1, 1)
WORLDS = tuple(product(SIGNS, repeat=2))
OBS = tuple(product((-2, 0, 2), SIGNS, SIGNS))
SOURCES = "NPC"


def grid(total):
    for a in range(total + 1):
        for b in range(total - a + 1):
            for c in range(total - a - b + 1):
                yield a, b, c, total - a - b - c


def probe(row, source, z):
    """Update the old mass first. Drop a common factor of 4 or 6."""
    if source not in tuple(SOURCES) or z not in SIGNS:
        raise ValueError("expected N, P or C and a sign")
    return tuple(
        m * {"N": 2 + z * h * d, "P": 2 + z * h, "C": 3 + 2 * z * d}[source]
        for m, (h, d) in zip(row, WORLDS, strict=True)
    )


def sign(v):
    return 1 if v >= 0 else -1


def signature(row):
    a, b, c, e = row
    total = a + b + c + e
    h, d, k = c + e - a - b, b + e - a - c, a + e - b - c
    # u=2x/5, v=3y/4, t=3j/4. The normalizer is strictly positive.
    # Scale S0 after removing |t| by 80, S1 likewise by 20, S0*S1 by 20.
    return tuple(
        (
            sign(j * (32 * x * total + 45 * y * k)),
            sign(j * (15 * y * d + 6 * x * h)),
            sign(6 * x * y * d + 15 * h),
            j,
        )
        for x, y, j in OBS
    )


def evidence(row):
    return {
        "none": (signature(row),),
        **{s: tuple(signature(probe(row, s, z)) for z in SIGNS) for s in SOURCES},
    }


def partition(table, options):
    counts = Counter()
    split = {}
    for responses in table.values():
        before = responses["none"]
        after = tuple(responses[s] for s in options)
        counts[before, after] += 1
        split.setdefault(before, set()).add(after)
    sizes = [len(values) for values in split.values()]
    return {
        "classes": len(counts),
        "bits": (len(counts) - 1).bit_length(),
        "singletons": sum(value == 1 for value in counts.values()),
        "split_classes": sum(n > 1 for n in sizes),
        "max_parts": max(sizes),
    }


def witness(table, source):
    prior = {}
    for right, outputs in table.items():
        left = prior.setdefault(outputs["none"], right)
        if table[left][source] == outputs[source]:
            continue
        for k, z in enumerate(SIGNS):
            for i, obs in enumerate(OBS):
                pair = [table[r][source][k][i] for r in (left, right)]
                if pair[0] != pair[1]:
                    return {
                        "rows": [left, right],
                        "sign": z,
                        "updated": [probe(r, source, z) for r in (left, right)],
                        "xsum_y_j": obs,
                        "before": outputs["none"][0][i],
                        "after": pair,
                    }
    return None


def audit():
    table = {r: evidence(r) for r in grid(20)}
    if len(table) != 1771:
        raise ArithmeticError("invalid grid size")
    profiles = {
        "".join(s) or "none": partition(table, s)
        for k in range(4)
        for s in combinations(SOURCES, k)
    }
    return {
        "rows": len(table),
        "observations": len(OBS),
        "optional": profiles,
        "witnesses": {s: witness(table, s) for s in SOURCES},
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
