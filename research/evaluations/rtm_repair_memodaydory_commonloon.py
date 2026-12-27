"""Threshold-count audit on all continuous contrast values, with strict ties."""

import itertools
import json
from collections import Counter
from fractions import Fraction as Q

U = tuple(Q(i, 16) for i in range(-16, 17))
M = tuple(Q(i, 8) for i in range(-8, 9))
V = Q(3, 4)


def active(u, m):
    return u - abs(m) * V <= 0 < u + abs(m) * V


def audit(u):
    edges = sorted({-V, V} | {-u / m for m in M if m and abs(u / m) <= V})
    points = edges + [(a + b) / 2 for a, b in itertools.pairwise(edges)]
    states = {tuple(u + m * v > 0 for m in M) for v in points}
    flags = [len({s[i] for s in states}) == 2 for i in range(len(M))]
    assert flags == [active(u, m) for m in M]
    count = len(states)
    assert count == (1 + sum(flags) if u else 3)
    return {
        "u": str(u),
        "reads": sum(flags),
        "states": count,
        "bits": (count - 1).bit_length(),
        "skip": len(M) - sum(flags),
    }


def study():
    rows = list(map(audit, U))
    return {
        "rows": rows,
        "bits": dict(Counter(r["bits"] for r in rows)),
        "initial": sum(r["skip"] for r in rows),
        "reversible": sum(r["skip"] for r in rows if r["reads"]),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
