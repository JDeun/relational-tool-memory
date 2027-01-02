"""TOOTHBILL. Inclusion-exclusion via exact Gram matrix rank updates."""

import json
from functools import lru_cache
from math import gcd


def count(rows):
    gram = tuple(
        tuple(sum(a * b for a, b in zip(r, s, strict=True)) for s in rows) for r in rows
    )
    return polynomial(gram)


@lru_cache(maxsize=4096)
def polynomial(g):
    # Signed subset counts by rank: (-1)^(size - rank).
    # If a vector is zero conditional on current selections, all remaining
    # subsets pair off according to its absence or presence.
    if not g:
        return (1,)
    if any(row[i] == 0 for i, row in enumerate(g)):
        return (0,)
    if len(g) == 1:
        return (1, 1)
    a = g[0][0]
    z = g[0][1:]
    tail = tuple(row[1:] for row in g[1:])
    neg = polynomial(tail)
    if any(a * row[i] == z[i] * z[i] for i, row in enumerate(tail)):
        return neg
    sub = tuple(
        tuple(a * y - u * v for y, v in zip(row, z, strict=True))
        for row, u in zip(tail, z, strict=True)
    )
    d = gcd(*(gcd(*r) for r in sub))
    if d > 1:
        sub = tuple(tuple(x // d for x in r) for r in sub)
    pos = (0, *polynomial(sub))
    size = max(len(pos), len(neg))
    return tuple(
        a + b
        for a, b in zip(
            pos + (0,) * (size - len(pos)), neg + (0,) * (size - len(neg)), strict=True
        )
    )


def design(marks, ratio):
    rows = set()
    for i in range(len(marks)):
        for a in range(8):
            x = list(marks)
            x[i] = a
            rows.add(tuple(ratio ** x.count(j) for j in range(8)))
    return sorted(rows, reverse=True)


def study():
    out = {}
    for ratio in (2, 3, 7, 21):
        v = {}
        for name, marks in (
            ("different", [6, 4, 2]),
            ("two", [6, 4, 4]),
            ("same", [6, 6, 6]),
        ):
            rows = design(marks, ratio)
            coeff = count(rows)
            assert sum(coeff[::2]) == sum(coeff[1::2])
            v[name] = {"count": sum(coeff), "coefficients": coeff, "normals": len(rows)}
        out[str(ratio)] = v
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
