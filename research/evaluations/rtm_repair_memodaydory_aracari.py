"""ARACARI. Count response regions by adding hyperplanes one at a time."""

import json
from functools import lru_cache
from itertools import product
from math import gcd


def primitive(x):
    factor = gcd(*x)
    if not factor:
        return ()
    if next(y for y in x if y) < 0:
        factor = -factor
    return tuple(y // factor for y in x)


def restrict(rows, pivot):
    j = next(i for i, v in enumerate(pivot) if v)
    a = pivot[j]
    p = pivot[:j] + pivot[j + 1 :]
    reduced = set()
    for x in rows:
        b = x[j]
        v = x[:j] + x[j + 1 :]
        normal = primitive(tuple(a * c - b * d for c, d in zip(v, p, strict=True)))
        if normal:
            reduced.add(normal)
    return tuple(sorted(reduced))


def rank(rows):
    if not rows:
        return 0
    return 1 + rank(restrict(rows[1:], rows[0]))


@lru_cache(maxsize=32768)
def regions(rows):
    if not rows:
        return 1
    if len(rows) <= 2:
        return 2 ** len(rows)
    if len(rows[0]) == 2:
        return 2 * len(rows)
    return regions(rows[:-1]) + regions(restrict(rows[:-1], rows[-1]))


def edits(base, where):
    return sorted(
        {
            tuple(sorted((*base[:i], new, *base[i + 1 :])))
            for i in where
            for new in range(8)
        }
    )


def normals(sets):
    return tuple(
        sorted({primitive(tuple(21 ** s.count(i) for i in range(8))) for s in sets})
    )


def grid(rows):
    # Precompute partial dot products to enumerate all 4^8 points.
    def half(j):
        return [
            tuple(sum(x[k + j] * v for k, v in enumerate(z)) for x in rows)
            for z in product((-3, -1, 1, 3), repeat=4)
        ]

    left, right = half(0), half(4)
    states = {
        sum((x + y > 0) << i for i, (x, y) in enumerate(zip(a, b, strict=True)))
        for a in left
        for b in right
    }
    return len(states)


def record(start, where):
    sets = edits(start, where)
    rows = normals(sets)
    dim = rank(rows)
    count = regions(rows)
    lower = grid(rows)
    assert lower <= count <= 2 ** len(rows)
    return {
        "edits": len(sets),
        "normals": len(rows),
        "rank": dim,
        "finite": lower,
        "finite_bits": (lower - 1).bit_length(),
        "real": count,
        "real_bits": (count - 1).bit_length(),
    }


def study():
    return {
        name: {"first": record(t, [0]), "any": record(t, range(3))}
        for name, t in (
            ("same", (0, 0, 0)),
            ("two", (0, 0, 1)),
            ("different", (0, 1, 2)),
        )
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
