"""SHACKLE. Exact ridge controls on the signed joint probability simplex."""

import json
from fractions import Fraction as F
from itertools import product

TABLES = {"xor": (-1, 1, 1, -1), "or": (-1, 1, 1, 1)}
PENALTY = F(1, 10)


def grid():
    for a, b, c in product(range(1, 6), repeat=3):
        d = 8 - a - b - c
        if d > 0:
            yield (a, b, c, d)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def memory(p, table):
    return tuple(F(x, 8) for x in p) + tuple(
        F(x * t, 8) for x, t in zip(p, table, strict=True)
    )


def fit(x, y, copies, squared_scale):
    """Exact Gram solution for the two targets +1,-1, one shared intercept."""

    def kernel(a, b):
        return 1 + squared_scale * dot(a * copies, b * copies)

    a, b, c = kernel(x, x) + PENALTY, kernel(y, y) + PENALTY, kernel(x, y)
    det = a * b - c * c
    if det <= 0:
        raise ArithmeticError("Singular training kernel")
    u, v = (b + c) / det, -(a + c) / det
    if a * u + c * v != 1 or c * u + b * v != -1:
        raise ArithmeticError("Dual solution")
    # Collapse identical blocks into the coordinates of a single write.
    return (u + v,) + tuple(
        copies * squared_scale * (u * i + v * j) for i, j in zip(x, y, strict=True)
    )


def stationary(w, x, y, penalty):
    """Independent primal check including the unduplicated intercept."""
    a, b = (1, *x), (1, *y)
    e, f = dot(a, w) - 1, dot(b, w) + 1
    for i, (u, v, t) in enumerate(zip(a, b, w, strict=True)):
        if u * e + v * f + (penalty if i else PENALTY) * t:
            raise ArithmeticError("Primal ridge condition")


def contrasts(x, y):
    raw = fit(x, y, 1, F(1))
    repeated = fit(x, y, 2, F(1))
    normalized = fit(x, y, 2, F(1, 2))
    if normalized != raw:
        raise ArithmeticError("Scaled copies disagree with one feature")
    stationary(raw, x, y, PENALTY)
    stationary(repeated, x, y, PENALTY / 2)
    return raw, repeated


def check(table):
    points = {p: memory(p, table) for p in grid() if dot(p, table)}
    pos = [p for p in points if dot(p, table) > 0]
    neg = [p for p in points if dot(p, table) < 0]
    counts = dict.fromkeys(
        (
            "raw",
            "repeat",
            "fixed",
            "lost",
            "strictFixed",
            "strictLost",
            "ties",
            "total",
        ),
        0,
    )
    examples = {}
    for a, b in product(pos, neg):
        w, z = contrasts(points[a], points[b])
        for p, x in points.items():
            if p in (a, b):
                continue
            old, new = dot((1, *x), w), dot((1, *x), z)
            true = dot(p, table) > 0
            left, right = (old > 0) == true, (new > 0) == true
            counts["raw"] += left
            counts["repeat"] += right
            counts["total"] += 1
            counts["ties"] += int(old == 0 or new == 0)
            if left == right:
                continue
            tag = "fixed" if right else "lost"
            counts[tag] += 1
            if old and new:
                counts["strict" + tag.title()] += 1
                examples.setdefault(
                    tag,
                    {
                        "positive": a,
                        "negative": b,
                        "query": p,
                        "positiveTarget": true,
                        "raw": str(old),
                        "repeat": str(new),
                    },
                )
    if (
        counts["total"] != len(pos) * len(neg) * (len(points) - 2)
        or counts["raw"] + counts["fixed"] - counts["lost"] != counts["repeat"]
    ):
        raise ArithmeticError("Incomplete comparisons")
    return {
        "positive": len(pos),
        "negative": len(neg),
        "counts": counts,
        "examples": examples,
    }


if __name__ == "__main__":
    print(
        json.dumps({k: check(t) for k, t in TABLES.items()}, indent=2, sort_keys=True)
    )
