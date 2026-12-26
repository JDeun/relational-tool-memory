"""SKEG. Decision boundaries for equiprobable cells within each sign."""

import json
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_shackle as s


def vector(k, t):
    if k not in (1, 2, 3) or not 0 <= t <= 1:
        raise ValueError("Bad simplex parameters")
    p = (t / k,) * k + ((1 - t) / (4 - k),) * (4 - k)
    return p + p[:k] + tuple(-v for v in p[k:])


def boundary(k, positive, negative, g):
    c = F(k, 4)
    return c + (positive + negative - 2 * c) / (2 + F(1, 10) / (1 + F(g, 2)))


def changes(a, b):
    """Length corrected, length lost under uniform t."""
    if not 0 <= min(a, b) <= max(a, b) <= 1:
        raise ValueError("Boundary outside support")
    delta = abs(a - F(1, 2)) - abs(b - F(1, 2))
    length = abs(a - b)
    return (length + delta) / 2, (length - delta) / 2


def condition(k, u, v):
    x, y = vector(k, u), vector(k, v)
    raw, repeat = s.contrasts(x, y)
    points = []
    for g, w in enumerate((raw, repeat), 1):
        a = boundary(k, u, v, g)
        low, zero, high = (s.dot((1, *vector(k, t)), w) for t in (F(0), a, F(1)))
        if not low < zero < high or zero != 0:
            raise ArithmeticError("The direct signed ridge fit violates the boundary")
        points.append(a)
    fixed, lost = changes(*points)
    verdict = "better" if fixed > lost else "worse" if lost > fixed else "equal"
    return {
        "positive": str(u),
        "negative": str(v),
        "single": str(points[0]),
        "repeat": str(points[1]),
        "fixed": str(fixed),
        "lost": str(lost),
        "verdict": verdict,
    }


def panel(k):
    rows = [
        condition(k, F(u, 10), F(v, 10)) for u, v in product(range(6, 10), range(1, 5))
    ]
    return {
        "rows": rows,
        "counts": {
            name: sum(row["verdict"] == name for row in rows)
            for name in ("better", "worse", "equal")
        },
        "means": {
            name: str(sum(F(row[name]) for row in rows) / len(rows))
            for name in ("fixed", "lost")
        },
    }


if __name__ == "__main__":
    print(json.dumps({k: panel(k) for k in range(1, 4)}, indent=2, sort_keys=True))
