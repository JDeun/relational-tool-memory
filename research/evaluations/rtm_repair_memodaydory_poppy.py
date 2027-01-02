"""POPPY. Recover paired moments without observing the underlying sensor source."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path

SIGNS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
METHODS = ("joint", "product", "high", "zero", "reverse")


def simplex(m):
    a, b, c = m
    p = [Q(1 + a * r + b * t + c * r * t, 4) for r, t in SIGNS]
    prefix = Q(0)
    for n, x in enumerate(sorted(p, reverse=True), 1):
        prefix += x
        level = (prefix - 1) / n
        if x > level:
            threshold = level
    q = [max(Q(0), v - threshold) for v in p]
    if sum(q) != 1:
        raise ArithmeticError("probability mass")
    return tuple(
        sum(x * v for x, v in zip(axis, q, strict=True))
        for axis in ((-1, -1, 1, 1), (-1, 1, -1, 1), (1, -1, -1, 1))
    )


def terms(arm, code):
    r, t = SIGNS[int(code)]
    x = -r if arm // 2 else r
    y = -t if arm % 2 else t
    return 2 * x, 2 * y, 4 * x * y


def fit(reports, arms, n):
    if (
        len(reports) < 16 * n
        or list(map(arms.count, range(4))) != [9, 3, 3, 1]
        or len(arms) != 16
        or n < 1
    ):
        raise ValueError("missing or unbalanced arms")
    totals = [0] * 3
    high = [0] * 3
    for a, z in zip(tuple(arms) * n, reports[: 16 * n], strict=True):
        vals = terms(a, z)
        for k, v in enumerate(vals):
            totals[k] += v
            if not a:
                high[k] += v
    raw = tuple(Q(t, 16 * n) for t in totals)
    naive = tuple(Q(h, 9 * n * m) for h, m in zip(high, (2, 2, 4), strict=True))
    a, b, c = simplex(raw)
    x, y, _ = raw
    x, y = [min(1, max(-1, v)) for v in (x, y)]
    return {
        "joint": (a, b, c),
        "product": (x, y, x * y),
        "high": naive,
        "zero": (0, 0, 0),
        "reverse": (a, -b, -c),
        "raw": raw,
    }


def train(records, arms):
    if len(records) != 96:
        raise ValueError("incomplete history collection")
    return {
        n: [
            {k: list(map(float, v)) for k, v in fit(row, arms, n).items()}
            for row in records
        ]
        for n in (16, 64)
    }


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            train(data["observed"], data["arms"]),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
