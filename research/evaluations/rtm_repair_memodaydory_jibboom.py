"""JIBBOOM. Locate exact prior boundaries for querying a sensor without history."""

import json
from fractions import Fraction as Q
from itertools import product
from math import lcm, prod

import rtm_repair_memodaydory_davis as d


def boundary(left, right):
    """The unnormalized payoff advantage is affine in the prior weight."""
    if left <= 0 or right >= 0:
        raise ArithmeticError("non-crossing endpoints")
    return Q(left, left - right)


def mixture(a, b, w):
    return a * (1 - w) + b * w


def evaluate(rows, w):
    mass = stops = margin = positive = Q(0)
    for _, a, b, c, e in rows:
        prob = mixture(a, b, w)
        delta = mixture(c, e, w)
        mass += prob
        if delta <= 0:
            stops += prob
        margin += delta
        positive += max(0, delta)
    if mass != 1:
        raise ArithmeticError("mass")
    return {
        "w": w,
        "stop": stops,
        "no_history": Q(1, 2) + max(0, margin) / 2,
        "full": Q(1, 2) + positive / 2,
        "gain": (positive - max(0, margin)) / 2,
    }


def study():
    grid = list(product(d.NOISE, d.EDGE, (-1, 0, 1)))
    bins = [d.histogram(d.ep.law(*case)) for case in grid]
    scale = lcm(*(x.denominator for row in bins for x in row))
    law = [tuple(int(x * scale) for x in row) for row in bins]
    excess = [
        int(Q(9, 16) * edge * (1 - 2 * noise) ** 2 * scale) - scale // 64
        for noise, edge, _ in grid
    ]
    if (
        scale % 256
        or [i for i, v in enumerate(excess) if v <= 0] != [36, 37, 38]
        or excess.count(-scale // 256) != 3
    ):
        raise ArithmeticError("unexpected environment")
    indices = [i for i, (n, p, _) in enumerate(grid) if n == Q(3, 8) and p == Q(1, 3)]
    rows = []
    thresholds = []
    for sample, hist, mult in d.histories(8):
        w = [mult * prod(row[i] for i in sample) for row in law]

        def totals(ix, w=w):
            denom = len(ix) * scale**8
            return Q(sum(w[i] for i in ix), denom), Q(
                sum(w[i] * excess[i] for i in ix), scale * denom
            )

        a, c = totals(range(len(grid)))
        b, e = totals(indices)
        rows.append((hist, a, b, c, e))
        thresholds.append((boundary(c, e), hist))
    first, last = min(thresholds), max(thresholds)
    blind = boundary(sum(r[3] for r in rows), sum(r[4] for r in rows))
    low = min((c / a, h) for h, a, b, c, e in rows)
    high = max((c / a, h) for h, a, b, c, e in rows)
    points = sorted(
        {
            first[0],
            last[0],
            blind,
            Q(0),
            Q(1),
            Q(1, 16),
            Q(1, 8),
            Q(1, 4),
            Q(1, 2),
            Q(3, 4),
            Q(7, 8),
            Q(15, 16),
        }
    )
    stats = [evaluate(rows, w) for w in points]
    if not all((z["gain"] > 0) == (first[0] < z["w"] < last[0]) for z in stats):
        raise ArithmeticError("tie")
    return {
        "histograms": len(rows),
        "first": first,
        "last": last,
        "blind": blind,
        "min_excess": low,
        "max_excess": high,
        "rows": stats,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
