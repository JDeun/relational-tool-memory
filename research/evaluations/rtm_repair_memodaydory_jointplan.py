"""Exact eight-read Bellman table with a prior learned from repaired histories."""

from functools import cache
from math import comb

import numpy as np
from rtm_repair_memodaycausedp_exact import _children
from rtm_repair_memodaypartial_exact import _SCALE, _masses

ROOT = (0,) * 7
D = 32**3
DENOM = 4 * D**2
NORMAL = _SCALE**32 * 2 * D
LINKS = ("linked", "unlinked", "reversed")


def calibration():
    # Each earlier comparison asks whether either triple had any error.
    def agree(a, b):
        return a * b + (D - a) * (D - b)

    lo, hi = 31**3, 20**3
    same = 2 * (agree(lo, lo) + agree(hi, hi))
    reverse = 4 * agree(lo, hi)
    return same, (same + reverse) // 2, reverse


def evidence(k):
    if k == 9:
        return (1, 0, 0)
    if k not in range(9):
        raise ValueError("Expected eight calibration rounds")
    return tuple(p**k * (DENOM - p) ** (8 - k) for p in calibration())


def spent(s):
    return sum(s) + sum(s[2:5])


def children(s):
    for a, t, f in _children(s[:5]):
        yield a, t + s[5:], f + s[5:]
    if sum(s[5:]) < 3:
        yield 3, (*s[:5], s[5] + 1, s[6]), (*s[:6], s[6] + 1)


@cache
def outcomes(s):
    # Integer mass for each of three links and three true copying rates.
    good, bad = s[5:]
    lo, hi = ((32 - e) ** good * e**bad * 32 ** (3 - good - bad) for e in (1, 12))
    factors = ((2 * hi, 2 * lo), (hi + lo, hi + lo), (2 * lo, 2 * hi))
    target = _masses(s[:5])
    result = []
    for link in factors:
        for rho in range(3):
            u, v = target[2 * rho : 2 * rho + 2]
            # Both latent regimes equally likely. Preserve site-level marked masses.
            result.append(
                tuple(a * link[0] + b * link[1] for a, b in zip(u, v, strict=True))
            )
    return tuple(result)


def policy():
    """Fill even counterfactual states so all ties and discarded actions can be checked."""
    table = {}
    roots = []
    for k in range(10):
        w = evidence(k)

        def total(values, w=w):
            return sum(
                weight * sum(values[3 * i : 3 * i + 3]) for i, weight in enumerate(w)
            )

        @cache
        def visit(s, total=total, k=k):
            if spent(s) == 8:
                cells = outcomes(s)
                mass, *marks = map(total, zip(*cells, strict=True))
                sizes = (32 - sum(s[:5]), *s[:5])
                flips = tuple(
                    int(n > 0 and 2 * m > mass)
                    for n, m in zip(sizes, marks, strict=True)
                )
                table[k, s] = (-1, flips)
                return tuple(
                    sum(
                        n * (b if flip else cell[0] - b)
                        for n, flip, b in zip(sizes, flips, cell[1:], strict=True)
                    )
                    for cell in cells
                )
            options = []
            for a, left, right in children(s):
                pay = tuple(
                    x + y for x, y in zip(visit(left), visit(right), strict=True)
                )
                options.append((total(pay), -a, pay))
            _, neg, value = max(options)
            table[k, s] = (-neg, ())
            return value

        roots.append(visit(ROOT))
        visit.cache_clear()
    return table, roots


def expected(roots):
    """Rows are earlier link, columns are current link, final axis is copy rate."""
    hits = np.array(roots, dtype=object).reshape(10, 3, 3)
    fixed = np.asarray(hits[9] / (2 * NORMAL), float)
    mix = np.empty((3, 3, 3))
    for j in range(3):
        weights = [comb(8, k) * evidence(k)[j] for k in range(9)]
        if sum(weights) != DENOM**8:
            raise ArithmeticError("Unnormalized calibration")
        mix[j] = sum(p * h for p, h in zip(weights, hits[:9], strict=True)) / (
            2 * NORMAL * DENOM**8
        )
    conditional = []
    for k, row in enumerate(hits):
        w = evidence(k)
        conditional.append(
            sum(x * sum(t) for x, t in zip(w, row, strict=True)) / (6 * NORMAL * sum(w))
        )
    return {
        "agreement": [x / DENOM for x in calibration()],
        "rootHits": conditional,
        "priorByCount": [[x / sum(evidence(k)) for x in evidence(k)] for k in range(9)],
        "calibrated": mix.tolist(),
        "fixed": fixed.tolist(),
    }


def rows(table):
    """One ordered row per state. Absent flags are serialized as minus one."""
    return np.array(
        [
            [k, *s, a, *(flips or (-1,) * 6)]
            for (k, s), (a, flips) in sorted(table.items())
        ],
        np.int8,
    )
