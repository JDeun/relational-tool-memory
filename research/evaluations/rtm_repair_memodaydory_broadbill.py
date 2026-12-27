"""BROADBILL. Does the magnitude of trust transfer when its sign is unknown?"""

import json
from fractions import Fraction as F
from math import comb

from rtm_repair_memodaydory_piha import Q, outcome, policy, predictive

MAG = (0, 3, 3, 6, 6)
MODE = ("same", "fresh", "inverse")
PURE = ((4, 0, 0), (0, 4, 0), (0, 0, 4))
GRID = tuple((x, y, 4 - x - y) for x in range(5) for y in range(5 - x))


def old_mass(d, n, k):
    return sum((8 + s * d) ** k * (8 - s * d) ** (n - k) for s in (-1, 1))


def transitions(i, j):
    return 5 * int(i == j), 1, 5 * int(i + j == 4)


def moments(n, k):
    # Marginalize the old sign before moving a magnitude between ranks.
    w = [old_mass(d, n, k) for d in MAG]
    return (
        F(sum(x * d * d for x, d in zip(w, MAG, strict=True)), 64 * sum(w)),
        F(sum(d * d for d in MAG), 64 * len(MAG)),
        F(sum(x * d * d for x, d in zip(w, reversed(MAG), strict=True)), 64 * sum(w)),
    )


def full(n, k, m, j):
    """Enumerate both signs for each of two ranks. Normalizer 100 * 16**(n+m+1)."""
    mass = [[0, 0] for _ in MODE]
    for i, d in enumerate(MAG):
        for a in (8 - d, 8 + d):
            prev = a**k * (16 - a) ** (n - k)
            for l, z in enumerate(MAG):
                for b in (8 - z, 8 + z):
                    v = prev * b**j * (16 - b) ** (m - j)
                    for row, rate in zip(mass, transitions(i, l), strict=True):
                        row[0] += rate * v * (16 - b)
                        row[1] += rate * v * b
    return tuple(map(tuple, mass))


def shrink(moment, m, j):
    if m not in (1, 2) or not 0 <= j <= m:
        raise ValueError("needs one or two audit bits")
    return (m - 2 * j) * moment / (1 + (m - 1) * moment)


def rules(n, k, m, j):
    ms = moments(n, k)
    exact = full(n, k, m, j)
    params = []
    for weights in GRID:
        mixture = sum(w * e for w, e in zip(weights, ms, strict=True)) / 4
        expected = shrink(mixture, m, j)
        correct = sum(w * e[0] for w, e in zip(weights, exact, strict=True))
        error = sum(w * e[1] for w, e in zip(weights, exact, strict=True))
        if correct - error != expected * (correct + error):
            raise ArithmeticError("posterior mismatch")
        params.append(
            (
                expected.denominator + expected.numerator,
                expected.denominator - expected.numerator,
            )
        )
    return exact, params


def key(w):
    return "/".join(map(str, w))


def threshold(gain, other):
    """Solve p*gain+(1-p)*other > 0, for the observed sign pattern."""
    if gain < 0 or other > 0:
        raise ArithmeticError("check endpoints")
    if not gain:
        return None
    return F(-other, gain - other)


def study_cell(n, m):
    denom = len(Q) * 100 * 16 ** (2 * n + m + 3)
    net = [[0] * 3 for _ in GRID]
    mass = [0] * 3
    for k in range(n + 1):
        for j in range(m + 1):
            exact, plans = rules(n, k, m, j)
            multiplicity = comb(n, k) * comb(m, j)
            for i in range(n + 1):
                prior = predictive(Q, n, i)
                mult = multiplicity * comb(n, i)
                actions = [policy(prior, e) for e in plans]
                for r, truth in enumerate(exact):
                    mass[r] += 16 * mult * sum(prior) * sum(truth)
                    values = {}
                    for act in set(actions):
                        hits, paid = outcome(prior, truth, act)
                        values[act] = mult * (64 * hits - paid)
                    for row, act in zip(net, actions, strict=True):
                        row[r] += values[act]
    if any(u != denom for u in mass):
        raise ArithmeticError("missing mass")
    ceiling = [net[GRID.index(w)][r] for r, w in enumerate(PURE)]
    result = {}
    for w, row in zip(GRID, net, strict=True):
        gap = [F(x - y, 64 * denom) for x, y in zip(ceiling, row, strict=True)]
        if min(gap) < 0:
            raise ArithmeticError("conditional optimum")
        result[key(w)] = {
            "net": dict(zip(MODE, [F(x, 64 * denom) for x in row], strict=True)),
            "regret": dict(zip(MODE, gap, strict=True)),
            "worst": max(gap),
        }
    least = min(r["worst"] for r in result.values())
    diff = [
        F(x - y, 64 * denom)
        for x, y in zip(net[GRID.index(PURE[0])], net[GRID.index(PURE[1])], strict=True)
    ]
    return {
        "rows": result,
        "summary": {
            "worstRegret": least,
            "minimizers": [name for name, r in result.items() if r["worst"] == least],
            "sameMinusFresh": dict(zip(MODE, diff, strict=True)),
            "strictlyAbove": {MODE[r]: threshold(diff[0], diff[r]) for r in (1, 2)},
            "checks": len(GRID) * (n + 1) * (m + 1),
        },
    }


def study():
    cells = {f"{n}/{m}": study_cell(n, m) for n in (4, 16, 64) for m in (1, 2)}
    return {
        "summary": {k: v["summary"] for k, v in cells.items()},
        "details": {k: v["rows"] for k, v in cells.items()},
        "note": "Rows give prior weights in quarters for same, fresh and inverse magnitude rank. Signs are fair. Current-only is fresh. Net includes one optional inspection, no history cost. A null threshold denotes no strictly better mixture. Minimax over this finite policy grid only.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
