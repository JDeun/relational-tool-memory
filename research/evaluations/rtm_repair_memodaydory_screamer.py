"""SCREAMER. Concave envelopes for the expected cost of information."""

import json
from fractions import Fraction as F
from itertools import pairwise, product

import rtm_repair_memodaydory_bobwhite as bob


def points(i, x, y, r):
    w = [(16 + i * g) * (8 + x * a) * (8 + y * d) for g, a, d, _ in bob.LATENT]
    den = sum(w) * 256
    results = [(F(0), F(bob.hit(w), sum(w)))]
    for j in bob.ACTIONS:
        branches = []
        for sign in bob.SIG:
            z = bob.read(w, r, j, sign)
            values = bob.values(z, r)
            branches.append(
                [(0, 16 * bob.hit(z))]
                + [(16 * sum(z), values[k]) for k in bob.ACTIONS if k != j]
            )
        for (cx, vx), (cy, vy) in product(*branches):
            results.append((1 + F(cx + cy, den), F(vx + vy, den)))
    assert len(results) == 65
    return results


def slope(a, b):
    return (b[1] - a[1]) / (b[0] - a[0])


def hull(pts):
    best = {}
    for x, y in pts:
        best[x] = max(y, best.get(x, 0))
    result = []
    for p in sorted(best.items()):
        if result and result[-1][1] >= p[1]:
            continue
        while len(result) >= 2 and slope(result[-2], result[-1]) <= slope(
            result[-1], p
        ):
            result.pop()
        result.append(p)
    return result


def combined(r, history):
    axes = (-6, -4, 4, 6)
    priors = (-10, 10) if history else (0,)
    pieces = []
    start = F(0)
    n = len(priors) * len(axes) ** 2
    for i, x, y in product(priors, axes, axes):
        tab = hull(points(i, x, y, r))
        start += tab[0][1]
        for a, d in pairwise(tab):
            pieces.append((slope(a, d), d[0] - a[0], d[1] - a[1]))
    total = [(F(0), start / n)]
    for _, dx, dy in sorted(pieces, reverse=True):
        x, y = total[-1]
        total.append((x + dx / n, y + dy / n))
    return hull(total)


def value(table, cost):
    for a, b in pairwise(table):
        if cost <= b[0]:
            return a[1] + (cost - a[0]) * slope(a, b)
    return table[-1][1]


def minimum(table, goal):
    if table[0][1] >= goal:
        return F(0)
    for a, b in pairwise(table):
        if goal <= b[1]:
            return a[0] + (goal - a[1]) / slope(a, b)
    raise ValueError("unreachable")


def run(level):
    r = (level, 5, 5, 2)
    plain = combined(r, False)
    memory = combined(r, True)
    for c, _ in plain + memory:
        assert value(memory, c) >= value(plain, c)
    goal = plain[-1][1]
    budget = minimum(memory, goal)
    assert value(memory, budget) >= goal and budget <= plain[-1][0]

    def report(table):
        return {
            "values": [str(value(table, F(i, 2))) for i in range(5)],
            "saturation": str(table[-1][0]),
            "frontier": [[str(c), str(v)] for c, v in table],
        }

    return {
        "level": level,
        "plain": report(plain),
        "memory": report(memory),
        "match": str(budget),
        "less": budget < plain[-1][0],
    }


def study():
    return [run(level) for level in (0, 4, 7, 8)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
