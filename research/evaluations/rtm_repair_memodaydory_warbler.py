"""WARBLER. One additional interaction is needed for a correlated pair."""

import json
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_tailorbird as t
from rtm_repair_memodaydory_tailorbird import b


def rank(cols):
    mat = [list(map(F, row)) for row in cols]
    start = 0
    for j in range(len(mat[0])):
        pivot = next((i for i in range(start, len(mat)) if mat[i][j]), None)
        if pivot is None:
            continue
        mat[start], mat[pivot] = mat[pivot], mat[start]
        v = mat[start]
        for i in range(start + 1, len(mat)):
            z = mat[i][j] / v[j]
            mat[i] = [a - z * y for a, y in zip(mat[i], v, strict=True)]
        start += 1
    return start


def channel(s, u):
    matrix = {}
    for x, y in product(b.SIG, repeat=2):
        a = 8 + 5 * s * x
        c = 8 + 5 * u * y
        matrix[x, y] = a * c + 16 * a * (s * x == u * y)
    return matrix


def check(m):
    base = m[-1, -1]
    ax = F(m[1, -1], base)
    by = F(m[-1, 1], base)
    odds = F(m[1, 1] * base, m[1, -1] * m[-1, 1])
    for (x, y), v in m.items():
        assert base * ax ** (x == 1) * by ** (y == 1) * odds ** (x == y == 1) == v
    return odds


def study():
    basis = [(1, g, x, y, a, x * y) for g, x, y, a in b.LATENT]
    ranks = [rank([r[:i] for r in basis]) for i in (5, 6)]
    cases = flips = changed = 0
    total = F(0)
    worst = (F(-1), ())
    ratios = set()
    for s, u in product(b.SIG, repeat=2):
        m = channel(s, u)
        ratios.add(check(m))
        for i, x, y in t.priors():
            w = t.expand(t.initial(i, x, y))
            ground = [v * m[row[1], row[2]] for v, row in zip(w, b.LATENT, strict=True)]
            independent = [
                v * (8 + 5 * s * row[1]) * (8 + 5 * u * row[2])
                for v, row in zip(w, b.LATENT, strict=True)
            ]
            a = t.moments(ground)
            d = t.moments(independent)
            delta = abs(F(a[1], a[0]) - F(d[1], d[0]))
            total += delta
            worst = max(worst, (delta, (i, x, y, s, u)))
            flips += t.decide(a)[0] != t.decide(d)[0]
            changed += t.decide(a)[1] != t.decide(d)[1]
            cases += 1
    return {
        "rank": ranks,
        "cases": cases,
        "mean": float(total / cases),
        "max": str(worst[0]),
        "example": worst[1],
        "odds": sorted(map(str, ratios)),
        "flips": flips,
        "changed": changed,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
