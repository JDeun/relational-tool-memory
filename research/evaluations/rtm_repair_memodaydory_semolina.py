"""SEMOLINA. Stop on the first constant rectangle of attainable count totals."""

import json
import sys
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_farro as f

LAWS = tuple(product((1, 7), repeat=2)) + ((4, 4),)
ORDERS = ("role", "wire", "interleave")


def prefix(g, a, b):
    n = len(g)
    p = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(n):
            diff = i + a < n and j + b < n and g[i][j] != g[i + a][j + b]
            p[i + 1][j + 1] = p[i + 1][j] + p[i][j + 1] - p[i][j] + diff
    return p


def total(p, i, j, x, y):
    return p[x][y] - p[x][j] - p[i][y] + p[i][j]


def detector(g):
    down = prefix(g, 1, 0)
    right = prefix(g, 0, 1)

    def same(i, j, x, y):
        # Endpoints are inclusive. No internal edge changes its policy.
        return total(down, i, j, x, y + 1) == 0 and total(right, i, j, x + 1, y) == 0

    return same


def terminals(g, order):
    n = len(g) - 1
    seq = {
        "role": [0] * n + [1] * n,
        "wire": [1] * n + [0] * n,
        "interleave": [0, 1] * n,
    }[order]
    same = detector(g)
    active = {(0, 0): 1}
    r = c = 0
    for a in seq + [None]:
        nxt = Counter()
        for (i, j), ways in active.items():
            if same(i, j, i + n - r, j + n - c):
                yield (r, c, i, j, ways)
            else:
                if a is None:
                    raise ArithmeticError("singleton did not stop")
                nxt[i, j] += ways
                nxt[i + (a == 0), j + (a == 1)] += ways
        r += a == 0
        c += a == 1
        active = nxt


@cache
def weight(q, t, k):
    # rho=q/8 so p=1/2+q/64.
    return (32 + q) ** k * (32 - q) ** (t - k)


def audit(g, order, refs):
    n = len(g) - 1
    den = 64 ** (2 * n)
    dist = [Counter() for _ in LAWS]
    cost = Counter()
    terminal_states = 0
    for r, c, i, j, ways in terminals(g, order):
        terminal_states += 1
        factor = ways * 64 ** (2 * n - r - c)
        for h, (p, q) in enumerate(LAWS):
            m = factor * weight(p, r, i) * weight(q, c, j)
            dist[h][g[i][j]] += m
            cost[h] += m * (r + c)
    for d, ref in zip(dist, refs, strict=True):
        if {k: Q(v, den) for k, v in d.items()} != ref:
            raise ArithmeticError("early stop changed a decision probability")
    return {
        "states": terminal_states,
        "pairs": [round(float(Q(cost[h], den)), 10) for h in range(len(LAWS))],
    }


def evaluate(g):
    refs = [f.mix(g, Q(32 + p, 64), Q(32 + q, 64)) for p, q in LAWS]
    return {
        "rho_eighths": LAWS,
        "plans": {name: audit(g, name, refs) for name in ORDERS},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())["indices"]),
            sort_keys=True,
        )
    )
