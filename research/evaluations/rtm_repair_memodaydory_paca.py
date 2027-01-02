"""PACA. Robust stopping against arbitrary fixed partitions of four calls."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

PARTS = tuple(
    "".join(map(str, p))
    for p in product(range(4), repeat=4)
    if p[0] == 0 and all(p[i] <= 1 + max(p[:i]) for i in range(1, 4))
)
N = len(PARTS)
FALL = Q(3, 4)


def dot(a, b):
    return sum(u * v for u, v in zip(a, b, strict=True))


@cache
def mass(obs, partition):
    strong = partition is not None
    r, b = (7, 1) if strong else (1, 7)
    groups = partition if strong else "0123"
    signs = {}
    for i, x in enumerate(obs):
        if signs.setdefault(groups[i], x) != x:
            return Q(0)
    return sum(
        Q(8 + e * r, 16) * prod(Q(8 + e * b * x, 16) for x in signs.values())
        for e in (-1, 1)
    )


@cache
def terms(obs):
    w = mass(obs, None) / 2
    s = [mass(obs, p) / 2 for p in PARTS]
    return tuple(w + v for v in s), tuple((9 * w + 15 * v) / 16 for v in s)


def oracle(prior, cost, cap=4):
    def visit(obs):
        masses, trust = terms(obs)
        choices = [(tuple(FALL * m for m in masses), 0), (trust, 1)]
        if len(obs) < cap:
            (a, l), (b, r) = (visit(obs + (x,)) for x in (-1, 1))
            choices.append(
                (
                    tuple(
                        x + y - cost * m for x, y, m in zip(a, b, masses, strict=True)
                    ),
                    (l, r),
                )
            )
        return max(choices, key=lambda t: dot(t[0], prior))

    return visit(())


def restricted(lines):
    # max sum y_j under A y <= 1, y >= 0. All entries of A are positive.
    n = len(lines[0])
    m = len(lines)
    if not n or any(len(row) != n or min(row) <= 0 for row in lines):
        raise ValueError("payoffs must be positive")
    table = [
        list(map(Q, row)) + [Q(i == j) for j in range(m)] + [Q(1)]
        for i, row in enumerate(lines)
    ]
    table.append([Q(-1)] * n + [Q(0)] * (m + 1))
    basis = list(range(n, n + m))
    while True:
        # Bland ordering keeps degenerate pivots deterministic.
        j = next((k for k, x in enumerate(table[-1][:-1]) if x < 0), None)
        if j is None:
            break
        i = min(
            (k for k in range(m) if table[k][j] > 0),
            key=lambda k: (table[k][-1] / table[k][j], basis[k]),
        )
        basis[i] = j
        pivot = [x / table[i][j] for x in table[i]]
        table[i] = pivot
        for k, row in enumerate(table):
            if k != i and row[j]:
                table[k] = [x - row[j] * z for x, z in zip(row, pivot, strict=True)]
    scale = table[-1][-1]
    prior = [Q(0)] * n
    for i, j in enumerate(basis):
        if j < n:
            prior[j] = table[i][-1] / scale
    weights = [x / scale for x in table[-1][n : n + m]]
    if min(prior + weights) < 0 or sum(prior) != 1 or sum(weights) != 1:
        raise ArithmeticError("normalization")
    if (
        min(dot(weights, v) for v in zip(*lines, strict=True)) != 1 / scale
        or max(dot(prior, v) for v in lines) != 1 / scale
    ):
        raise ArithmeticError("restricted gap")
    return 1 / scale, prior, weights


def game(cost):
    short = [Q(16, 21)] + [Q(0)] * (N - 2) + [Q(5, 21)]
    if any(dot(short, oracle(short, cost, n)[0]) != FALL for n in range(4)):
        raise ArithmeticError("short bound")
    pool = {(FALL,) * N: 0}
    for p in (short, [Q(1, N)] * N):
        v, t = oracle(p, cost)
        pool[v] = t
    while True:
        value, prior, w = restricted(tuple(pool))
        v, t = oracle(prior, cost)
        if dot(prior, v) == value:
            break
        if dot(prior, v) < value or v in pool:
            raise ArithmeticError("invalid constraint")
        pool[v] = t
    return {
        "value": value,
        "prior": prior,
        "mix": [(x, t) for x, t in zip(w, pool.values(), strict=True) if x],
        "scores": [dot(w, v) for v in zip(*pool, strict=True)],
        "pool": len(pool),
    }


if __name__ == "__main__":
    out = {
        "partitions": PARTS,
        "plans": {str(c): game(Q(c, 4096)) for c in (0, 1, 4, 16)},
    }
    print(json.dumps(out, default=str, separators=(",", ":"), sort_keys=True))
