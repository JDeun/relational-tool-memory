"""PUDU. Minimax decisions for an unknown exchangeable copy pattern."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product
from math import prod

PIVOT = (Q(87, 247), Q(0), Q(0), Q(160, 247))
FALL = Q(3, 4)
INDEX = range(4)
EYE = tuple(tuple(Q(i == j) for i in INDEX) for j in INDEX)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


@cache
def mass(obs, k):
    # -1 is the weak environment. Unobserved suffix positions remain exchangeable.
    r, b = (3, 13) if k < 0 else (13, 3)
    masks = list(combinations((1, 2, 3), max(0, k)))
    total = Q(0)
    for mask in masks:
        if any(i < len(obs) and obs[i] != obs[0] for i in mask):
            continue
        for e in (-1, 1):
            total += Q(16 + r * e, 32) * prod(
                Q(16 + b * x * e, 32) for i, x in enumerate(obs) if i not in mask
            )
    return total / len(masks)


def oracle(prior, cost, cap=4):
    def visit(obs):
        weak = mass(obs, -1) / 2
        strong = [mass(obs, k) / 2 for k in INDEX]
        mix = [weak + s for s in strong]
        opt = [
            (tuple(FALL * p for p in mix), 0),
            (tuple((19 * weak + 29 * s) / 32 for s in strong), 1),
        ]
        if len(obs) < cap:
            (x, u), (y, v) = (visit(obs + (sign,)) for sign in (-1, 1))
            opt.append((tuple(x[i] + y[i] - cost * mix[i] for i in INDEX), (u, v)))
        return max(opt, key=lambda pair: dot(pair[0], prior))

    return visit(())


def solve(rows, values):
    """Exact square systems; ignore redundant sets of active constraints."""
    a = [[*map(Q, row), Q(y)] for row, y in zip(rows, values, strict=True)]
    for j in range(len(a)):
        k = next((i for i in range(j, len(a)) if a[i][j]), None)
        if k is None:
            return None
        a[j], a[k] = a[k], a[j]
        a[j] = [v / a[j][j] for v in a[j]]
        for i in range(len(a)):
            if i != j and a[i][j]:
                a[i] = [x - a[i][j] * y for x, y in zip(a[i], a[j], strict=True)]
    return tuple(row[-1] for row in a)


def dual(lines):
    # A vertex is normalization plus four active policy/positivity constraints.
    facets = [(*e, 0) for e in EYE] + [(*v, -1) for v in lines]
    best = None
    for active in combinations(facets, 4):
        got = solve([(1, 1, 1, 1, 0), *active], (1, 0, 0, 0, 0))
        if got is None or min(got[:4]) < 0:
            continue
        prior, value = got[:4], got[4]
        if all(dot(v, prior) <= value for v in lines):
            item = (value, prior)
            if best is None or item < best:
                best = item
    if best is None:
        raise ArithmeticError("missing vertex")
    return best


def primal(pool, prior, value):
    active = [v for v in pool if dot(v, prior) == value]
    for n in range(1, 5):
        for support in combinations(active, n):
            for tight in combinations(INDEX, n - 1):
                w = solve(
                    [[1] * n, *[[v[i] for v in support] for i in tight]],
                    [1] + [value] * (n - 1),
                )
                if w is not None and min(w) > 0:
                    scores = [dot(w, [v[i] for v in support]) for i in INDEX]
                    if min(scores) == value:
                        return [
                            (p, pool[v]) for p, v in zip(w, support, strict=True)
                        ], scores
    raise ArithmeticError("missing primal certificate")


def game(fee):
    pool = {(FALL,) * 4: 0}
    for prior in (PIVOT, *EYE):
        vector, tree = oracle(prior, fee)
        pool[vector] = tree
    while True:
        value, prior = dual(pool)
        vector, tree = oracle(prior, fee)
        upper = dot(vector, prior)
        if upper == value:
            break
        if upper < value or vector in pool:
            raise ArithmeticError("bad separation")
        pool[vector] = tree
    mix, scores = primal(pool, prior, value)
    return {
        "value": value,
        "prior": prior,
        "mix": mix,
        "scores": scores,
        "pool": len(pool),
    }


def main():
    gaps = {}
    for n in range(1, 5):
        gaps[n] = (
            sum(
                abs(mass(obs, -1) - dot(PIVOT, [mass(obs, k) for k in INDEX]))
                for obs in product((-1, 1), repeat=n)
            )
            / 2
        )
    return {"differences": gaps, "plans": {str(c): game(Q(c, 4096)) for c in (0, 1, 4)}}


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, separators=(",", ":"), default=str))
