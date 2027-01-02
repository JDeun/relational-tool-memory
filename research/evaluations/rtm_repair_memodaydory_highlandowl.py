"""Two indistinguishable diagnostics with distinct repair posteriors."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_snowgrebe as t

D = Q(13, 16)
A = ((Q(3, 4),) * 3, (Q(1, 3),) * 3)
B = ((Q(7, 8), Q(7, 8), Q(21, 37)), tuple(Q(n, 196) for n in (74, 61, 61)))
DATA = tuple(product((-1, 1), repeat=6))


def copy(a):
    return (D - a * a) / (1 - a * a)


def prob(x, w, k):
    v = Q(0)
    for h in (-1, 1):
        mass = w[1][k] / 2
        for i, a in enumerate(w[0]):
            s = (2 * t.bit(k, i) - 1) * h
            rho = copy(a)
            assert 0 <= rho < 1
            left, right = x[2 * i : 2 * i + 2]
            mass *= (1 + left * s * a) / 2
            mass *= rho * (left == right) + (1 - rho) * (1 + right * s * a) / 2
        v += mass
    return v


@cache
def rows(w):
    out = tuple(tuple(prob(x, w, k) for k in t.C) for x in DATA)
    assert sum(sum(r) for r in out) == 1
    return out


def combine(p):
    return tuple(
        tuple(p * u + (1 - p) * v for u, v in zip(a, b))
        for a, b in zip(rows(A), rows(B))
    )


def decision(r):
    y = sum(r)
    return (
        tuple(2 * x > y for x in r),
        r.index(max(r)),
        tuple(1 if 4 * x > 3 * y else -1 if 4 * x < y else 0 for x in r),
    )


def accuracy(p, rule):
    s = both = loss = Q(0)
    for r, (single, k, h) in zip(p, rule):
        y = sum(r)
        both += r[k]
        for j, w in enumerate(r):
            s += (w if single[j] else y - w) / 3
            loss += (w if h[j] < 0 else y - w if h[j] > 0 else y / 4) / 3
    return s, both, loss


def laws(w):
    a, pi = w
    return [
        (2 * pi[k] - 1) * a[i] * a[j]
        for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)))
    ]


def study():
    assert laws(A) == laws(B)
    left, right = rows(A), rows(B)
    assert all(sum(x) == sum(y) for x, y in zip(left, right))
    records = [left, right, combine(Q(1, 2))]
    policies = [tuple(map(decision, r)) for r in records]
    changes = [sum(u[j] != v[j] for u, v in zip(*policies[:2])) for j in range(3)]
    performance = [[list(map(str, accuracy(r, p))) for p in policies] for r in records]
    return {
        "copies": [list(map(str, map(copy, w[0]))) for w in (A, B)],
        "cross": list(map(str, laws(A))),
        "different": sum(u != v for u, v in zip(left, right)),
        "changes": changes,
        "performance": performance,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
