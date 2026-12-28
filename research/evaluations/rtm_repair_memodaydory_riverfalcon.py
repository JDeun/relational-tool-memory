"""A marginal wiring matrix conceals a parity interaction under an unknown prior."""

import json
from fractions import Fraction as Q
from itertools import permutations
from math import prod

P = tuple(permutations(range(3)))


def odd(p):
    return sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3)) % 2


def marginal(w):
    return tuple(
        tuple(sum(t for p, t in zip(P, w) if p[i] == j) for j in range(3))
        for i in range(3)
    )


def norm(w):
    s = sum(w)
    return tuple(t / s for t in w)


def invariant(w):
    return prod(t for p, t in zip(P, w) if odd(p) == 0) / prod(
        t for p, t in zip(P, w) if odd(p) == 1
    )


def case(q):
    w = tuple((q if not odd(p) else 1 - q) / 3 for p in P)
    after = norm([t * (7 if p[0] == 0 else 1) for t, p in zip(w, P)])
    assert all(v == Q(1, 3) for row in marginal(w) for v in row)
    assert invariant(w) == invariant(after)
    return {
        "even": str(q),
        "before": str(marginal(w)[1][1]),
        "after": str(marginal(after)[1][1]),
        "ratio": str(invariant(after)),
    }


if __name__ == "__main__":
    print(json.dumps([case(q) for q in (Q(1, 4), Q(3, 4), Q(1, 2))], sort_keys=True))
