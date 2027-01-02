"""Exact observability of a speech write through a diagonal transition."""

import json
from fractions import Fraction as Q
from itertools import product
from random import Random


def rank(rows):
    pivots = {}
    for row in rows:
        u = list(map(Q, row))
        for i in range(len(u)):
            x = u[i]
            if not x:
                continue
            if i not in pivots:
                pivots[i] = [y / x for y in u]
                break
            u = [a - x * b for a, b in zip(u, pivots[i], strict=True)]
    return len(pivots)


def obs(d, heads):
    rows = []
    ranks = []
    for k in range(9):
        for v in heads:
            rows.append([x * t**k for x, t in zip(v, d, strict=True)])
        ranks.append(rank(rows))
    return ranks


def experiment(seed):
    rng = Random(seed)
    coeff = [Q(z, 32) for z in rng.sample(range(1, 32), 8)]
    h = [rng.randrange(1, 20) for _ in coeff]
    g = [(i + 2) * z for i, z in enumerate(h)]
    paired = [coeff[i // 2] for i in range(8)]
    one = obs(coeff, [h])
    two = obs(coeff, [h, g])
    same = obs(paired, [h])
    both = obs(paired, [h, g])
    split = obs(coeff, [h[:6] + [0, 0], g[:6] + [0, 0]])
    assert (one[-1], two[-1], same[-1], both[-1], split[-1]) == (8, 8, 4, 8, 6)
    # A two-coordinate impulse in the initial nullspace.
    trace = [h[0] * h[1] * (coeff[0] ** i - coeff[1] ** i) for i in range(9)]
    assert trace[0] == 0 and all(trace[1:])
    for a, b in product((-1, 1), repeat=2):
        for i in range(9):
            state = [0] * 6 + [a * coeff[6] ** i, b * coeff[7] ** i]
            assert all(
                sum(s * t for s, t in zip(state, v[:6] + [0, 0], strict=True)) == 0
                for v in (h, g)
            )
            assert (state[6] > 0, state[7] > 0) == (a > 0, b > 0)
    return {
        "seed": seed,
        "one": one,
        "two": two,
        "same": same,
        "both": both,
        "split": split,
        "trace": list(map(str, trace)),
    }


if __name__ == "__main__":
    print(
        json.dumps([experiment(i) for i in range(42901001, 42901009)], sort_keys=True)
    )
