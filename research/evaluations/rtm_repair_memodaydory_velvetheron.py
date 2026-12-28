"""Shared sign inversion versus independent reports on the same two actions."""

import json
from fractions import Fraction as Q
from itertools import product


def mass(regime, seen, p=Q(1, 4), shared=True):
    total = 0
    for x, y in product((-1, 1), repeat=2):
        prior = Q(1, 4) if regime == 0 else int(x == y == regime)
        for a, b in product((-1, 1), repeat=2):

            def chance(z):
                return p if z < 0 else 1 - p

            flip = chance(a) * (int(a == b) if shared else chance(b))
            if all(
                not obs or obs == got
                for obs, got in zip(seen, (x * a, y * b), strict=True)
            ):
                total += prior * flip
    return total


def decide(seen, shared=True):
    v = [k * mass(r, seen, shared=shared) for r, k in ((1, 1), (0, 1), (-1, 4))]
    w = [Q(x, sum(v)) for x in v]
    return w, w[0] + w[1] / 2


def study():
    for pair in product((-1, 0, 1), repeat=2):
        for k in range(11):
            assert mass(1, pair, Q(k, 10)) == mass(-1, pair, 1 - Q(k, 10))
    steps = [decide(s) for s in ((1, 1), (1, -1), (1, 0), (1, 1))]
    assert steps[0] == steps[-1]
    return {"steps": steps, "independent": decide((1, 1), False)}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
