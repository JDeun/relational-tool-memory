"""Exact value of a field diagnosis when a relation can disappear."""

import json
from fractions import Fraction as Q
from functools import cache

H = (1, -1, 0)
V = Q(3, 4)
Z = Q(7, 8)
GRID = tuple(Q(i, 4) for i in range(5))


def prior(r):
    return ((1 - r) / 2, (1 - r) / 2, r)


def prob(h, a, z):
    return (1 + h * a * z) / 2


def normalize(x):
    t = sum(x)
    return tuple(y / t for y in x)


def update(p, a, z):
    return normalize(tuple(y * prob(h, a, z) for y, h in zip(p, H)))


def mix(p, c):
    return sum(i * j for i, j in zip(p, c))


def terminal(p):
    d = p[0] - p[1]
    if 3 * abs(d) <= 2:
        return "hold"
    return "trust" if d > 0 else "invert"


@cache
def plan(n, p, available):
    if n == 0:
        return "done", (Q(0),) * 3
    # Report symmetry and absence of passive feedback leave p unchanged.
    choices = {}
    old = plan(n - 1, p, available)[1]
    choices["hold"] = tuple(t + Q(1, 4) for t in old)
    for sign, name in [(1, "trust"), (-1, "invert")]:
        choices[name] = tuple(t + prob(h, V, -sign) for h, t in zip(H, old))
    for name, cut, a, cost, again in [
        ("verify", 1, V, 17, available),
        ("diagnose", 0, Z, 10, False),
    ]:
        if not available and name == "diagnose":
            continue
        after = {z: plan(n - cut, update(p, a, z), again)[1] for z in (-1, 1)}
        choices[name] = tuple(
            Q(cost, 64) + sum(prob(h, a, z) * after[z][i] for z in (-1, 1))
            for i, h in enumerate(H)
        )
    k = min(choices, key=lambda k: mix(p, choices[k]))
    return k, choices[k]


def row(r, n):
    p = prior(r)
    first, c = plan(n, p, True)
    risks = {
        "full": mix(p, c),
        "without": mix(p, plan(n, p, False)[1]),
        "stale": mix(p, plan(n, prior(Q(0)), True)[1]),
        "hold": Q(n, 4),
        "oracle": n * (1 + r) / 8,
    }
    assert (
        risks["oracle"]
        <= risks["full"]
        <= min(risks[k] for k in ("without", "stale", "hold"))
    )
    return dict(
        n=n, r=str(r), first=first, **{k: str(x + Q(n, 64)) for k, x in risks.items()}
    )


if __name__ == "__main__":
    print(json.dumps([row(r, n) for r in GRID for n in range(1, 11)], sort_keys=True))
