"""Exact risk of reliability assumptions for paired fault discovery."""

import json
from fractions import Fraction as Q
from itertools import product

RATES = (0, 1, 3, 4, 7)
SCHEDULE = (0, 0, 0, 1, 1, 2, 2, 3)


def state(history, rate, audit=None):
    m = [1] * 8
    for t, (edge, z) in enumerate(history):
        error = rate
        if audit is not None and t == audit[0]:
            z = audit[1]
            error = 0
        for i in range(8):
            m[i] *= (8 - error if i % 2 == z else error) if i // 2 == edge else 4
    return (8 * 4 ** len(history), *m)


def diff(s):
    return tuple(a - b for a, b in zip(s[1::2], s[2::2], strict=True))


def choice(s):
    d = diff(s)
    return max(range(4), key=lambda i: abs(d[i])) // 2


def margin(s, obs):
    j, u, r = obs
    a, b = diff(s)[2 * j : 2 * j + 2]
    return (1 - 2 * u) * (a + (1 - 2 * r) * b)


def answer(s, obs):
    e = int(margin(s, obs) < 0)
    return (e, e ^ obs[-1])


def score(actual, assumed):
    mass = hit = 0
    brier = Q()
    for bits in product(range(2), repeat=8):
        rows = list(zip(SCHEDULE, bits, strict=True))
        true = state(rows, actual)
        fit = state(rows, assumed)
        j = choice(fit)
        z = sum(true)
        for u, r in product(range(2), repeat=2):
            obs = (j, u, r)
            m = margin(true, obs)
            guess = answer(fit, obs)[0]
            q = Q(sum(fit) - margin(fit, obs), 2 * sum(fit))
            hit += z + (1 - 2 * guess) * m
            brier += (z - m) * (1 - q) ** 2 + (z + m) * q**2
            mass += 2 * z
    assert mass == 2 * 4 * 256 * 16 * 4**8
    return {"hit": str(Q(hit, mass)), "brier": str(brier / mass)}


def classes(n, k):
    return len({state([(0, 0)] * (n - i) + [(0, 1)] * i, k) for i in range(n + 1)})


if __name__ == "__main__":
    rows = {k: {h: score(k, h) for h in RATES} for k in RATES}
    for k, row in rows.items():
        assert all(
            Q(row[k]["hit"]) >= Q(t["hit"]) and Q(row[k]["brier"]) <= Q(t["brier"])
            for t in row.values()
        )
    print(
        json.dumps(
            {
                "risk": rows,
                "states": {k: [classes(i, k) for i in range(1, 17)] for k in RATES},
            },
            sort_keys=True,
        )
    )
