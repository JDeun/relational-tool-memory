"""One relation choice per device versus one per question."""

import json
from fractions import Fraction as Q
from itertools import combinations, product

import numpy as np
import rtm_repair_memodaydory_marblekiwi as m

SEEDS = range(104701001, 104701009)
SETS = [s for n in range(5) for s in combinations(range(11), n)] + [tuple(range(11))]
MASK = np.array([[int(i in s) for i in range(11)] for s in SETS], float)
U = m.gen.d.U
W = m.W[:, U]


def exact():
    laws = {(1, 1): Q(2, 5), (1, -1): Q(1, 4), (-1, 1): Q(1, 4), (-1, -1): Q(1, 10)}
    scores = []
    for mask in (0, 1):
        row = [Q(0)] * 4
        total = Q(0)
        for (a, b), p in laws.items():
            mu = -Q(1, 8) + a * b * Q(1, 2)
            for x, y in product((-1, 1), repeat=2):
                weight = (
                    p * (1 + x * mu) * (1 - y * mu) / 4 * (1 + mask * a * b * Q(1, 2))
                )
                total += weight
                for i, t in enumerate((x, y, a, b)):
                    row[i] += weight * t
        assert total == 1
        scores.append(row)
    return (
        [[str(u) for u in s] for s in scores],
        sum(max(s) > 0 for s in zip(*scores, strict=True)),
        max(sum(u > 0 for u in s) for s in scores),
    )


def coefficients(p, rho):
    return (p[:, 1::2] - p[:, ::2]) * rho**m.ORDER


def moments(q, t):
    z = q @ W.T
    mu = (q[:, None] @ t)[:, 0]
    cross = (q[:, None] * W) @ t
    return mu, z, cross


def contract(q, t, a):
    mu, z, cross = moments(q, t)
    den = 1 + MASK @ (z * a)[:, :, None]
    assert den.min() > 0
    num = mu[:, None] + MASK @ (cross * a[:, :, None])
    return num / den, den


def explicit(q, t, a):
    prob = q[:, None] * (1 + (a[:, None] * MASK) @ W)
    return (prob @ t) / prob.sum(2, keepdims=True)


def trial(seed):
    rng = np.random.default_rng(seed)
    q = rng.dirichlet(np.ones(96), 8)
    a = coefficients(rng.dirichlet(np.ones(22), 8), 0.91)
    t = rng.uniform(-1.0, 1.0, (8, 96, 4))
    y, den = contract(q, t, a)
    ref = explicit(q, t, a)
    e = float(abs(y - ref).max())
    assert e < 1.0e-10 and np.array_equal(y.round(12) >= 0, ref.round(12) >= 0)
    # The top-four rule is for threshold-adjusted numerators, not ratios.
    tau = -5.0e-13
    mu, z, cross = moments(q, t)
    c = a[:, :, None] * (cross - tau * z[:, :, None])
    bounds = []
    for sign in (1, -1):
        best = np.maximum(
            np.maximum(np.sort(c * sign, axis=1)[:, -4:], 0).sum(1), (sign * c).sum(1)
        )
        err = float(
            abs((sign * (mu - tau) + best) - (sign * (y - tau) * den).max(1)).max()
        )
        assert err < 1.0e-10
        bounds.append(err)
    return [e, *bounds]


def study(seeds=SEEDS):
    return {
        "exact": exact(),
        "counts": [len(MASK), int(np.unique(MASK, axis=0).shape[0])],
        "checks": [trial(s) for s in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
