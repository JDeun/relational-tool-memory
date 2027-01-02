"""Recover the joint law using repeat calibration. Exact population identities."""

import json
from fractions import Fraction as Q
from math import isqrt, prod

from rtm_repair_memodaydory_lilacpuffin import WORLD, encode, recover


def apply(p, e, invert=False):
    q = dict(p)
    for i in range(4):
        result = {}
        for u in WORLD:
            v = (*u[:i], 1 - u[i], *u[i + 1 :])
            result[u] = (
                ((1 - e) * q[u] - e * q[v]) / (1 - 2 * e)
                if invert
                else (1 - e) * q[u] + e * q[v]
            )
        q = result
    return q


def calibrate(disagree):
    a = 1 - 2 * disagree
    r = Q(isqrt(a.numerator), isqrt(a.denominator))
    assert r * r == a
    return (1 - r) / 2


def tv(x, y):
    return sum(abs(x[k] - y[k]) for k in x) / 2


def trial(weights, e):
    p = {encode(h): Q(v, sum(weights)) for h, v in zip(WORLD, weights, strict=True)}
    obs = apply(p, e)
    disagree = sum(
        p[h] * prod([(e if a != h[0] else 1 - e), (e if b != h[0] else 1 - e)])
        for h in p
        for a, b in ((0, 1), (1, 0))
    )
    estimate = calibrate(disagree)
    clean = apply(obs, estimate, True)
    assert all(recover(k) in WORLD for k in clean) and clean == p
    copied = apply(obs, calibrate(0), True)
    # Copying a noisy draw gives the very same pairs as a noiseless different population.
    assert copied == obs
    return {
        "disagreement": str(disagree),
        "fit": str(estimate),
        "exact": True,
        "copy_bias": str(tv(p, copied)),
    }


def study():
    e = Q(1, 8)
    delta = {i: Q((-1) ** sum(i), 64) for i in WORLD}
    out = apply(delta, e)
    ratio = tv(delta, dict.fromkeys(WORLD, 0)) / tv(out, dict.fromkeys(WORLD, 0))
    assert ratio == (1 - 2 * e) ** -4
    return {
        "amplification": str(ratio),
        "rows": [
            trial(w, e)
            for w in (
                [1] * 16,
                list(range(1, 17)),
                [16 if sum(i) == 0 else 1 for i in WORLD],
            )
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
