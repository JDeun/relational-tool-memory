"""Integrate calibration error and policy loss on separate future sites."""

import json
from fractions import Fraction as Q
from functools import cache
from math import comb

import rtm_repair_memodaydory_redtailedjay as m

K = m.V * m.Z
T = (8, 32, 128)


def estimate(k, t):
    raw = 1 - Q(2 * k - t, t) / K
    return min((Q(i, 16) for i in range(17)), key=lambda p: abs(p - raw))


@cache
def bins(mu, t):
    p = (1 + mu) / 2
    out = {}
    for k in range(t + 1):
        a = estimate(k, t)
        out[a] = out.get(a, 0) + comb(t, k) * p**k * (1 - p) ** (t - k)
    assert sum(out.values()) == 1
    return out


def risk(r, n, assumed):
    return m.mix(m.prior(r), m.plan(n, m.prior(assumed), True)[1]) + Q(n, 64)


def learned(r, n, t, mu):
    return sum(w * risk(r, n, a) for a, w in bins(mu, t).items())


def recover(cost, delta):
    return int(cost // delta + 1) if delta > 0 else None


def row(r, n, t):
    loss = learned(r, n, t, K * (1 - r))
    cost = Q(28 * t, 64)
    correct = risk(r, n, r)
    assert loss >= correct
    return {
        "r": str(r),
        "n": n,
        "t": t,
        "exact": str(correct),
        "loss": str(loss),
        "vs_hold": recover(cost, Q(17 * n, 64) - loss),
        "vs_stale": recover(cost, risk(r, n, Q(0)) - loss),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [row(r, n, t) for r in m.GRID for n in (3, 5, 8) for t in T], sort_keys=True
        )
    )
