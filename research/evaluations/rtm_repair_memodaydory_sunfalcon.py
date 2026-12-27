"""A correlated failure masks the frequency of relation expiry."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_ashwarbler as a

m = a.m


def joint(r, c):
    return tuple(
        sum(
            w
            * (
                m.prob(h, m.V, d) * m.prob(h, m.Z, z)
                if h
                else (1 - c) / 4 + c * (d == z) / 2
            )
            for w, h in zip(m.prior(r), m.H)
        )
        for d, z in product((-1, 1), repeat=2)
    )


def solve():
    lo, hi = Q(1, 4), Q(3, 4)
    c = a.K * (hi - lo) / hi
    pair = joint(lo, Q(0))
    assert pair == joint(hi, c) and pair != joint(hi, Q(0))
    out = []
    for r in (lo, hi):
        n = 8
        clean = a.K * (1 - r)
        for t in a.T:
            old = a.learned(r, n, t, a.K * (1 - lo))
            new = a.learned(r, n, t, clean)
            out.append(
                {
                    "r": str(r),
                    "t": t,
                    "first": m.plan(n, m.prior(r), True)[0],
                    "oracle": str(a.risk(r, n, r)),
                    "old": str(old),
                    "new": str(new),
                    "extra": a.recover(Q(18 * t, 64), old - new),
                }
            )
    return {"copy": str(c), "joint": list(map(str, pair)), "future": out}


if __name__ == "__main__":
    print(json.dumps(solve(), sort_keys=True))
