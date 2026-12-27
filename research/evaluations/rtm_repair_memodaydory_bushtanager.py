"""BUSHTANAGER. Distinguish a changed historical sign from a common routing fault."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, product

SIG = (-1, 1)
THETA = (Q(3, 4), Q(0), Q(-3, 4))
FAULT = (Q(0), Q(1, 2), Q(-1, 2), Q(1))


def law(theta, kappa, equal, swap=True, anchor=None):
    pmf = defaultdict(Q)
    for a, g, f, k, w in product(SIG, repeat=5):
        b = a if equal else -a
        t = a if g == 1 else b
        p = (1 + theta * f) * (1 + kappa * k) / 16
        if anchor is None:
            u, v = (b, a) if swap and k < 0 else (a, b)
            y = (g * f, g * k, u, v, t)
            p /= 2
        else:
            # Reported order independently verified. No unverified G.
            y = (g * f, a, b, w * t)
            p *= (1 + anchor * w) / 2
        if p:
            pmf[y] += p
    assert sum(pmf.values()) == 1
    return dict(pmf)


def tv(p, q):
    return sum(abs(p.get(x, 0) - q.get(x, 0)) for x in p.keys() | q.keys()) / 2


def study():
    out = {}
    for equal in (True, False):
        worlds = list(product(THETA, FAULT))
        vals = [(t * k, law(t, k, equal)) for t, k in worlds]
        for (a, p), (b, q) in combinations(vals, 2):
            assert tv(p, q) == abs(a - b) / 2

        def gap(swap, equal=equal):
            return tv(
                law(THETA[0], Q(1, 2), equal, swap),
                law(THETA[-1], Q(-1, 2), equal, swap),
            )

        anchored = {}
        for gain in (Q(0), Q(1, 2), Q(1)):
            pmfs = [law(t, 0, equal, anchor=gain) for t in THETA]
            anchored[str(gain)] = [str(tv(p, q)) for p, q in combinations(pmfs, 2)]
        out["same" if equal else "different"] = {
            "pairs": len(vals) * (len(vals) - 1) // 2,
            "levels": len({a for a, _ in vals}),
            "common": str(gap(True)),
            "single": str(gap(False)),
            "anchored": anchored,
        }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
