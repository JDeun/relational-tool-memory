"""Interventions on a sealed parcel, original scale and shared display."""

import json
from fractions import Fraction as Q
from itertools import product

C = range(3)


def read(t, d, k):
    x = t + d * (k == 0)
    b = d * (k == 1)
    s = d * (k == 2)
    return (x + b + s, x + b, x + s, t + b + s), (x, b, s)


def recover(app, local, spare):
    return local + spare - app, app - spare, app - local


def bit(k, i):
    # Q: bypass the app. I: swap the scale. R: replace the parcel with a reference.
    return int(read(100, 1, k)[0][i + 1] != 100)


def groups(ids):
    out = {}
    for k in C:
        key = tuple(bit(k, i) for i in ids)
        out.setdefault(key, []).append(k)
    return list(out.values())


def policy(causes, available):
    p = Q(0 in causes, len(causes))
    options = [(p, "nominal"), (1 - p, "different"), (Q(1, 4), "hold")]
    for i in available:
        risk = Q((1, 4)[i], 100)
        for obs in (0, 1):
            left = tuple(k for k in causes if bit(k, i) == obs)
            if left:
                risk += (
                    Q(len(left), len(causes))
                    * policy(left, tuple(j for j in available if j != i))[0][0]
                )
        options.append((risk, "QI"[i]))
    return min(options), options


def study():
    n = hit = 0
    for t, d in product((300, 510, 910), (-17, -3, 8, 23)):
        for k in C:
            (y, q, i, r), truth = read(t, d, k)
            assert y == t + d and recover(y, q, i) == truth
            assert tuple(int(a != t) for a in (q, i, r)) == tuple(bit(k, j) for j in C)
            n += 1
            hit += sorted([y, q, i])[1] == truth[0]
    best, arms = policy(tuple(C), (0, 1))
    return {
        "total": n,
        "majority": hit,
        "action": best[1],
        "cost": {a: str(v) for v, a in arms},
        "classes": [groups(s) for s in ((), (0,), (1,), (2,), (0, 1))],
        "patterns": [[bit(k, i) for i in C] for k in C],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
