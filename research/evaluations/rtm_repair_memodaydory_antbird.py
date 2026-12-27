"""ANTBIRD. Exact calibration with a shared failure in one latent state."""

import json
from fractions import Fraction as F
from itertools import combinations, product

C = (1, -1, 0)
W = {"a": (F(1, 4), F(3, 4), F(0)), "b": (F(0), F(1, 2), F(1, 2))}


def col(c, copy, k):
    def p(x):
        return F(2 + x * c, 4)

    lam = copy if not c else F(0)

    def weight(t):
        a, b = t[:2]
        return p(a) * ((1 - lam) * p(b) + lam * (b == a)) * (1 if k == 2 else p(t[2]))

    return {t: weight(t) for t in product((-1, 1), repeat=k)}


def rank(cols):
    rows = list(zip(*(c.values() for c in cols), strict=True))
    for a, b, c in combinations(rows, 3):
        if sum(
            a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3])
            for i in range(3)
        ):
            return 3
    assert any(a[0] * b[1] != a[1] * b[0] for a, b in combinations(rows, 2))
    return 2


def calc(copy, k):
    cols = [col(c, copy, k) for c in C]
    assert all(sum(row.values()) == 1 for row in cols)
    r = rank(cols)
    d = copy if k == 2 else F(0)

    def estimate(t):
        active = (t[0] * t[-1] - d) / (F(1, 4) - d)
        return (active - 2 * t[0]) / 2

    def mean(law, fn):
        return sum(p * fn(t) for t, p in law.items())

    if r == 3:
        assert [mean(v, estimate) for v in cols] == [0, 1, 0]
    var = (
        [mean(v, lambda t: estimate(t) ** 2) - int(i == 1) for i, v in enumerate(cols)]
        if r == 3
        else None
    )
    ab = [
        {t: sum(v[t] * w for v, w in zip(cols, weights, strict=True)) for t in cols[0]}
        for weights in W.values()
    ]
    a, b = ab
    dist = sum(abs(a[t] - b[t]) for t in a) / 2
    return {
        "rank": r,
        "tv": dist,
        "conditional_variance": var,
        "law": [list(z.values()) for z in ab],
        "recovered": [mean(z, estimate) for z in ab] if r == 3 else None,
    }


def study():
    out = {
        str(lam): {str(k): calc(lam, k) for k in (2, 3)}
        for lam in (F(0), F(1, 8), F(1, 4), F(3, 8), F(1))
    }
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
