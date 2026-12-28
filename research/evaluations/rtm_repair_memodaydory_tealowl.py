"""Correlated sensor errors may require an intervention to orient them."""

import json
from fractions import Fraction as Q
from itertools import product

S = (-1, 1)


def law(h, fix=False):
    out = {key: [0, 0] for key in product((-1, 0, 1), repeat=2)}
    for x, u, a, b in product(S, S, (0, 1), (0, 1)):
        if fix and x < 0:
            continue
        w = Q(3 ** (a + b), 16 * (2 if fix else 4))
        z = out.setdefault((a * u, b * h * x * u), [0, 0])
        z[int(x > 0)] += w
    assert sum(map(sum, out.values())) == 1
    return out


def study():
    l, r = [law(h) for h in S]
    a, b = [law(h, True) for h in S]
    assert all(sum(l[k]) == sum(r[k]) for k in l)

    def known(j):
        return sum(max(z) for z in j.values())

    def mixed(l, r):
        return sum(max(i + j for i, j in zip(l[k], r[k], strict=True)) for k in l) / 2

    def tv(l, r):
        return sum(abs(sum(l[k]) - sum(r[k])) for k in l) / 2

    return {
        "known": [known(l), known(r)],
        "pooled": mixed(l, r),
        "before": tv(l, r),
        "clamp": tv(a, b),
        "answer": [v[1] / sum(v) for v in (l[1, 1], r[1, 1])],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
