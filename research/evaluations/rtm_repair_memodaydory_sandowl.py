"""Identify persistent and transient sensor errors from two sessions."""

import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt, prod

SIGNS = (1, -1)
CHANNEL = (0, 0, 1, 1, 0, 1)
BASE = (Q(1, 2), Q(3, 4), Q(1, 2), Q(3, 4), Q(1, 2), Q(3, 4))


def characters(law, mode="both", signs=(1,) * 6):
    rho, s, c0, c1, n0, n1 = law
    means = {"G": 0, "D": rho}
    rows = []
    for i, k in enumerate(CHANNEL):
        t = int(i >= 4)
        a = ("s", t if mode in ("both", "shared") else 0)
        b = ("c", k, t if mode in ("both", "separate") else 0)
        means[a] = s
        means[b] = (c0, c1)[k]
        means[i] = (n0, n1)[k]
        rows.append({"G", i, a, b} | ({"D"} if k else set()))
    result = {}
    for flags in product((0, 1), repeat=6):
        keys = set()
        chosen = []
        for i, v in enumerate(flags):
            if v:
                keys ^= rows[i]
                chosen.append(i)
        result[tuple(chosen)] = prod(signs[i] for i in chosen) * prod(
            means[k] for k in keys
        )
    return result


def table(law, mode="both", signs=(1,) * 6):
    # Inverse binary Fourier transform.
    m = characters(law, mode, signs)
    t = {
        r: sum(Q(y * prod(r[i] for i in ix), 64) for ix, y in m.items())
        for r in product(SIGNS, repeat=6)
    }
    assert sum(t.values()) == 1 and min(t.values()) >= 0
    return t


def root(x):
    v = Q(isqrt(x.numerator), isqrt(x.denominator))
    assert v * v == x
    return v


def recover(t):
    def moment(*ix):
        return sum(y * prod(r[i] for i in ix) for r, y in t.items())

    n0 = root(moment(0, 1))
    n1 = root(moment(2, 3))
    if not n0 * n1:
        return None
    a = root(moment(0, 4)) / n0
    b = root(moment(2, 5)) / n1
    c = root(moment(0, 2, 4, 5)) / (n0 * n1)
    if not a * b * c:
        return None
    s = root(a * b / c)
    return moment(0, 2) / (n0 * n1 * c), s, a / s, b / s, n0, n1


def study():
    trials = []
    for rho, s, c0, c1 in product(
        (Q(-3, 4), Q(0), Q(1, 2)),
        (Q(1, 4), Q(3, 4)),
        (Q(1, 2), Q(3, 4)),
        (Q(1, 4), Q(1)),
    ):
        law = (rho, s, c0, c1, *BASE[-2:])
        v = recover(table(law))
        assert v == law
        trials.append(v)
    singular = []
    for j in range(1, 6):
        left = list(BASE)
        left[j] = Q(0)
        right = left.copy()
        if j == 1:
            right[2], right[3] = left[3], left[2]
        elif j in (2, 3):
            right[0] = -right[0]
        else:
            right[0] = -right[0]
        assert (
            left != right
            and table(left) == table(right)
            and recover(table(left)) is None
        )
        singular.append([left, right])
    return {"identified": trials, "singular": singular}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
