"""Recover calibration from moments alone, and check copied reports."""

import json
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt

import rtm_repair_memodaydory_brookmartin as b


def root(q):
    v = Q(isqrt(q.numerator), isqrt(q.denominator))
    assert v * v == q
    return v


def oracle(prior, law, copies):
    p = {}
    for j in range(64):
        r = list(b.o.bits(j))
        for i in copies:
            r[2 * i + 1] = r[2 * i]
        key = tuple(r)
        p[key] = p.get(key, 0) + sum(b.row(prior, law, j))
    return p


def audit(prior, law, copies):
    p = oracle(prior, law, copies)

    def E(ids):
        s = Q(0)
        for x, v in p.items():
            for i in ids:
                v *= x[i]
            s += v
        return s

    a = [root(E((2 * i, 2 * i + 1))) for i in range(3)]
    # Q, I and R remove app, scale, parcel respectively.
    pi = []
    for k in range(3):
        i, j = [t for t in range(3) if t != 2 - k]
        pi.append((1 + E((2 * i, 2 * j)) / (a[i] * a[j])) / 2)
    u = [
        E((2 * i,)) / (a[i] * (1 - 2 * pi[2 - i]))
        for i in range(3)
        if 2 * pi[2 - i] != 1
    ]
    triple = -E((0, 2, 4)) / (a[0] * a[1] * a[2])
    fourth = sum(
        E((2 * i, 2 * i + 1, 2 * j, 2 * k)) != a[i] ** 2 * E((2 * j, 2 * k))
        for i in range(3)
        for j, k in combinations([r for r in range(3) if r != i], 2)
    )
    if not copies:
        assert pi == [Q(x, sum(prior)) for x in prior]
        assert all(x == Q(law[0], 16) for x in [*u, triple])
        assert a == [Q(x, 16) for x in law[1:]]
    return {
        "copies": list(copies),
        "prior": list(map(str, pi)),
        "normal": str(sum(pi)),
        "u": str(triple),
        "single_consistent": all(t == triple for t in u),
        "fourth": fourth,
    }


def study():
    return [[audit(p, l, c) for c in ((), (0,), (0, 1, 2))] for p, l in b.WORLDS]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
