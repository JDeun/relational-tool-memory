"""Conditional independence, shared read noise and an independent recapture."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_pearljay as a


def pair_moment(i, j, t, v, e, share):
    # Conditional expectation of two adjacent products from distinct tools.
    sign = (-1 if t == i else 1) * (-1 if t == j else 1)
    power = len({i - 1, i} ^ {j - 1, j}) if share else 4
    return sign * v * v * e**power


def estimate(i, k, v, e, prior, share):
    return sum(
        w * pair_moment(i, j, t, v, e, share)
        for t, w in zip(a.T, prior, strict=True)
        for j in a.T
        if j != k
    ) / (2 * v * e * e * prior[k - 3])


def trial(v, e, prior):
    pi = [Q(w, sum(prior)) for w in prior]
    rows = []
    for i, k in product(a.T, repeat=2):
        if not pi[k - 3]:
            continue
        truth = (-1 if i == k else 1) * v * e * e
        stale = estimate(i, k, v, e, pi, True)
        fresh = estimate(i, k, v, e, pi, False)
        assert truth == fresh
        rows.append((i, k, truth, stale, fresh))
    changes = []
    for r in a.LOGS:
        w = a.weights(r, v * e * e)
        neg = tuple(-x for x in r)
        assert w == a.weights(neg, v * e * e)
        changes.append(
            sum(
                int(a.weights(r[:j] + (-r[j],) + r[j + 1 :], v * e * e) != w)
                for j in range(6)
            )
        )
    return {
        "v": v,
        "e": e,
        "prior": pi,
        "total": len(rows),
        "wrong": sum(x != y for _, _, x, y, _ in rows),
        "outside": sum(abs(y) > 1 for _, _, _, y, _ in rows),
        "example": max(rows, key=lambda r: abs(r[2] - r[3])),
        "flips": sum(changes),
    }


def study():
    return [trial(v, e, p) for v, e in a.CONFIG for p in a.PRIOR]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
