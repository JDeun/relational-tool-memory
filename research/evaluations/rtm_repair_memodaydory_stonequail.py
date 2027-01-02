"""Exact amortization boundary for optional calibration and fixed sampling."""

import json
from fractions import Fraction as Q
from functools import cache
from math import comb

import rtm_repair_memodaydory_bellfinch as b

PRIOR = (Q(3, 8), Q(1, 4), Q(3, 8))
LAWS = (Q(0), Q(1, 2), Q(1))
CAP = 16
COST = Q(28, 64)


def same(q, r):
    return q * r + (1 - q) * (1 - r)


def signal(q):
    return b.prob(b.cal(q))


@cache
def state(n, k):
    v = [
        w * signal(q) ** k * (1 - signal(q)) ** (n - k)
        for q, w in zip(LAWS, PRIOR, strict=True)
    ]
    value = sum(q * x for q, x in zip(LAWS, v, strict=True)) / sum(v)
    return value, signal(value), sum(v)


@cache
def site(q, law):
    return b.run(3, q, law)["loss"]


@cache
def fixed(n):
    risk = 0
    for k in range(n + 1):
        q, _, mass = state(n, k)
        risk += comb(n, k) * mass * site(q, q)
    return risk


def policy(m, believe=Q(1), true=Q(1)):
    @cache
    def plan(n, k):
        q, prob, _ = state(n, k)
        law = same(q, believe)
        stop = (m * site(law, law), Q(0), m * site(same(q, true), law))
        if n == CAP:
            return stop
        left = plan(n + 1, k + 1)
        right = plan(n + 1, k)
        act = tuple(prob * u + (1 - prob) * v for u, v in zip(left, right, strict=True))
        step = act[0] + COST, act[1] + 1, act[2]
        return step if step[0] < stop[0] else stop

    v, paid, end = plan(0, 0)
    plan.cache_clear()
    if believe == true:
        assert v == COST * paid + end
    return {"count": paid, "terminal": end, "total": end + paid * COST}


def threshold():
    base = fixed(0)
    options = [
        (COST * n / (base - fixed(n)), n) for n in range(1, CAP + 1) if fixed(n) < base
    ]
    r, _ = min(options)
    high = int(r) + 1
    static = high
    low = 0
    while low + 1 < high:
        mid = (low + high) // 2
        if policy(mid)["count"]:
            high = mid
        else:
            low = mid
    return high, static


def study():
    m, z = threshold()
    floor = sum(v * site(q, q) for v, q in zip(PRIOR, LAWS, strict=True))
    rows = []
    for n in (m - 1, m, 2 * m, 8 * m):
        opt = policy(n)
        best, k = min((i * COST + n * fixed(i), i) for i in range(CAP + 1))
        assert n * floor <= opt["total"] <= best <= n * fixed(0)
        rows.append(
            {
                "n": n,
                "adaptive": opt,
                "static": best,
                "k": k,
                "none": n * fixed(0),
                "floor": n * floor,
            }
        )
    return {"boundary": m, "static": z, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
