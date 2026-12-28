"""Posterior model averaging from deliberately uncopied remeasurements."""

import json
from fractions import Fraction as Q
from functools import cache
from math import comb

import rtm_repair_memodaydory_highlandowl as h


def match(w, i):
    return (1 + w[0][i] ** 2) / 2


@cache
def metrics(policy):
    return tuple(h.accuracy(h.rows(w), policy) for w in (h.A, h.B))


def integrate(i, n):
    p, q = [match(w, i) for w in (h.A, h.B)]
    total = error = Q(0)
    gain = [Q(0)] * 3
    hard = Q(0)
    fixed = tuple(tuple(map(h.decision, h.rows(w))) for w in (h.A, h.B))
    for k in range(n + 1):
        c = Q(comb(n, k), 2)
        a = c * p**k * (1 - p) ** (n - k)
        b = c * q**k * (1 - q) ** (n - k)
        total += a + b
        error += min(a, b)
        policy = tuple(map(h.decision, h.combine(a / (a + b))))
        ca, cb = metrics(policy)
        for j in range(3):
            gain[j] += a * ca[j] + b * cb[j]
        da, db = metrics(fixed[int(b > a)])
        hard += a * da[0] + b * db[0]
    assert total == 1 and hard <= gain[0]
    return error, gain, hard


def study():
    base = integrate(0, 0)[1]
    out = []
    for i in (0, 1, 2):
        for n in (1, 8, 32, 128):
            risk, v, hard = integrate(i, n)
            delta = v[0] - base[0]
            assert delta >= 0
            pay = int(Q(n, 50) // delta) + 1 if delta else None
            out.append(
                {
                    "i": i,
                    "n": n,
                    "error": float(risk),
                    "soft": list(map(float, v)),
                    "hard": float(hard),
                    "pay": pay,
                }
            )
    return {"base": list(map(str, base)), "rows": out}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
