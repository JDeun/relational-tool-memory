"""Exact noisy audit plans under valid and broken location restrictions."""

import json
from functools import cache
from math import comb

from rtm_repair_memodaydory_softwren import ALPHA, Q, hg


@cache
def wrong(r):
    return Q(sum(comb(r, k) * 7 ** (r - k) for k in range(1 + r // 2, r + 1)), 8**r)


@cache
def passrate(size, k, n, r):
    e = wrong(r)
    return sum(
        hg(size, k, n, j) * e**j * (1 - e) ** (n - j) for j in range(min(k, n) + 1)
    )


def check(a, b, r):
    x = [passrate(4, k, a, r) for k in range(5)]
    y = [passrate(28, k, b, r) for k in range(5)]
    return [
        x[0] * y[0],
        x[1] * y[0],
        x[0] * y[1],
        max(x[j] * y[4 - j] for j in range(5)),
    ]


def plan(n, rows, rates):
    return {"cost": n, "design": list(rows), "probabilities": list(map(str, rates))}


def study():
    best = {}
    for r in range(1, 32, 2):
        for n in range(1, 33):
            p = [passrate(32, k, n, r) for k in (0, 1, 4)]
            if (
                p[0] >= 1 - ALPHA
                and p[1] <= ALPHA
                and n * r < best.get("uniform", {}).get("cost", 10000)
            ):
                best["uniform"] = plan(n * r, (n, r), p)
        for a in range(5):
            for b in range(29):
                v = check(a, b, r)
                if v[0] < 1 - ALPHA:
                    continue
                for name, worst in [
                    ("restricted", v[1]),
                    ("combined", max(v[1], v[3])),
                    ("anywhere", max(v[1:])),
                ]:
                    if worst <= ALPHA and r * (a + b) < best.get(name, {}).get(
                        "cost", 10000
                    ):
                        best[name] = plan(r * (a + b), (a, b, r), v)
    return best


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
