"""Adaptive site inspection priced against a fixed number of new sites."""

import json
from functools import cache
from math import comb

import rtm_repair_memodaydory_partridgebird as p
from rtm_repair_memodaydory_partridgebird import PRICE, QSET, N, Q


def run(count):
    @cache
    def plan(n, k):
        _, v, _, h, _ = p.site(n, k)
        stop = count * v
        if n == N:
            return stop, False
        more = PRICE + h * plan(n + 1, k + 1)[0] + (1 - h) * plan(n + 1, k)[0]
        return min(stop, more), more < stop

    @cache
    def rollout(n, k, i):
        rates = [i, 2 - i, 1]
        if not plan(n, k)[1]:
            costs = p.site(n, k)[2]
            return [Q(n)] + [n * PRICE + count * costs[j] for j in rates]
        h = p.hit(QSET[i])
        return [
            h * a + (1 - h) * b
            for a, b in zip(rollout(n + 1, k + 1, i), rollout(n + 1, k, i), strict=True)
        ]

    def fixed(n):
        total = n * PRICE
        for i, q in enumerate(QSET):
            h = p.hit(q)
            total += (
                sum(
                    comb(n, k) * h**k * (1 - h) ** (n - k) * count * p.site(n, k)[2][i]
                    for k in range(n + 1)
                )
                / 3
            )
        return total

    rows = [rollout(0, 0, i) for i in range(3)]
    avg = [sum(x) / 3 for x in zip(*rows, strict=True)]
    costs = [fixed(n) for n in range(N + 1)]
    assert avg[1] == plan(0, 0)[0] <= min(costs)
    return {
        "count": count,
        "conditional": rows,
        "avg": avg,
        "fixed": costs,
        "first": plan(0, 0)[1],
    }


def study():
    return [run(n) for n in (1, 8, 32, 128, 512)]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
