"""Control the selected candidate's false alarm with fresh evidence."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_treeplover as t


@cache
def law(k, h, n):
    events = defaultdict(int)
    for x in t.H:
        events[Q(t.count(x, k), t.count(x, 0))] += t.count(x, h)
    current = {Q(1): 1}
    for _ in range(n):
        step = defaultdict(int)
        for r, a in current.items():
            for v, b in events.items():
                step[r * v] += a * b
        current = step
    assert sum(current.values()) == t.DEN**n
    return current


@cache
def threshold(k, n):
    total = 0
    limit = None
    for r, a in sorted(law(k, 0, n).items(), reverse=True):
        if (total + a) * 100 > t.DEN**n:
            break
        total += a
        limit = r
    return limit


def accept(k, h, n):
    limit = threshold(k, n)
    if limit is None:
        return Q(0)
    return Q(sum(v for r, v in law(k, h, n).items() if r >= limit), t.DEN**n)


def study():
    d = t.distribution()
    results = []
    for n in (1, 3, 5, 9):
        true = wrong = Q(0)
        for h in range(1, 8):
            for k in range(1, 8):
                v = d[h][k] * accept(k, h, n) / 7
                if k == h:
                    true += v
                else:
                    wrong += v
        null = sum(d[0][k] * accept(k, 0, n) for k in range(1, 8))
        assert all(accept(k, 0, n) <= Q(1, 100) for k in range(1, 8)) and null <= Q(
            1, 100
        )
        results.append(
            {
                "n": n,
                "correct": str(true),
                "wrong": str(wrong),
                "hold": str(1 - true - wrong),
                "null": str(null),
            }
        )
    reuse = Q(0)
    for s in product(t.H, repeat=3):
        k = t.choose(s)
        if (
            k
            and threshold(k, 3) is not None
            and Q(t.weight(s, k), t.weight(s, 0)) >= threshold(k, 3)
        ):
            reuse += Q(t.weight(s, 0), t.DEN**3)
    return {"rows": results, "reuse": str(reuse)}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
