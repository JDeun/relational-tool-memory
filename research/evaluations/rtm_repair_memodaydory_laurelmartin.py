"""Equal low moments can reverse the prediction after later confirmations."""

import json
from itertools import combinations
from math import prod

import rtm_repair_memodaydory_rowanowl as a

Q = a.Q


def law(n, sign):
    return {(k, x): Q(2, 3 * 2**n) for k, x in a.states(n) if prod(x) == sign}


def low(d, n):
    return [
        sum(p * prod(bits[i] for i in group) for (k, bits), p in d.items() if k == m)
        for m in a.M
        for r in range(3)
        for group in combinations(range(n), r)
    ]


def mean(d, observed):
    pairs = [
        (bits[-1], w * prod((1 + a.P * bits[i]) / 2 for i in observed))
        for (_, bits), w in d.items()
    ]
    return sum(s * p for s, p in pairs) / sum(p for _, p in pairs)


def solve(n):
    table = [law(n, s) for s in a.S]
    assert low(table[0], n) == low(table[1], n)
    return [[mean(d, range(k)) for k in [0, n - 2, n - 1, n - 2, n - 1]] for d in table]


def study():
    data = [solve(n) for n in (3, 4)]
    for n, rows in enumerate(data, 3):
        for s, row in zip(a.S, rows, strict=True):
            response = s * a.P ** (n - 1)
            assert row == [0, 0, response, 0, response]
    return data


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
