"""Price of a wrong noise model versus updating two competing explanations."""

import json
from fractions import Fraction as Q
from functools import cache

from rtm_repair_memodaydory_brownwren import WORLDS, B, H, wire

STATES = tuple((i, h) for i in B for h in H)


def start(k):
    return tuple(
        wire(WORLDS[i], h) * (Q(1, 2) if k == 2 else int(k == i)) for i, h in STATES
    )


def step(p, a, b):
    return tuple(
        s * (WORLDS[i][a] if h[a] != b else 1 - WORLDS[i][a])
        for s, (i, h) in zip(p, STATES, strict=True)
    )


def choose(p):
    return tuple(
        int(sum(s for s, (_, h) in zip(p, STATES, strict=True) if h[a]) * 2 > sum(p))
        for a in B
    )


def miss(p, pred):
    return tuple(
        sum(s for s, (_, h) in zip(p, STATES, strict=True) if h[a] != pred[a])
        for a in B
    )


def price(a):
    return Q(1 + a, 64)


@cache
def plan(p, n):
    options = [(sum(miss(p, choose(p))) / 2, -1)]
    if n:
        for a in B:
            options.append(
                (price(a) * sum(p) + sum(plan(step(p, a, b), n - 1)[0] for b in B), a)
            )
    return min(options)


def apply(true, belief, n):
    a = plan(belief, n)[1]
    if a < 0:
        x, y = miss(true, choose(belief))
        return (x + y) / 2, x, y, Q(0), Q(0)
    left, right = [apply(step(true, a, b), step(belief, a, b), n - 1) for b in B]
    costs = (price(a) * sum(true), 0, 0, sum(true) * (a == 0), sum(true) * (a == 1))
    return tuple(x + y + cost for x, y, cost in zip(left, right, costs, strict=True))


def trial(n):
    rows = [[apply(start(k), start(j), n) for j in range(3)] for k in range(3)]
    for i in range(3):
        assert rows[i][i][0] == plan(start(i), n)[0] == min(v[0] for v in rows[i])
        assert rows[2][i][0] == (rows[0][i][0] + rows[1][i][0]) / 2
    return {"n": n, "rows": rows, "first": [plan(start(i), n)[1] for i in range(3)]}


def study():
    return [trial(i) for i in range(7)]


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
