"""Optimal histories for three objectives on one budget."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_whimbrelbird as w
from rtm_repair_memodaydory_whimbrelbird import m

METRICS = ("cause", "write", "report", "pair", "joint", "checks")
OBJECTIVES = ("cause", "write", "joint")


def plus(rows):
    return tuple(map(sum, zip(*rows, strict=True)))


def sign(x):
    return 1 if x >= 0 else -1


@cache
def finish(s):
    z = sum(s)
    prob = {k: w.signal(s, k) for k in METRICS[:3]}
    scores = tuple(8 * z + 2 * abs(v) for v in prob.values())
    joint = {
        (v, r): sum(m.observe(s, r, "V", v)) // 4 for v, r in product(m.SIGNS, repeat=2)
    }
    assert sum(joint.values()) == 16 * z and scores[1] == max(
        sum(joint[v, r] for r in m.SIGNS) for v in m.SIGNS
    )
    pair = joint[sign(prob["write"]), sign(prob["report"])]
    return (*scores, pair, max(joint.values()), 0)


def rank(row, obj):
    return row[METRICS.index(obj)], -row[-1]


def options(s, n, b, obj, r, flip=1):
    out = {}
    for a in "NVC" if b else "N":
        children = [m.step(s, r, a, o, flip) for o in m.outcomes(a)]
        values = plus([plan(t, n - 1, b - int(a != "N"), obj, flip) for t in children])
        if a != "N":
            values = values[:-1] + (
                values[-1] + 16 * sum(map(sum, children)) * 512 ** (n - 1),
            )
        out[a] = values
    return out


def choice(s, n, b, obj, r, flip=1):
    table = options(s, n, b, obj, r, flip)
    best = max(table, key=lambda a: rank(table[a], obj))
    return best, table[best]


@cache
def plan(s, n, b, obj, flip=1):
    if not n:
        return finish(s)
    return plus([choice(s, n, b, obj, r, flip)[1] for r in m.SIGNS])


def fixed(s, order):
    if not order:
        return finish(s)
    a = order[0]
    row = plus(
        [
            fixed(m.step(s, r, a, o), order[1:])
            for r, o in product(m.SIGNS, m.outcomes(a))
        ]
    )
    return row[:-1] + (row[-1] + int(a != "N") * 16 * sum(s) * 512 ** len(order),)


def trial(n, b):
    schedules = {
        p: fixed(m.START, p) for p in product("NVC", repeat=n) if n - p.count("N") <= b
    }

    def scale(row):
        return {k: Q(v, 64 * 512**n) for k, v in zip(METRICS, row, strict=True)}

    out = {}
    for obj in OBJECTIVES:
        order = max(schedules, key=lambda p: rank(schedules[p], obj))
        row = plan(m.START, n, b, obj)
        assert rank(row, obj) >= rank(schedules[order], obj)
        out[obj] = {
            "policy": scale(row),
            "fixed": scale(schedules[order]),
            "order": "".join(order),
            "first": [choice(m.START, n, b, obj, r)[0] for r in m.SIGNS],
        }
    return {"n": n, "b": b, "base": scale(schedules[("N",) * n]), "arms": out}


if __name__ == "__main__":
    print(
        json.dumps(
            [trial(n, min(2, n)) for n in range(1, 6)], sort_keys=True, default=str
        )
    )
