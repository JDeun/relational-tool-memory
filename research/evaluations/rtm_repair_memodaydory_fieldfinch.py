"""Certify a linear decision over either a full simplex or an equal-source cone."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_whimbrelbird as w
from rtm_repair_memodaydory_whimbrelbird import m


def dual(row, event, flip=1):
    z = m.advance(row, flip)
    return tuple(a * b for a, b in zip(z, m.weights(*event), strict=True))


def classify(v):
    if min(v) > 0:
        return 1
    if max(v) < 0:
        return -1
    return 0


def vec(kind):
    return tuple(w.signal(tuple(int(i == j) for j in range(4)), kind) for i in range(4))


def certify(log, kind, equal):
    value = vec(kind)
    for n, event in enumerate(reversed(log), 1):
        value = dual(value, event)
        a, b, c, d = value
        score = (
            (a + c, b + d) if equal and all(t[1] == "N" for t in log[:-n]) else value
        )
        if found := classify(score):
            return found, n
    return (1 if sum(value) >= 0 else -1), len(log)


def trial(order):
    stats = {}
    for kind in ("write", "report", "cause"):
        totals = [0, 0]
        worst = [0, 0]
        z = 0
        forced = [0, 0]
        for log in product(
            *[tuple((r, a, o) for r in m.SIGNS for o in m.outcomes(a)) for a in order]
        ):
            s = m.START
            for e in log:
                s = m.step(s, *e)
            answer = 1 if w.signal(s, kind) >= 0 else -1
            mass = sum(s)
            z += mass
            for j in (0, 1):
                pred, n = certify(log, kind, j)
                assert pred == answer
                totals[j] += n * mass
                forced[j] += mass * int(n == len(log))
                worst[j] = max(worst[j], n)
        assert z == 4 * 512 ** len(order) and totals[1] <= totals[0]
        stats[kind] = {
            "mean": [Q(x, z) for x in totals],
            "all": [Q(x, z) for x in forced],
            "worst": worst,
        }
    return stats


if __name__ == "__main__":
    print(
        json.dumps(
            {o: trial(o) for o in ("VVNNNNNNNN", "NNNNNNNNVV", "NNNNNNNNVC")},
            sort_keys=True,
            default=str,
        )
    )
