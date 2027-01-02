"""Stopped walks at each setting. Hold on timeout or the first suspected defect."""

import json
from collections import defaultdict
from fractions import Fraction as Q


def walk(p, cap=32):
    states = {0: Q(1)}
    cost = ok = bad = Q(0)
    for _ in range(cap):
        new = defaultdict(Q)
        for k, v in states.items():
            cost += v
            if k == -1:
                ok += v * (1 - p)
            else:
                new[k - 1] += v * (1 - p)
            if k == 3:
                bad += v * p
            else:
                new[k + 1] += v * p
        states = new
    assert ok + bad + sum(states.values()) == 1
    return ok, cost


def panel(law, k=0, end=False):
    remain = Q(1)
    cost = Q(0)
    flags = [1] * k + [0] * (32 - k)
    if end:
        flags.reverse()
    for j in flags:
        ok, n = law[j]
        cost += remain * n
        remain *= ok
    return remain, cost


def pack(law):
    return [
        [round(float(v), 10) for v in panel(law, k, rev)]
        for k, rev in ((0, False), (1, False), (1, True), (32, False))
    ]


def study():
    p = Q(1, 8)
    ordinary = [walk(p), walk(1 - p)]
    # Deliver the very first outcome four times, without independent repeats.
    copied = [(1 - q, 2 + 2 * q) for q in (p, 1 - p)]
    events = [(v, 4 * (c - 1) + 1) for v, c in ordinary]
    return {
        "independent": pack(ordinary),
        "copied": pack(copied),
        "deliveries": pack(events),
        "cap": 32 * 32,
        "valid": panel(ordinary)[0] >= Q(19, 20) and panel(ordinary, 1)[0] <= Q(1, 20),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
