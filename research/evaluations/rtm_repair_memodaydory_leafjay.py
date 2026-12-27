"""Minimum expected random-access reads retaining the full answer."""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_alderfinch as a


def trial(n):
    start = (-1,) * 6

    def setat(k, i, x):
        return k[:i] + (x,) + k[i + 1 :]

    @cache
    def solve(key):
        free = [i for i, x in enumerate(key) if x < 0]
        if not free:
            return 0, a.data()[key][1][:n], None, a.data()[key][0]
        choices = []
        for i in free:
            children = [solve(setat(key, i, j)) for j in range(4)]
            labels = {c[1] for c in children}
            mass = sum(c[3] for c in children)
            if len(labels) == 1 and None not in labels:
                return 0, children[0][1], None, mass
            choices.append((mass + sum(c[0] for c in children), None, i, mass))
        return min(choices, key=lambda t: (t[0], -t[2]))

    @cache
    def read(log):
        k = start
        order = ()
        while True:
            _, value, i, _ = solve(k)
            if i is None:
                return value, order
            order += (i,)
            k = setat(k, i, log[i])

    optimum, _, first, mass = solve(start)
    states = solve.cache_info().currsize
    assert mass == a.DEN
    paths = Counter()
    reuse = cost = 0
    for key, (p, y) in a.data().items():
        v, order = read(key)
        assert v == y[:n]
        paths[order] += p
        cost += p * len(order)
        for i, new in a.edits(key):
            if i not in order:
                assert read(new) == (v, order)
                reuse += 1
    assert cost == optimum
    return {
        "n": n,
        "first": first,
        "length": float(Q(cost, a.DEN)),
        "states": states,
        "reuse": reuse,
        "paths": [(k, float(Q(p, a.DEN))) for k, p in sorted(paths.items())],
    }


def study():
    return [trial(n) for n in (1, 2, 3)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
