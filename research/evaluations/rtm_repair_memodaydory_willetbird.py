"""Certify compressed value functions against every ordered intervention path."""

import json
from functools import cache

import rtm_repair_memodaydory_riverchat as r
from rtm_repair_memodaydory_riverchat import t


def state(c):
    return (*r.reduce(c), sum(c[:2]))


def invert(key):
    n, u, v, i = key
    return (i - u) // 2, (i + u) // 2, (n - i - v) // 2, (n - i + v) // 2


def child(s, j):
    n, u, v, i = s
    z = 2 * (j % 2) - 1
    return n + 1, u + z * (j < 2), v + z * (j >= 2), i + (j < 2)


@cache
def solve(s):
    p = r.full(2, invert(s))
    best = (sum(t.miss(p, t.choose(p))) / 2, -1)
    if s[0] < 6:
        for a in t.B:
            best = min(
                best,
                (
                    sum(p) * t.price(a)
                    + sum(solve(child(s, 2 * a + b))[0] for b in t.B),
                    a,
                ),
            )
    return best


def study():
    nodes = [0] * 7
    known = [set() for _ in nodes]
    repairs = 0

    def visit(path, s, p):
        nonlocal repairs
        n = len(path)
        nodes[n] += 1
        known[n].add(s)
        c = invert(s)
        assert r.code(path) == c == r.code(path[::-1]) and r.full(2, c) == p
        assert solve(s) == t.plan(p, 6 - n)
        for i, j in enumerate(path):
            f = r.code(path[:i] + (j ^ 1,) + path[i + 1 :])
            assert state(f) == state(r.fix(c, j)) and invert(state(f)) == f
            assert r.fix(f, j ^ 1) == c
            repairs += 1
        if n < 6:
            for j in range(4):
                visit(path + (j,), child(s, j), t.step(p, j // 2, j % 2))

    visit((), (0, 0, 0, 0), t.start(2))
    size = list(map(len, known))
    return {
        "full": nodes,
        "reduced": size,
        "branches": [sum(x[:-1]) * 4 for x in (nodes, size)],
        "bits": [(sum(x) - 1).bit_length() for x in (nodes, size)],
        "edits": repairs,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
