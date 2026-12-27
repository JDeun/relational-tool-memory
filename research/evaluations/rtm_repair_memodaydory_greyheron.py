"""Associative posterior propagation over mutable event intervals."""

import json
from itertools import product
from math import gcd

import rtm_repair_memodaydory_whimbrelbird as w
from rtm_repair_memodaydory_whimbrelbird import m


def leaf(event):
    v = m.weights(*event) if event is not None else (64,) * 4
    return tuple((7 * a, b, a, 7 * b) for a, b in (v[:2], v[2:]))


def multiply(l, r):
    a, b, c, d = l
    e, f, g, h = r
    return a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h


def combine(before, after):
    return tuple(multiply(b, a) for a, b in zip(before, after, strict=True))


def apply(pair, s):
    out = []
    for (a, b, c, d), (x, y) in zip(pair, (s[:2], s[2:]), strict=True):
        out.extend((a * x + b * y, c * x + d * y))
    return tuple(out)


class Tree:
    def __init__(self, log):
        self.n = len(log)
        assert self.n and not self.n & (self.n - 1)
        self.nodes = [None] * self.n + list(map(leaf, log))
        for i in range(self.n - 1, 0, -1):
            self.pull(i)

    def pull(self, i):
        self.nodes[i] = combine(self.nodes[2 * i], self.nodes[2 * i + 1])

    def edit(self, i, e):
        i += self.n
        self.nodes[i] = leaf(e)
        while i > 1:
            i //= 2
            self.pull(i)

    def read(self):
        return apply(self.nodes[1], m.START)


def clean(s):
    g = gcd(*s)
    return tuple(i // g for i in s)


def replay(log):
    s = m.START
    for e in log:
        if e is None:
            s = tuple(v * 64 for v in m.advance(s))
        else:
            s = m.step(s, *e)
    return s


def read(s):
    return tuple(w.signal(s, k) >= 0 for k in ("write", "report", "cause"))


def study():
    logs = edits = prob = ans = 0
    for row in product(
        *[tuple((r, a, o) for r in m.SIGNS for o in m.outcomes(a)) for a in "NNVNNNCN"]
    ):
        logs += 1
        seq = list(row)
        tree = Tree(row)
        initial = tree.read()
        assert initial == replay(seq)
        for i, (r, a, o) in enumerate(row):
            new = (-r, a, o)
            output = []
            for action in (new, None, row[i], new):
                seq[i] = action
                tree.edit(i, action)
                out = tree.read()
                assert out == replay(seq)
                output.append(out)
                edits += 1
            assert output[0] == output[3] and initial == output[2]
            short = replay(row[:i] + row[i + 1 :])
            prob += int(clean(short) != clean(output[1]))
            ans += int(read(short) != read(output[1]))
            seq[i] = row[i]
            tree.edit(i, row[i])
    assert prob > 0
    return {
        "logs": logs,
        "edits": edits,
        "positions": logs * 8,
        "different": prob,
        "changed": ans,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
