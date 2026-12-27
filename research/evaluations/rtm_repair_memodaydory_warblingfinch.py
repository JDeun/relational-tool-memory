"""Joint diagnostics on a pair of simulated registers."""

import json
from collections import Counter
from itertools import product

BITS = (0, 1)
EDGES = tuple(product(BITS, repeat=2))
WORLDS = (None,) + tuple(product(range(4), BITS))


def cases(world):
    for c in product(BITS, repeat=4):
        if world is not None:
            edge, neg = world
            i, j = EDGES[edge]
            if c[i] ^ c[2 + j] != neg:
                continue
        yield c


class Register:
    def __init__(self, e, m):
        self.error = e
        self.flip = m
        self.cell = None

    def write(self, x):
        self.cell = x ^ self.error
        return self.report()

    def report(self):
        return self.cell ^ self.flip

    def read(self):
        return self.cell

    def diagnostic(self, mode, x):
        if mode == 0:
            self.cell = None
            self.write(x)
            y = self.read()
            assert y in BITS and y == x ^ self.error
            return y ^ x
        self.cell = 0
        assert self.read() == 0
        return self.report()


def probe(c, edge, x):
    a, b = EDGES[edge]
    return (Register(*c[:2]).diagnostic(a, x), Register(*c[2:]).diagnostic(b, 1 - x))


def reports(c, x):
    return (Register(*c[:2]).write(x) ^ x, Register(*c[2:]).write(1 - x) ^ (1 - x))


def summary(values):
    cnt = Counter(values)
    return [cnt[k] for k in EDGES]


def run(world):
    z = list(cases(world))
    plain = summary(reports(c, x) for c in z for x in BITS)
    assert len(set(plain)) == 1
    rows = []
    for k in range(4):
        same = summary(probe(c, k, x) for c in z for x in BITS)
        split = summary(
            (probe(c, k, 0)[0], probe(d, k, 1)[1]) for c, d in product(z, repeat=2)
        )
        assert len(set(split)) == 1
        visible = world is not None and k == world[0]
        assert (len(set(same)) > 1) == visible
        if visible:
            assert all(a ^ b == world[1] for a, b in (probe(c, k, 0) for c in z))
        rows.append({"same": same, "split": split})
    return {"world": world, "plain": plain, "probes": rows}


if __name__ == "__main__":
    print(json.dumps([run(w) for w in WORLDS], sort_keys=True))
