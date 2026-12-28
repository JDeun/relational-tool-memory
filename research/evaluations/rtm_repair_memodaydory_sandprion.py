"""Exact restoration of ordered state after point revisions."""

import json
from itertools import product

import rtm_repair_memodaydory_crownwren as c

IDENTITY = ((1, 0), (0, 1))


def mul(a, b):
    return tuple(
        tuple(
            sum(x * y for x, y in zip(r, col, strict=True))
            for col in zip(*b, strict=True)
        )
        for r in a
    )


class Bank:
    def __init__(self, x):
        self.n = 1 << (len(x) - 1).bit_length()
        self.state = [IDENTITY] * (2 * self.n)
        for j, v in enumerate(x):
            self.set(j, v)

    def set(self, j, x):
        u = self.n + j
        self.state[u] = c.leaves(j, x)
        while u > 1:
            u //= 2
            self.state[u] = mul(self.state[2 * u], self.state[2 * u + 1])

    def read(self):
        (a, b), (d, e) = self.state[1]
        return c.finish(3 * a + d, 3 * b + e)


def check(n):
    same = [0] * n
    for x in product((0, 1), repeat=n):
        t = Bank(x)
        before = t.state.copy()
        p = c.seq(x)
        assert p == t.read()
        for j, v in enumerate(x):
            y = x[:j] + (v ^ 1,) + x[j + 1 :]
            t.set(j, v ^ 1)
            after = t.state.copy()
            z = c.seq(y)
            assert z == t.read()
            same[j] += p.index(max(p)) == z.index(max(z))
            t.set(j, v)
            assert before == t.state and p == t.read()
            t.set(j, v ^ 1)
            assert after == t.state and z == t.read()
            t.set(j, v)
    return same


def study():
    return [check(n) for n in range(1, 9)]


if __name__ == "__main__":
    print(json.dumps(study()))
