"""Four observationally equal structural laws with different command propagation."""

import json
from fractions import Fraction as Q
from itertools import product

SIG = (-1, 1)


def run(k, s, u, noise, cmd, b):
    t = s * noise
    x = u * t if k == 2 else u
    y = u if k == 2 else u * t
    if cmd == 1:
        x = b
    if cmd == 2:
        y = b
    if cmd == 3:
        x = -x
    if cmd == 4:
        y = -y
    if k == 1 and cmd in (1, 3):
        y = t * x
    if k == 2 and cmd in (2, 4):
        x = t * y
    if k == 4 and cmd in (1, 3):
        y = s * u if noise == 1 else -s * x
    return x, y


def law(k, s, q, cmd):
    p = {v: Q(0) for v in product(SIG, repeat=2)}
    for u, r, b in product(SIG, repeat=3):
        p[run(k, s, u, r, cmd, b)] += (q if r == -1 else 1 - q) / 4
    assert sum(p.values()) == 1
    assert all(sum(v * a[j] for a, v in p.items()) == 0 for j in (0, 1))
    return p


def moment(k, s, q, cmd):
    return sum(x * y * w for (x, y), w in law(k, s, q, cmd).items())


def solve(q):
    r = 1 - 2 * q
    rows = []
    for k in range(1, 5):
        for s in SIG:
            assert law(k, s, q, 0) == law(1, s, q, 0)
        row = [moment(k, 1, q, i) for i in range(5)]
        assert row == [-moment(k, -1, q, i) for i in range(5)]
        rows.append(row)
    assert rows == [
        [r, r, 0, r, -r],
        [r, 0, r, -r, r],
        [r, 0, 0, -r, -r],
        [r, -q, 0, -1, -r],
    ]
    return [q, rows]


def study():
    return [solve(Q(1, d)) for d in (8, 4, 3)]


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
