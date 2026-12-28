"""Identify a signed pair and a third switch from intervention outcomes."""

import json
from itertools import combinations, product


def hypotheses(n):
    return [
        (i, j, k, u, v, b)
        for i, j in combinations(range(n), 2)
        for k in range(n)
        if k not in (i, j)
        for u, v, b in product(range(2), repeat=3)
    ]


def bit(x, i):
    return (x >> i) & 1


def f(h, x):
    i, j, k, u, v, b = h
    return b ^ bit(x, k) ^ ((bit(x, i) ^ u) & (bit(x, j) ^ v))


def initial(n):
    return (0, *(1 << i for i in range(n)))


def panel(n):
    all_on = (1 << n) - 1
    return (*initial(n), *(all_on ^ (1 << i) for i in range(n - 1)))


def recover(n, y):
    z = y[0]
    slope = [y[1 << i] ^ z for i in range(n)]

    def pair_inside(x):
        return f0(x) ^ ((sum(s * bit(x, i) for i, s in enumerate(slope))) % 2)

    def f0(x):
        return y[x] ^ z

    pair = [i for i, x in enumerate(panel(n)[n + 1 :]) if not pair_inside(x)]
    if len(pair) == 1:
        pair.append(n - 1)
    i, j = pair
    (k,) = [t for t, d in enumerate(slope) if d and t not in pair]
    u, v = slope[j], slope[i]
    return i, j, k, u, v, z ^ (u & v)


def check(n):
    all_on = (1 << n) - 1
    signatures = set()
    names = hypotheses(n)
    for h in names:
        y = {x: f(h, x) for x in panel(n)}
        h2 = recover(n, y)
        assert h2 == h and all(f(h, x) == f(h2, x) for x in range(1 << n))
        signatures.add(tuple(f(h, x) for x in (*initial(n), all_on)))
    a, b = (0, 1, n - 1, 0, 0, 0), (0, 2, n - 1, 0, 0, 0)
    assert all(f(a, x) == f(b, x) for x in (*initial(n), all_on))
    assert f(a, 3) != f(b, 3)
    return {
        "n": n,
        "count": len(names),
        "budget": len(panel(n)),
        "simple": len(signatures),
        "counter": [f(a, 3), f(b, 3)],
    }


if __name__ == "__main__":
    print(json.dumps([check(n) for n in (4, 5, 6)], sort_keys=True))
