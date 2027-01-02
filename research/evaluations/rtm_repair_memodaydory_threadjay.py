"""Exact checks on 16 states. Integrating persistent exceptions before crossing two rules."""

import json
from itertools import combinations, product
from math import prod

import numpy as np

SEEDS = range(63601001, 63601009)
PAIRS = tuple(combinations(range(3), 2))
ENC = np.array([[j // 2, j % 2, (j // 2) ^ (j % 2)] for j in range(4)])


def grammar(n):
    return np.array(
        [
            [b ^ ((a & s).bit_count() % 2) for s in range(n)]
            for b in (0, 1)
            for a in range(n)
        ]
    )


def count(n, x, y):
    h = np.zeros((n, 4), np.int64)
    np.add.at(h, (x, y), 1)
    return h


def reduce_axis(h, k, q, e):
    hist = h.tolist()

    def mass(x, b):
        return prod(
            (1 if z[k] != b else e - 1) ** w
            for w, z in zip(hist[x], ENC.tolist(), strict=True)
        )

    weights = [tuple(mass(x, b) for b in (0, 1)) for x in range(4)]
    out = [0] * 9
    for f in grammar(4).tolist():
        terms = [
            [(1 if bit != v else q - 1) * r for v, r in enumerate(w)]
            for bit, w in zip(f, weights, strict=True)
        ]
        z = prod(map(sum, terms))
        out[0] += z
        for x, parts in enumerate(terms):
            for v, t in enumerate(parts):
                out[1 + 2 * x + v] += z // sum(parts) * (sum(parts) + (e - 2) * t)
    return out


def compact(h, q, e):
    stats = [reduce_axis(h, k, q, e) for k in range(3)]
    p = [[0] * 4 for _ in range(4)]
    total = 0
    for i, j in PAIRS:
        total += stats[i][0] * stats[j][0]
        for x in range(4):
            for y, (u, v) in enumerate(ENC[:, [i, j]].tolist()):
                p[x][y] += stats[i][1 + 2 * x + u] * stats[j][1 + 2 * x + v]
    return total, p


def brute(x, y, q, e):
    # Sum the prior mass of each full table by enumerating all rule and exception pairs.
    rules = grammar(4).tolist()
    values = list(product((0, 1), repeat=4))
    prior = [
        sum((q - 1) ** sum(a == b for a, b in zip(f, t, strict=True)) for f in rules)
        for t in values
    ]
    p = [[0] * 4 for _ in range(4)]
    total = 0
    for i, j in PAIRS:
        bits = ENC[:, [i, j]].tolist()
        for (a, r), (b, s) in product(zip(values, prior, strict=True), repeat=2):
            agree = sum(
                int(a[k] == bits[v][0]) + int(b[k] == bits[v][1])
                for k, v in zip(x, y, strict=True)
            )
            mass = r * s * (e - 1) ** agree
            total += mass
            for u in range(4):
                for v, (aa, bb) in enumerate(bits):
                    p[u][v] += mass * (e - 1) ** ((a[u] == aa) + (b[u] == bb))
    return total, p


def predict(z):
    w = np.array(z, dtype=object)
    return np.column_stack(
        [2 * (w @ ENC[:, :2]) > w.sum(1, keepdims=True), w.argmax(1)]
    ).astype(int)


def sample(rng, q, e):
    x, y = rng.integers(4, size=(2, 8))

    def check():
        t, p = compact(count(4, x, y), q, e)
        assert (t, p) == brute(x.tolist(), y.tolist(), q, e)
        assert all(sum(a) == t * e**2 for a in p)
        return predict(p)

    before = check()
    y[0] ^= 1
    delta = before != check()
    return np.stack([delta[x[0]], delta[np.arange(4) != x[0]].any(0)]).astype(int)


def study(seeds=SEEDS):
    def trial(rng):
        return [
            sum(sample(rng, q, e) for _ in range(4)).tolist()
            for q, e in ((16, 10), (4, 5))
        ]

    return [trial(np.random.default_rng(s)) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
