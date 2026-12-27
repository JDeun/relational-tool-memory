"""Exact invertibility after the finite convolution tail."""

import json
from fractions import Fraction as Q
from random import Random


def det(x):
    a, b, c = x
    return sum(
        a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3])
        for i in range(3)
    )


def trial(seed):
    g = Random(seed)
    state = [[Q(int(i == j)) for j in range(3)] for i in range(3)]
    difference = [[Q(g.choice((-1, 1)), 2) for _ in range(2)] for _ in range(3)]
    d = 1
    rows = []
    for i in range(1, 17):
        decay = Q(g.randrange(3, 8), 8)
        d *= decay**3
        state = [[u * decay for u in row] for row in state]
        for _ in range(3):
            beta = Q(g.randrange(1, 8), 8)
            k = [Q(g.randrange(-2, 3), 4) for _ in range(3)]
            h = [sum(k[b] * state[b][j] for b in range(3)) for j in range(3)]
            state = [
                [state[u][j] - beta * k[u] * h[j] for j in range(3)] for u in range(3)
            ]
            d *= 1 - beta * sum(z * z for z in k)
        if i in (1, 3, 4, 8, 16):
            drift = [
                sum(row[t] * difference[t][j] for t in range(3))
                for row in state
                for j in range(2)
            ]
            assert det(state) == d and d > 0 and any(drift)
            rows.append({"t": i, "det": str(d), "max_abs": str(max(map(abs, drift)))})
    return rows


if __name__ == "__main__":
    print(json.dumps([trial(i) for i in range(41501001, 41501009)], sort_keys=True))
