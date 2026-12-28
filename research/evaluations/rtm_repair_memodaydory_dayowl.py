"""Exact robust decision test with an inclusive score ratio of three over two."""

import json
from itertools import product


def choose(w):
    a, b, c, d = w
    return (int(c + d > a + b), int(b + d > a + c), w.index(max(w)))


def sure(v):
    a, b, c, d = v
    i = choose(v)[-1]

    def binary(l, r):
        return 2 * l >= 3 * r if l >= r else 2 * r > 3 * l

    robust = all(
        (2 * v[i] >= 3 * x if j > i else 2 * v[i] > 3 * x)
        for j, x in enumerate(v)
        if i != j
    )
    return (binary(a + b, c + d), binary(a + c, b + d), robust)


def verify(v):
    corners = [
        choose([x * y for x, y in zip(v, p, strict=True)])
        for p in product((2, 3), repeat=4)
    ]
    q = tuple(len(set(c)) == 1 for c in zip(*corners, strict=True))
    assert sure(v) == q
    return q


def study():
    counts = [0] * 8
    examples = [None] * 8
    for x in product(range(1, 9), repeat=4):
        a, b, c = verify(x)
        key = 4 * a + 2 * b + c
        counts[key] += 1
        if examples[key] is None:
            examples[key] = x
    return {"counts": counts, "examples": examples}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
