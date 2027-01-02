"""Linear lower bound on exact convolution carry in an open input set."""

import json
from fractions import Fraction as Q
from random import Random

SEEDS = range(41801001, 41801009)


def rank(rows):
    pivots = {}
    for row in rows:
        v = list(map(Q, row))
        for i in range(len(v)):
            s = v[i]
            if not s:
                continue
            if i not in pivots:
                pivots[i] = [x / s for x in v]
                break
            v = [a - s * b for a, b in zip(v, pivots[i], strict=True)]
    return len(pivots)


def matrix(proj, kernel):
    # Input slots oldest first. Future offsets 0..2 do not include fresh inputs.
    return [
        [z * (tap[i - t] if i >= t else 0) for i in range(3) for z in p]
        for t in range(3)
        for p, tap in zip(proj, kernel, strict=True)
    ]


def experiment(seed):
    g = Random(seed)
    w = [[g.randint(-4, 4) for _ in range(8)] for _ in range(48)]
    k = [[g.choice((-3, -1, 1, 3)) for _ in range(3)] for _ in range(48)]
    return {
        "seed": seed,
        "full": rank(matrix(w, k)),
        "subset": rank(matrix(w[::2], k[::2])),
        "oldest_gone": rank(matrix(w, [[0, *v[1:]] for v in k])),
        "duplicate": rank(matrix([[*v[:-1], v[0]] for v in w], k)),
    }


if __name__ == "__main__":
    print(json.dumps([experiment(s) for s in SEEDS], sort_keys=True))
