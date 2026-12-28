"""Count writable directions and recoverable dependent targets."""

import json
from itertools import combinations


def free(g, t):
    return [i for i in t if i not in g]


def study():
    out = []
    for r in range(9):
        for q in range(1, 5):
            counts = [0] * (q + 1)
            for g in combinations(range(8), r):
                for t in combinations(range(8), q):
                    z = free(g, t)
                    assert len(z) == len(set(g) | set(t)) - r
                    assert len(z) <= min(q, 8 - r)
                    counts[len(z)] += 1
            out.append([r, q, counts])
    return out


if __name__ == "__main__":
    print(json.dumps(study()))
