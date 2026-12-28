"""A spanning tree preserves three selected pairwise distributions exactly."""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod

I = range(4)
EDGES = list(combinations(I, 2))
X = list(product((-1, 1), repeat=4))


def trees():
    for graph in combinations(EDGES, 3):
        touched = {0}
        for _ in I:
            for edge in graph:
                if touched.intersection(edge):
                    touched.update(edge)
        if len(touched) == 4:
            yield graph


def law(orientation):
    return {
        x: sum(
            prod(Q(2 + a * b * t, 4) for a, b in zip(x, orientation, strict=True))
            for t in (-1, 1)
        )
        / 2
        for x in X
    }


def marginal(p, x, ids):
    return sum(v for row, v in p.items() if all(row[i] == x[i] for i in ids))


def rebuild(p, g):
    ans = {}
    for x in X:
        v = [marginal(p, x, [i]) for i in I]
        ans[x] = prod(v) * prod(marginal(p, x, (i, j)) / (v[i] * v[j]) for i, j in g)
    return ans


def study():
    vals = []
    for orient in ((1, 1, 1, 1), (1, -1, 1, -1)):
        p = law(orient)
        for g in trees():
            q = rebuild(p, g)
            assert sum(q.values()) == 1 and min(q.values()) > 0
            assert all(
                marginal(q, x, edge) == marginal(p, x, edge) for edge in g for x in X
            )
            others = [
                abs(marginal(p, x, edge) - marginal(q, x, edge))
                for edge in EDGES
                if edge not in g
                for x in X
            ]
            vals.append(
                [
                    max(others),
                    sum(abs(p[x] - q[x]) for x in X) / 2,
                    abs(sum((p[x] - q[x]) * prod(x) for x in X)),
                ]
            )
    return {
        "count": len(vals),
        "bounds": [[min(a), max(a)] for a in zip(*vals, strict=True)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
