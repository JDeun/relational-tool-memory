"""Optimal reverse reading. Each node stores joint masses including the prefix."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_thornkite as t

COSTS = (Q(0), Q(1, 10000), Q(1, 1000), Q(1, 200))
RATES = (Q(1, 50), Q(1, 10), Q(1, 5), Q(2, 5))


def law(rs, n=8):
    out = {}

    def step(path, bank):
        w = [sum(sum(row) for mat in bank for row in (mat[i],)) for i in (0, 1)]
        out[path] = tuple(a * w[0] + b * w[1] for a, b in zip(*t.P, strict=True))
        if len(path) == n:
            return
        for v in (0, 1):
            p0, p1 = (Q(1, 10), Q(4, 5)) if v else (Q(9, 10), Q(1, 5))

            def update(a, b, r, p0=p0, p1=p1):
                return ((a * (1 - r) + b * r) * p0, (a * r + b * (1 - r)) * p1)

            child = [
                tuple(update(a, b, r) for a, b in mat)
                for mat, r in zip(bank, rs, strict=True)
            ]
            step(path + (v,), child)

    z = Q(1, 2 * len(rs))
    step((), [((z, 0), (0, z)) for _ in rs])
    return out


def policy(truth, belief=None, n=8):
    belief = truth if belief is None else belief
    nodes = {}
    fixed = [0] * (n + 1)
    for path, p in belief.items():
        a, b = t.hit(p, (0,)), t.hit(p, (1,))
        action = int(b > a)
        actual = t.hit(truth[path], (action,), p)
        weight = sum(truth[path])
        fixed[len(path)] += actual
        nodes[path] = (max(a, b), sum(p), actual, weight, action)

    def optimize(cost):
        def visit(x):
            val, pr, right, w, a = nodes[x]
            k = len(x)
            stop = (val - cost * k * pr, right, k * w, a * w)
            if k == n:
                return stop
            more = tuple(
                i + j for i, j in zip(visit(x + (0,)), visit(x + (1,)), strict=True)
            )
            return stop if stop[0] >= more[0] else more

        _, hit, reads, second = visit(())
        if truth is belief:
            assert hit - cost * reads >= max(v - cost * j for j, v in enumerate(fixed))
        return (hit, reads, second)

    return fixed, [optimize(c) for c in COSTS]


def encode(vals):
    return [list(map(str, row)) for row in vals]


def study():
    out = []
    for r in RATES:
        fixed, adaptive = policy(law((r,)))
        out.append(
            {
                "rate": str(r),
                "fixed": list(map(str, fixed)),
                "adaptive": encode(adaptive),
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
