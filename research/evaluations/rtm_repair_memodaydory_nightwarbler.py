"""Exact finite-horizon experiment design with a uniform reference law."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_warblingfinch as w

START = ((1, 1),) * 4


def update(s, j, z):
    a, b = s[j]
    return s[:j] + (((2 * a, 0) if z == 0 else (0, 2 * b)),) + s[j + 1 :]


def evidence(s):
    return 8 + sum(sum(k) for k in s)


def gain(s):
    return max(abs(a - b) for a, b in s)


def choice(s):
    return max(range(4), key=lambda i: abs(s[i][0] - s[i][1])) // 2


def predict(s, i, u, r):
    d = [a - b for a, b in s[2 * i : 2 * i + 2]]
    m = (1 - 2 * u) * (d[0] + (1 - 2 * r) * d[1])
    e = int(m < 0)
    return e, e ^ r


@cache
def value(s, n, greedy=False):
    if not n:
        return gain(s), None

    def branch(i, left, mode):
        return sum(value(update(s, i, z), left - 1, mode)[0] for z in w.BITS)

    if greedy:
        act = max(range(4), key=lambda j: branch(j, 1, False))
        return branch(act, n, True), act
    vals = [branch(j, n, False) for j in range(4)]
    return max(vals), vals.index(max(vals))


def fixed(count):
    # Number of reference histories per live/dead edge.
    cells = [[(0, 1)] if not n else [(1 << n, 2), (0, (1 << n) - 2)] for n in count]
    total = 0
    for terms in product(*cells):
        scale = 1
        for _, c in terms:
            scale *= c
        total += scale * max(x for x, _ in terms)
    return total


def verify(s):
    weights = [8] + [v for pair in s for v in pair]
    opts = []
    for i in w.BITS:
        hit = joint = 0
        for weight, world in zip(weights, w.WORLDS, strict=True):
            if not weight:
                continue
            rows = list(w.cases(world))
            for c in rows:
                u = w.Register(*c[:2]).diagnostic(i, 1)
                r = w.Register(*c[2:]).write(0)
                pred = predict(s, i, u, r)
                hit += Q(
                    weight * sum(x == y for x, y in zip(pred, c[2:], strict=True)),
                    2 * len(rows),
                )
                joint += Q(weight * int(pred == c[2:]), len(rows))
        assert hit == joint
        opts.append(hit)
    assert opts[choice(s)] == max(opts) == Q(evidence(s) + gain(s), 2)


def record(n):
    options = [
        (fixed((a, b, c, n - a - b - c)), (a, b, c, n - a - b - c))
        for a in range(n + 1)
        for b in range(n + 1 - a)
        for c in range(n + 1 - a - b)
    ]
    best = max(x[0] for x in options)
    scale = 32 * (1 << n)

    def score(v):
        return str(Q(1, 2) + Q(v, scale))

    return {
        "n": n,
        "ignore": "1/2",
        "oracle": "3/4",
        "fixed": score(best),
        "counts": next(k for v, k in options if v == best),
        "greedy": score(value(START, n, True)[0]),
        "plan": score(value(START, n)[0]),
    }


if __name__ == "__main__":
    cells = {START}
    for _ in range(3):
        cells |= {update(s, i, z) for s in cells for i in range(4) for z in w.BITS}
    for s in sorted(cells):
        verify(s)
    rows = [record(n) for n in range(11)]
    assert all(
        Q(r["plan"]) >= max(Q(r["fixed"]), Q(r["greedy"])) and Q(r["plan"]) <= Q(3, 4)
        for r in rows
    )
    print(json.dumps({"checks": len(cells), "rows": rows}, sort_keys=True))
