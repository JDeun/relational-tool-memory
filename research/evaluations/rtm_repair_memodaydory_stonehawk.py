"""Exact posterior response to replacing one event, keeping all actions fixed."""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_iriskite as a

ERROR = Q(1, 10)


def sign(x, j):
    return 2 * ((x >> j) & 1) - 1


def like(x, j, y):
    return 1 if y is None else 1 - ERROR if sign(x, j) == y else ERROR


def paths(tr, y):
    rows = []
    for p, q, r in product(range(4), repeat=3):
        mass = (
            tr[p]
            * tr[p ^ q]
            * tr[q ^ r]
            * like(p, 0, y[0])
            * like(q, 1, y[1])
            * like(r, 0, y[2])
        )
        rows.append((p, r, mass))
    total = sum(v for _, _, v in rows)
    return [(p, r, v / total) for p, r, v in rows]


def filt(tr, y):
    d = [1, 0, 0, 0]
    for j, v in enumerate(y):
        u = a.combine(d, tr)
        m = [p * like(i, j % 2, v) for i, p in enumerate(u)]
        d = [p / sum(m) for p in m]
    return d


def compare(tr, tail):
    log = [-1, *tail]

    def apply(v):
        log[0] = v
        post = filt(tr, log)
        full = paths(tr, log)
        assert post == [sum(p for _, r, p in full if r == i) for i in range(4)]
        return post

    neg = apply(-1)
    pos = apply(1)
    assert apply(-1) == neg and apply(1) == pos
    omit = paths(tr, (None, *tail))
    c = 1 - 2 * ERROR
    x = sum(sign(i, 0) * p for i, _, p in omit)
    out = []
    for j in (0, 1):
        z = sum(sign(r, j) * p for _, r, p in omit)
        cov = sum(sign(i, 0) * sign(r, j) * p for i, r, p in omit) - x * z
        before, after = [
            sum(sign(i, j) * p for i, p in enumerate(d)) for d in (neg, pos)
        ]
        assert after - before == 2 * c * cov / (1 - c * c * x * x)
        out.append([before, after, cov, (before > 0) != (after > 0)])
    return out


def study():
    data = []
    for g, l in product((Q(0), Q(1, 20), Q(1, 5)), (Q(1, 20), Q(1, 5))):
        tr = a.kernel(g, l, n=2)
        vals = [compare(tr, tail) for tail in product((-1, 1), repeat=2)]
        if not g:
            assert all(t[1][2] == 0 for t in vals)
        data.append([g, l, vals])
    return data


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
