"""Exact observability of time-varying joint source faults."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import isqrt

P = (Q(1, 3), Q(1, 2), Q(2, 3))
L = tuple(Q(i, 4) for i in (-2, -1, 0, 1, 2, 3))
E = tuple((Q(a, 8), Q(b, 8)) for a, b in ((1, 7), (2, 6), (1, 5), (3, 7), (4, 4)))
GRID = tuple(product(P, L, E))


def law(model, gaps):
    p, r, (a, b) = model
    paths = {(): (1 - p, p)}
    for dt in (0, *gaps):
        t = r**dt
        nxt = {}
        for seq, (x, y) in paths.items():
            hi = y * t + (x + y) * p * (1 - t)
            lo = x + y - hi
            nxt[seq + (0,)] = (lo * (1 - a), hi * (1 - b))
            nxt[seq + (1,)] = (lo * a, hi * b)
        paths = nxt
    out = {k: x + y for k, (x, y) in paths.items()}
    assert sum(out.values()) == 1 and min(out.values()) >= 0
    return out


def recover(dist):
    m = sum(v * s[0] for s, v in dist.items())
    c1 = sum(v * (i - m) * (j - m) for (i, j, _), v in dist.items())
    c2 = sum(v * (i - m) * (k - m) for (i, _, k), v in dist.items())
    k3 = sum(v * (i - m) * (j - m) * (k - m) for (i, j, k), v in dist.items())
    if not c1:
        return None
    lam = c2 / c1
    var = c1 / lam
    skew = k3 / (lam**2 * var)
    z = skew**2 + 4 * var
    d = Q(isqrt(z.numerator), isqrt(z.denominator))
    assert d * d == z
    p = (1 - skew / d) / 2
    return p, lam, (m - p * d, m + (1 - p) * d)


def study():
    two = Counter()
    three = Counter()
    ambiguous = Counter()
    for m in GRID:
        tri = law(m, (1, 1))
        fit = recover(tri)
        if fit is None:
            assert not m[1] or m[2][0] == m[2][1]
            ambiguous[tuple(tri.values())] += 1
        else:
            assert m == fit
            two[tuple(law(m, (1,)).values())] += 1
            three[tuple(tri.values())] += 1
    return {
        "n": len(GRID),
        "regular": three.total(),
        "triples": len(three),
        "pairs": len(two),
        "pair_ties": sum(v > 1 for v in two.values()),
        "singular": ambiguous.total(),
        "singular_laws": len(ambiguous),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
