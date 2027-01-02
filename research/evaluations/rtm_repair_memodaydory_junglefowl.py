"""JUNGLEFOWL. Isolate copying and shared noise by signed calibration."""

import json
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

SIG = (-1, 1)
ROWS = tuple(product(SIG, repeat=4))
PAIRS = tuple(combinations(range(4), 2))
MODES = ((0, 0), (2, 0), (0, 2), (1, 2), (0, 4))


def law(a, s, c, edge):
    i, j = edge
    out = {}
    for d, y in product(ROWS, repeat=2):
        e = [v * w for v, w in zip(d, y, strict=True)]
        weight = prod((1 + a * e[k]) / 2 for k in range(4) if k != j)
        target = (
            (1 - s - c) * (1 + a * e[j]) / 2 + s * (e[i] == e[j]) + c * (y[i] == y[j])
        )
        out[d, y] = weight * target / 16
    assert sum(out.values()) == 1
    return out


def estimate(pmf):
    means = [sum(m * d[i] * y[i] for (d, y), m in pmf.items()) for i in range(4)]
    a = max(means)
    estimates = {}
    for i, j in PAIRS:
        pos = neg = F(0)
        for (d, y), w in pmf.items():
            value = 2 * y[i] * y[j] * w
            if d[i] == d[j]:
                pos += value
            else:
                neg += value
        copied = (pos + neg) / 2
        excess = (pos - neg) / 2 - means[i] * means[j]
        shared = excess / (1 - a * a) if a != 1 else None
        estimates[i, j] = (shared, copied)
    return a, estimates


def study():
    count = recognised = singular = unknown = collisions = edges = 0
    for a, edge, (s0, c0) in product(map(F, ("0", "1/2", "3/4", "1")), PAIRS, MODES):
        s, c = F(s0, 4), F(c0, 4)
        pmf = law(a, s, c, edge)
        gain, result = estimate(pmf)
        assert gain == a
        count += 1
        for pair, (d, k) in result.items():
            assert k == (c if pair == edge else 0)
            if d is not None:
                assert d == (s if pair == edge else 0)
            edges += 1
        candidates = [key for key, (d, k) in result.items() if d or k]
        if a == 1:
            singular += 1
            if c < 1:
                unknown += 1
                assert law(a, 1 - c, c, edge) == law(a, F(0), c, edge)
                collisions += 1
        if candidates:
            assert candidates == [edge]
            recognised += 1
        else:
            assert c == 0 and (s == 0 or a == 1)
    return {
        "worlds": count,
        "edges": edges,
        "identified_links": recognised,
        "singular": singular,
        "ambiguous": unknown,
        "collisions": collisions,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
