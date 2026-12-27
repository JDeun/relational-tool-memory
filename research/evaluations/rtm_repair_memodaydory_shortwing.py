"""SHORTWING. Exact frontier for two independent addresses chosen by a common direction."""

import json
from fractions import Fraction as F
from itertools import product

VALUES = (-3, -1, 1, 3)
OBS = list(product(VALUES, repeat=2))


def rule(k, tie):
    mask = 0
    for i, (x, y) in enumerate(OBS):
        z = k * x + (16 - k) * y
        if (z if z else (1, x, y)[tie]) > 0:
            mask += 1 << i
    return mask


def rates(mask):
    a = b = 64
    for i, (x, y) in enumerate(OBS):
        s = 2 * ((mask >> i) & 1) - 1
        a += s * x
        b += s * y
    return a, b


def row(k, points):
    def single(v):
        a, b = v
        return k * a + (16 - k) * b

    def pair(v):
        a, b = v
        return k * a * a + (16 - k) * b * b

    opt = max(map(single, points))
    winners = [v for v in points if single(v) == opt]
    top = max(points, key=lambda v: (pair(v), single(v)))

    def metrics(v):
        s = F(single(v), 16 * 128)
        return {
            "conditional": [str(F(i, 128)) for i in v],
            "single": str(s),
            "pair": str(F(pair(v), 16 * 128 * 128)),
            "independent": str(s * s),
        }

    ties = [rates(rule(k, j)) for j in range(3)]
    assert all(single(v) == opt for v in ties)
    return {
        "p": str(F(k, 16)),
        "positive": metrics(ties[0]),
        "left": metrics(ties[1]),
        "right": metrics(ties[2]),
        "best_single": metrics(max(winners, key=pair)),
        "worst_single": metrics(min(winners, key=pair)),
        "best_pair": metrics(top),
        "different": sum(1 for v in winners if pair(v) > pair(ties[0])),
    }


def study():
    points = sorted({rates(i) for i in range(1 << len(OBS))})
    return {
        "rules": 1 << len(OBS),
        "points": len(points),
        "rows": [row(k, points) for k in range(17)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
