"""An exact observation experiment for two laws with identical sensor marginals."""

import json
from fractions import Fraction as Q
from itertools import product

P = tuple(tuple(Q(i, 100) for i in row) for row in ((45, 15, 5, 35), (15, 45, 35, 5)))
AB = tuple(product((0, 1), repeat=2))
CHANNEL = ((Q(5, 100), Q(4, 5)), (Q(13, 100), Q(92, 100)))


def emission(sensor, u, y):
    w = CHANNEL[sensor][u]
    return w if y else 1 - w


def observed(p):
    return tuple(
        sum(
            v * emission(0, i, a) * emission(1, j, b)
            for v, (i, j) in zip(p, AB, strict=True)
        )
        for a, b in AB
    )


def marg(p):
    _a, b, c, d = p
    return c + d, b + d


def utility(rows):
    assert all(sum(v) == 1 for v in rows)
    return sum(map(max, zip(*rows, strict=True))) / 2


def study():
    pair = list(map(observed, P))
    (a, b), (c, d) = map(marg, pair)
    assert (a, b) == (c, d)
    separate = tuple(i * j for i, j in product((1 - a, a), (1 - b, b)))
    det = [v - u for u, v in CHANNEL]
    assert all(det)

    def covariance(p):
        i, j = marg(p)
        return p[-1] - i * j

    for v, z in zip(P, pair, strict=True):
        assert covariance(z) == covariance(v) * det[0] * det[1]
    return {
        "single": [str(a), str(b)],
        "joint": [list(map(str, p)) for p in pair],
        "det": list(map(str, det)),
        "hit": [str(utility([separate] * 2)), str(utility(pair))],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
