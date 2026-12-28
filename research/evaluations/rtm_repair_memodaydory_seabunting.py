"""Prediction of persistent exceptions under independent tests and duplicated records."""

import json
from fractions import Fraction as Q
from itertools import product


def weights(p, e, obs):
    return [(p if j else 1 - p) * prod_prob(j, e, obs) for j in range(2)]


def prod_prob(j, e, obs):
    n = obs.count(j)
    return (1 - e) ** n * e ** (len(obs) - n)


def hit(p, e, k):
    return sum(max(weights(p, e, bits)) for bits in product((0, 1), repeat=k))


def trial(p, e):
    values = [hit(p, e, k) for k in range(3)]
    check = weights(p, e, (1,))
    extra = max(weights(p, e, (0,))) + sum(max(weights(p, e, (1, v))) for v in (0, 1))
    naive = sum(
        weights(p, e, (i,))[max(range(2), key=weights(p, e, (i, i)).__getitem__)]
        for i in (0, 1)
    )
    return list(map(str, (*values, extra, sum(check), naive)))


def study():
    def bounds(e):
        points = [
            i
            for i in range(1, 51)
            if hit(Q(i, 100), e, 2) > hit(Q(i, 100), e, 1) == hit(Q(i, 100), e, 0)
        ]
        return [min(points), max(points), len(points)]

    return {
        "case": trial(Q(1, 16), Q(1, 10)),
        "ranges": [bounds(e) for e in (Q(1, 10), Q(1, 5))],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
