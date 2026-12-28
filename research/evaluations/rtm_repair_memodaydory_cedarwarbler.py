"""A later delta-rule update can expose a previously invisible relation."""

import json
from fractions import Fraction as Q

K = (Q(1), Q(0))
L = (Q(3, 5), Q(4, 5))


def dot(x, y):
    return sum(i * j for i, j in zip(x, y, strict=True))


def advance(x, k, v, alpha, beta):
    pred = alpha * dot(x, k)
    error = v - pred
    step = beta * error
    return [pred, error, step], tuple(
        alpha * z + step * i for z, i in zip(x, k, strict=True)
    )


def study():
    rows = []
    for a, b in [(1, Q(1, 4)), (Q(1, 2), Q(3, 4))]:
        parts, x = advance((Q(1, 2), 0), K, 1, a, b)
        _, y = advance(x, L, 0, 1, Q(1, 2))
        rows.append([*parts, *x, y[1], int(y[1] > -Q(7, 40))])
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), default=str))
