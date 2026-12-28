"""Protected scores under a mixed orthogonal basis with squared norm eight."""

import json
from fractions import Fraction as Q
from itertools import product

H = [[(-1) ** ((i & j).bit_count()) for i in range(8)] for j in range(8)]


def apply(x):
    return [sum(a * b for a, b in zip(row, x, strict=True)) for row in H]


def invert(x):
    return [Q(a, 8) for a in apply(x)]


def study():
    errors = [0] * 3
    n = 0
    for y, a, b, c, u, v in product((-1, 1), repeat=6):
        base = [y, -v, u, -y, u, -v, v, u]
        x = invert(base)
        assert apply(x) == base
        for k, requested in enumerate((a, y, -y)):
            goal = [requested, b, c]
            offset = invert([0] * 6 + [b - v, c - u])
            result = apply([a + t for a, t in zip(x, offset, strict=True)])
            assert result[:6] == base[:6]
            prediction = [result[j] for j in (0, 6, 7)]
            direct = [y, b, c]
            assert prediction == direct
            errors[k] += sum(
                (l - r) ** 2 for l, r in zip(goal, prediction, strict=True)
            )
        n += 1
    return {"trials": n, "mean": [Q(e, n) for e in errors]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
