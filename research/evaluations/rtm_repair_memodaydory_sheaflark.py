"""Two fixed interventions require an additional interaction with the future target."""

import json
from fractions import Fraction as Q
from itertools import product

S = (-1, 1)


def check(t):
    rows = []
    for k, u, v, w, z in product(range(3), S, S, S, S):
        mass = (1 + t * u * v * w) / 48
        first = (Q(1, 2), Q(3, 4), Q(1, 4))[k] * u
        second = (Q(1, 2), Q(1, 4), Q(3, 4))[k] * v
        rows.append((mass, first, second, w))

    def coeff(i, j, target):
        return sum(p * x**i * y**j * w**target for p, x, y, w in rows)

    b = [(r, s) for r, s in product(range(2), repeat=2)]
    numer = [coeff(i, j, 1) for i, j in b]
    denom = [coeff(i, j, 0) for i, j in b]
    assert denom[0] == 1
    out = []
    for a, c in product((-1, 0, 1), repeat=2):
        z = [a**i * c**j for i, j in b]

        def dot(row, z=z):
            return sum(x * y for x, y in zip(row, z, strict=True))

        v = dot(numer) / dot(denom)
        totals = [
            sum(p * (1 + a * x) * (1 + c * y) * w**i for p, x, y, w in rows)
            for i in (0, 1)
        ]
        assert v == totals[1] / totals[0]
        out.append(v)
    return {
        "first": [numer[0], numer[2], denom[2]],
        "interaction": numer[3],
        "answers": out,
    }


def study():
    rows = [check(t) for t in (-Q(1, 2), Q(0), Q(1, 2))]
    assert (
        rows[0]["first"] == rows[2]["first"]
        and rows[0]["answers"][-1] < 0 < rows[2]["answers"][-1]
    )
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
