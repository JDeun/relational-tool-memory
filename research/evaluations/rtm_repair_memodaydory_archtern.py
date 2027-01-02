"""One-step posterior changes reconstructed from first and second signed moments."""

import json
from fractions import Fraction as Q
from itertools import product

SIG = (-1, 1)
BANK = list(product(range(3), product(SIG, repeat=4)))


def normalize(row):
    total = sum(row)
    return [q / total for q in row]


def check(index):
    mass = normalize(
        [Q(1 + ((j + 3) * (index + 4) + j * j * index) % 41) for j in range(len(BANK))]
    )

    def mean(prob, k, js):
        return sum(
            p * prod
            for p, prod in zip(
                prob, [int(i == k) * mul(s, js) for i, s in BANK], strict=True
            )
        )

    p = [mean(mass, k, []) for k in range(3)]
    m = [[mean(mass, k, [j]) for j in range(4)] for k in range(3)]
    counted = 0
    for i, act, y in product(range(4), range(3), SIG):
        rate = [Q(3, 4) if act == 0 else Q(3, 5) * int(k + 1 == act) for k in range(3)]
        post = normalize(
            [w * (1 + y * rate[k] * s[i]) for w, (k, s) in zip(mass, BANK, strict=True)]
        )
        d = sum(rate[k] * m[k][i] for k in range(3))
        for k in range(3):
            assert mean(post, k, []) == (p[k] + y * rate[k] * m[k][i]) / (1 + y * d)
            for j in range(4):
                moment = mean(mass, k, [i, j])
                delta = y * (rate[k] * moment - d * m[k][j]) / (1 + y * d)
                assert m[k][j] + delta == mean(post, k, [j])
        counted += 1
    return counted


def mul(s, js):
    v = 1
    for j in js:
        v *= s[j]
    return v


def example(direction):
    row = [
        (i, j, (1 + Q(j, 5) + direction * Q(3 * i * j, 5)) / 4)
        for i, j in product(SIG, repeat=2)
    ]
    assert sum(p for i, j, p in row) == 1 and min(p for i, j, p in row) > 0
    return [
        sum(p * i for i, j, p in row),
        sum(p * j for i, j, p in row),
        sum(p * j * (1 + Q(3 * i, 4)) for i, j, p in row),
    ]


def study():
    return {
        "checks": sum(check(k) for k in range(6)),
        "example": [example(s) for s in SIG],
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
