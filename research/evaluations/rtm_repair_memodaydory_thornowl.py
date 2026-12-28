"""One repeat or another condition. Score the cause and subsequent raw pair separately."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

CASES = ((Q(1, 5), Q(5, 8), Q(1, 10)), (Q(1, 20), Q(1, 5), Q(1, 20)))


def law(params):
    out = []
    for g, a, b in product((0, 1), repeat=3):
        mass = prod(
            p.numerator if x else p.denominator - p.numerator
            for x, p in zip((g, a, b), params, strict=True)
        )
        out.append(((g | a, g | b, g), mass))
    return out


def policies(params, arms="AB"):
    rows = law(params)
    scale = 25 * sum(m for _, m in rows)
    result = {}
    for i in "AB":
        for j, k in product(arms, repeat=2):
            total = [0, 0, 0, 0, 0, 0]
            for x, y in product(range(2), repeat=2):
                prob = [0] * 4
                latent = [0] * 2
                for w, m in rows:
                    v = (
                        m
                        * (4 if w["AB".index(i)] == x else 1)
                        * (4 if w["ABR".index((j, k)[x])] == y else 1)
                    )
                    prob[2 * w[0] + w[1]] += v
                    latent[w[2]] += v
                total[0] += max(prob)
                total[1] += max(latent)
                total[2 + 2 * x] += max(prob)
                total[3 + 2 * x] += sum(prob)
            assert total[3] + total[5] == scale
            result[i + j + k] = [
                Q(total[0], scale),
                Q(total[1], scale),
                Q(total[2], total[3]),
                Q(total[4], total[5]),
            ]
    return result


def study():
    return [policies(x) for x in CASES]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
