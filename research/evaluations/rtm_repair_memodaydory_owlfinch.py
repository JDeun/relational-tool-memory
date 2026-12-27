"""OWLFINCH. Exact conditional gain of a second observation."""

import json
from fractions import Fraction as F
from itertools import permutations


def effect(i, k):
    if i < 4:
        return F(k // 2 == i, 2)
    return F(3 * (i - 4 == k), 4)


def study():
    total = wrong = flips = positive = 0
    best = F(0)
    for counts in ([1] * 8, [8] + [0] * 7, [3, 1, 2, 2, 0, 0, 0, 0]):
        for a, b in permutations(range(12), 2):
            weights = [
                (F(c, 8), effect(a, i), effect(b, i)) for i, c in enumerate(counts) if c
            ]
            A = sum(w * x for w, x, y in weights)
            B = sum(w * y for w, x, y in weights)
            C = sum(w * x * y for w, x, y in weights)
            for j in range(-2, 3):
                t = F(j, 2)
                gain = -(1 + abs(A * t)) / 2
                check = F(0)
                for z in (F(-1), F(-1, 4), F(1, 4), F(1)):
                    pos, neg = [
                        sum(
                            w * (1 + s * x * t) * (1 + s * y * z) for w, x, y in weights
                        )
                        / 8
                        for s in (1, -1)
                    ]
                    pred = (pos - neg) / (pos + neg)
                    assert pred == (A * t + B * z) / (1 + C * t * z)
                    estimated = (A * t + B * z) / (1 + A * B * t * z)
                    wrong += estimated != pred
                    flips += (estimated > 0) != (pred > 0)
                    total += 1
                    gain += max(pos, neg)
                    check += max(0, B * abs(z) - abs(A * t)) / 8
                assert check == gain
                positive += gain > 0
                best = max(best, gain)
    return {
        "total": total,
        "wrong": wrong,
        "flips": flips,
        "positive": positive,
        "best": str(best),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
