"""Proportional temporal filters and a pair of simultaneous reads."""

import json
from fractions import Fraction as Q
from random import Random


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def fold(w, k):
    if not k[-1]:
        raise ValueError("no current tap")
    return tuple(a * k[-1] for a in w), tuple(Q(a, k[-1]) for a in k[:-1])


def counts(g):
    return {
        "single": [384 + 24 * g, 336 + 24 * g],
        "double": [768 + 24 * g, 672 + 32 * g],
        "stored": 24,
    }


def compare(w, k, old, choices):
    cache = {}
    for row, taps in zip(w, k, strict=True):
        scaled, h = fold(row, taps)
        if h not in cache:
            cache[h] = [dot(col, h) for col in zip(*old, strict=True)]
        for c in choices:
            ref = dot(taps, [dot(row, p) for p in old + [c]])
            value = dot(scaled, [a + b for a, b in zip(c, cache[h], strict=True)])
            assert ref == value
    return len(cache)


def experiment(seed):
    rng = Random(seed)

    def vec():
        return [rng.randint(-5, 5) for _ in range(8)]

    w = [vec() for _ in range(48)]
    old = [vec() for _ in range(3)]
    choices = [vec(), vec()]
    bad = 0
    result = {}
    for g in (1, 2, 3, 6, 8, 48):
        shape = [[j + 1, rng.choice((-2, 2)), rng.choice((-4, 4)), 3] for j in range(g)]
        k = [
            [scale * x for x in shape[i % g]]
            for i, scale in enumerate(rng.choices([-3, -1, 2, 4], k=48))
        ]
        n = compare(w, k, old, choices)
        assert n == g
        result[g] = counts(n)
        if g < 48:
            k[-1][0] += 1
            assert compare(w, k, old, choices) == g + 1
            bad += int(dot(w[-1], old[0]) != 0)
    # These 48 profiles span only the constant and first-lag basis.
    rank_two = compare(w, [[i + 1, 0, 0, 1] for i in range(48)], old, choices)
    return {
        "groups": result,
        "rank_two": rank_two,
        "broken": bad,
        "project_first": {"single": [528, 480], "double": [912, 864], "stored": 144},
    }


if __name__ == "__main__":
    print(
        json.dumps([experiment(s) for s in range(42201001, 42201009)], sort_keys=True)
    )
