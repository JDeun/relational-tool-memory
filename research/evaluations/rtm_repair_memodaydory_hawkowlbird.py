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


def edit(copies):
    base = [(i, -1, 3, 5) for i in (1, 2, 3, 4)] * copies
    rows = {}
    for j, profile in enumerate(base[:4]):
        for delta in (-3, -2, -1, 1, 2, 3):
            updated = (profile[0] + delta, *profile[1:])
            rest = base[:j] + base[j + 1 :]
            change = len(set(rest + [updated])) - len(set(base))
            assert change == int(updated not in rest) - int(profile not in rest)
            rows[change] = rows.get(change, 0) + 1
    return rows


def experiment(seed):
    rng = Random(seed)

    def vec():
        return [rng.randint(-7, 7) for _ in range(8)]

    w = [vec() for _ in range(48)]
    old = [vec() for _ in range(3)]
    choices = [vec(), vec()]
    result = {}
    for g in (1, 2, 3, 6, 8, 48):
        shape = [[j - 9, rng.randint(-7, 7), rng.randint(-8, 8), 7] for j in range(g)]
        k = [
            [scale * x for x in shape[i % g]]
            for i, scale in enumerate(rng.choices([-5, -2, 3, 9], k=48))
        ]
        n = compare(w, k, old, choices)
        assert n == g
        result[g] = counts(n)
    rank_two = compare(w, [[i - 7, 0, 0, 5] for i in range(48)], old, choices)
    return {
        "groups": result,
        "rank_two": rank_two,
        "singleton": edit(1),
        "shared": edit(2),
        "project_first": {"single": [528, 480], "double": [912, 864], "stored": 144},
    }


if __name__ == "__main__":
    print(
        json.dumps([experiment(s) for s in range(42401001, 42401009)], sort_keys=True)
    )
