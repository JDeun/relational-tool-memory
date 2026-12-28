"""Exact posterior weights on factored relationships and a saturated table."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, combinations_with_replacement
from math import prod

SIGN = tuple(tuple((i & j).bit_count() % 2 for j in range(1, 8)) for i in range(8))
BASIS = tuple(
    q
    for q in combinations(range(7), 3)
    if len({tuple(row[j] for j in q) for row in SIGN}) == 8
)


def counts(n):
    for row in combinations_with_replacement(range(8), n):
        yield tuple(row.count(i) for i in range(8))


def change(h, x, y):
    assert h[x] and x != y
    return tuple(n - (i == x) + (i == y) for i, n in enumerate(h))


@cache
def odd(n):
    return prod(range(1, 2 * n, 2))


def ev(h):
    return Q(prod(map(odd, h)), prod(len(h) + 2 * j for j in range(sum(h))))


@cache
def terms(h):
    n = sum(h)
    return tuple(
        (n - t, t)
        for t in (
            sum(w * row[j] for row, w in zip(SIGN, h, strict=True)) for j in range(7)
        )
    )


@cache
def bank(h):
    return (ev(h), *map(ev, terms(h)))


def grouped(v):
    return sum(v[i + 1] * v[j + 1] * v[k + 1] for i, j, k in BASIS) / len(BASIS)


def family(v):
    return (grouped(v) > v[0]) - (grouped(v) < v[0])


def witness(n):
    for h in counts(n):
        base = family(bank(h))
        for x in range(8):
            if h[x]:
                for y in range(8):
                    if x == y:
                        continue
                    post = bank(change(h, x, y))
                    if base * family(post) == -1:
                        return {
                            "count": h,
                            "x": x,
                            "y": y,
                            "weights": [
                                [str(grouped(v)), str(v[0])] for v in (bank(h), post)
                            ],
                        }
    return None


def study():
    classes = set()
    for x, y in combinations(range(8), 2):
        flag = [a != b for a, b in zip(SIGN[x], SIGN[y], strict=True)]
        impact = [sum(flag[i] for i in q) for q in BASIS]
        classes.add((sum(flag), *(impact.count(i) for i in range(4))))
    return {"impact": sorted(classes), "small": [witness(n) for n in range(4)]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
