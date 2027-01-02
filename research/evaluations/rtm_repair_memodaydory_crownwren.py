"""Loss from erasing the order of correlated measurements."""

import json
from fractions import Fraction as Q
from itertools import product


def leaves(j, x):
    return tuple(
        tuple(
            (int(i == k) * 8 if not j else (7 if i == k else 1)) * (9 if k == x else 1)
            for k in range(2)
        )
        for i in range(2)
    )


def finish(a, b):
    return (7 * a, a, b, 7 * b)


def seq(xs):
    a, b = 3, 1
    for j, x in enumerate(xs):
        (u, v), (w, z) = leaves(j, x)
        a, b = a * u + b * w, a * v + b * z
    return finish(a, b)


def score(n):
    groups = [{} for _ in range(4)]
    seen = {}
    witness = None
    for x in product((0, 1), repeat=n):
        p = seq(x)
        for d, key in zip(groups, (x, sum(x), x[-1:], 0), strict=True):
            d[key] = tuple(a + b for a, b in zip(d.get(key, (0,) * 4), p, strict=True))
        if p.count(max(p)) == 1:
            tag = p.index(max(p))
            if sum(x) in seen and seen[sum(x)][0] != tag and witness is None:
                witness = [seen[sum(x)][1], x]
            seen[sum(x)] = tag, x
    total = 32 * 80**n
    assert sum(sum(p) for p in groups[0].values()) == total
    return {
        "hits": [str(Q(sum(map(max, d.values())), total)) for d in groups],
        "example": witness,
    }


def study():
    return [score(n) for n in range(9)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
