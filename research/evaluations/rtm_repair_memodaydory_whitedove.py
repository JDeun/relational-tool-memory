"""Marginal and joint decision frontiers under a shared latent direction."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

OUT = list(product((0, 1), repeat=2))


def audit(p, a, b, d=8):
    def joint(x, y):
        return [(x if i else d - x) * (y if j else d - y) for i, j in OUT]

    mass = [p * x + (d - p) * y for x, y in zip(joint(*a), joint(*b), strict=True)]
    assert sum(mass) == d**3
    singles = [
        sum(w * ((i == u) + (j == v)) for w, (u, v) in zip(mass, OUT, strict=True))
        for i, j in OUT
    ]
    both, atpair = max(zip(mass, singles, strict=True))
    one, atone = max(zip(singles, mass, strict=True))
    assert (both > atone) == (one > atpair)
    assert one == sum(
        max(x, d**3 - x)
        for u, v in zip(a, b, strict=True)
        for x in [d * (p * u + (d - p) * v)]
    )
    return (one - atpair, both - atone), [str(Q(t, d**3)) for t in mass]


def study():
    counts = Counter(
        audit(p, (a, b), (c, d))[0] for p, a, b, c, d in product(range(1, 8), repeat=5)
    )
    example = audit(5, (9, 2), (2, 9), 10)
    return {
        "total": counts.total(),
        "conflicts": counts.total() - counts[0, 0],
        "loss": [
            str(Q(max(i for i, _ in counts), 1024)),
            str(Q(max(j for _, j in counts), 512)),
        ],
        "example": example,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
