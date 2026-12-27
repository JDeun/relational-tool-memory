"""SEEDEATER. Exact answer sets for one fixed mutable report."""

import json
from fractions import Fraction as F
from itertools import product


def walsh(law, k):
    return sum(p * (-1) ** ((i & k).bit_count()) for i, p in enumerate(law))


def posterior(law, prior, scores):
    return tuple(
        sum(law[a ^ i] * prior[i] * scores[i] for i in range(8)) > 0 for a in range(8)
    )


def record(law):
    assert sum(law) == 1
    eigen = [walsh(law, k) for k in range(8)]
    rows = {tuple(law[a ^ i] for i in range(8)) for a in range(8)}
    rank = sum(x != 0 for x in eigen)
    assert len(rows) == rank  # true for the four registered kernels
    # Construct all possible binary decisions for a nonuniform positive prior.
    prior = [F(i + 1, 36) for i in range(8)]
    matrix = [tuple(law[a ^ i] for i in range(8)) for a in range(8)]
    patterns = set()
    for y in product((-1, 1), repeat=rank):
        target = [y[sorted(rows).index(row)] for row in matrix]
        coeff = [F(walsh(target, k), 8) / v if v else F(0) for k, v in enumerate(eigen)]
        s = [walsh(coeff, i) / prior[i] for i in range(8)]
        scale = max(map(abs, s)) + 1
        pred = posterior(law, prior, [a / scale for a in s])
        assert pred == tuple(t > 0 for t in target)
        patterns.add(pred)
    return {
        "law": law,
        "spectrum": eigen,
        "rank": rank,
        "states": len(patterns),
        "bits": (len(patterns) - 1).bit_length(),
    }


def study():
    laws = [(a,) + ((1 - a) / 7,) * 7 for a in (F(3, 4), F(3, 8), F(1, 8))]
    laws.append((F(5, 16),) * 2 + (F(1, 16),) * 6)
    s = (F(1, 2),) + (-F(1, 2),) * 7
    t = (F(1, 8),) + s[1:]
    prior = [F(1, 8)] * 8
    a, b = [posterior(laws[0], prior, x) for x in (s, t)]
    assert a[0] != b[0]
    return {
        "rows": [record(law) for law in laws],
        "witness": {"s": s, "t": t, "first": a, "second": b},
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
