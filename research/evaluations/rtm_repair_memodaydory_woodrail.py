"""WOODRAIL. Which answers remain possible after correcting two ordinary reports?"""

import json
from collections import Counter
from itertools import combinations_with_replacement, product
from math import gcd, prod

ACTIONS = "NEGLV"
SIGNS = (-1, 1)
STATES = (1, -1, 0)
PATTERNS = tuple(f"{i:03b}" for i in range(8))


def direction(actions, answers, n_positive):
    """Integers proportional to the three joint weights.

    The first two observations are distinct N events. Their ordering contributes
    only a common factor. All purchased events retain their individual answers.
    """
    result = []
    for c, prior in zip(STATES, (2, 1, 1), strict=True):
        total = 0
        for k, g, l in product(SIGNS, SIGNS, (0, 1)):
            p = (2 + k) * (2 + g) * (1 + 2 * l)
            n = c * k * g * l
            mu = {"N": n, "E": k, "G": g, "L": 2 * l - 1, "V": c}
            first = (16 + 9 * n) ** n_positive * (16 - 9 * n) ** (2 - n_positive)
            extra = prod(
                16 + 9 * b * mu[a] for a, b in zip(actions, answers, strict=True)
            )
            total += p * first * extra
        result.append(prior * total)
    divisor = gcd(*result)
    return tuple(v // divisor for v in result)


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def classify(rows):
    """Open orthants meeting the column space of the 3x3 readout matrix.

    Every row is positive. Subtracting a small positive constant from each
    readout coordinate breaks all zero ties toward 0 without changing nonzero
    signs. Thus strict sign feasibility also covers a >0 binary decision.
    """
    assert all(v > 0 for row in rows for v in row)
    if dot(rows[0], cross(rows[1], rows[2])):
        return 3, PATTERNS
    columns = tuple(zip(*rows, strict=True))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        normal = cross(columns[i], columns[j])
        if not any(normal):
            continue
        assert all(dot(normal, c) == 0 for c in columns)
        possible = []
        for bits in PATTERNS:
            terms = [v if b == "1" else -v for v, b in zip(normal, bits, strict=True)]
            # With y_i = sign_i * magnitude_i, the single equality n.y=0
            # has strictly positive magnitudes iff both signs occur.
            if min(terms) < 0 < max(terms):
                positive = sum(t for t in terms if t > 0)
                negative = -sum(t for t in terms if t < 0)
                sizes = [negative if t > 0 else positive for t in terms]
                assert min(sizes) > 0 and dot(terms, sizes) == 0
                possible.append(bits)
        return 2, tuple(possible)
    # All three rows are positive multiples of the same nonzero row.
    return 1, ("000", "111")


def evaluate(actions, answers):
    rows = tuple(direction(actions, answers, n) for n in range(3))
    rank, patterns = classify(rows)
    # Test each possible original count, even granting the reader that count.
    sufficient = [n for n in range(3) if len({p[n] for p in patterns}) == len(patterns)]
    return {
        "actions": actions,
        "answers": answers,
        "vectors": rows,
        "rank": rank,
        "patterns": patterns,
        "bits": (len(patterns) - 1).bit_length(),
        "sufficient_counts": sufficient,
    }


def study():
    rows = [
        evaluate("".join(actions), answers)
        for actions in combinations_with_replacement(ACTIONS, 2)
        for answers in product(SIGNS, repeat=2)
    ]
    assert len(rows) == 60
    ranks = Counter(r["rank"] for r in rows)
    patterns = {
        str(k): sorted({r["patterns"] for r in rows if r["rank"] == k}) for k in ranks
    }
    cases = [(r["actions"], r["answers"]) for r in rows if r["sufficient_counts"]]
    return {
        "rows": rows,
        "rank_counts": dict(ranks),
        "patterns_by_rank": patterns,
        "one_bit_cases": cases,
        "one_bit_possible": bool(cases),
        "state_order": STATES,
        "bit_order": [0, 1, 2],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
