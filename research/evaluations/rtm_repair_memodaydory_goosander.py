"""GOOSANDER. How literal training-row replication changes ridge decisions.

For r identical copies each copy's normal equation has the same fitted
value. Summing and dividing by r makes the regularizer on the sum of their
coefficients lambda/r. This reasoning requires identical features and
targets. Here the larger systems are actually solved to test the identity.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product

REG = Q(1, 1000)
GRID = tuple(range(-4, 5))
VARIANTS = (
    ("original", 1, REG),
    ("duplicated", 2, REG),
    ("half", 1, REG / 2),
    ("corrected", 2, 2 * REG),
)


def point(k):
    t = Q(k, 20)
    return ((1 - t * t) / (1 + t * t), 2 * t / (1 + t * t))


def kernel(x, y):
    similarity = sum(a * b for a, b in zip(x, y, strict=True))
    return Q(1 + similarity, 2) ** 2


def solve(xs, copies, ridge):
    """One independent RHS per target coordinate, including repeated rows.

    Multiplying the resulting matrix by a target tuple gives the complete
    dual coefficient vector. No rows of the Gram matrix are merged.
    """
    rows = [(i, x) for i, x in enumerate(xs) for _ in range(copies)]
    n = len(rows)
    a = [
        [kernel(x, y) + ridge * (i == j) for j, (_, y) in enumerate(rows)]
        + [Q(owner == k) for k in range(len(xs))]
        for i, (owner, x) in enumerate(rows)
    ]
    for j in range(n):
        pivot = a[j][j]
        if pivot <= 0:
            raise ArithmeticError("Positive ridge requires positive pivots")
        a[j] = [v / pivot for v in a[j]]
        for i in range(n):
            if i == j:
                continue
            factor = a[i][j]
            a[i] = [v - factor * u for v, u in zip(a[i], a[j], strict=True)]
    return [(x, row[n:]) for (_, x), row in zip(rows, a, strict=True)]


def readout(model, query):
    weights = [Q(0)] * len(model[0][1])
    for x, coeff in model:
        k = kernel(x, query)
        for j, w in enumerate(coeff):
            weights[j] += k * w
    return tuple(weights)


def score(weights, labels):
    return sum(w * y for w, y in zip(weights, labels, strict=True))


def classify(x):
    return int(x > 0)


def compare(values):
    a, b, c, d = (values[name] for name, _, _ in VARIANTS)
    if b != c or a != d:
        raise ArithmeticError("Ridge replication identity failed")
    return {
        "points": 1,
        "halfExact": int(b == c),
        "correctedExact": int(a == d),
        "scoreChanged": int(a != b),
        "flips": int(classify(a) != classify(b)),
        "toPositive": int(a <= 0 < b),
        "toNegative": int(b <= 0 < a),
        "originalZero": int(a == 0),
        "duplicatedZero": int(b == 0),
    }


def study():
    points = {k: point(k) for k in GRID}
    if len(set(points.values())) != 9 or any(
        x * x + y * y != 1 for x, y in points.values()
    ):
        raise ArithmeticError("Expected nine distinct unit vectors")
    train = Counter()
    other = Counter()
    witnesses = {"train": None, "other": None}
    rows = []
    triples = 0
    for indices in combinations(GRID, 3):
        triples += 1
        xs = tuple(points[k] for k in indices)
        maps = {}
        for name, copies, ridge in VARIANTS:
            model = solve(xs, copies, ridge)
            maps[name] = [readout(model, x) for x in points.values()]
        for labels in product((-1, 1), repeat=3):
            bits = {name: [] for name in maps}
            flips = []
            for j, k in enumerate(GRID):
                values = {
                    name: score(weights[j], labels) for name, weights in maps.items()
                }
                audit = compare(values)
                held = k not in indices
                (other if held else train).update(audit)
                for name, v in values.items():
                    bits[name].append(str(classify(v)))
                if audit["flips"]:
                    flips.append(k)
                    group = "other" if held else "train"
                    if witnesses[group] is None:
                        witnesses[group] = {
                            "trainK": indices,
                            "targets": labels,
                            "queryK": k,
                            "scores": values,
                        }
            rows.append(
                {
                    "trainK": indices,
                    "targets": labels,
                    "flipK": flips,
                    "original": "".join(bits["original"]),
                    "duplicated": "".join(bits["duplicated"]),
                }
            )
    if (
        triples != 84
        or len(rows) != 672
        or train["points"] != 2016
        or other["points"] != 4032
    ):
        raise ArithmeticError("Incomplete exact grid")
    total = {k: train[k] + other[k] for k in train}
    if total["flips"] != total["toPositive"] + total["toNegative"]:
        raise ArithmeticError("Invalid sign counts")
    return {
        "summary": {
            "triples": triples,
            "fits": len(rows),
            "fitsWithFlips": sum(bool(row["flipK"]) for row in rows),
            "train": dict(train),
            "other": dict(other),
            "total": total,
        },
        "counterexamples": witnesses,
        "rows": rows,
        "gridK": GRID,
        "variants": {
            name: {"copies": copies, "ridge": ridge} for name, copies, ridge in VARIANTS
        },
        "notes": [
            "Bits are in increasing query k order. Positive is 1 and zero is 0.",
            "halfExact compares duplicated scores to original features at half ridge. correctedExact compares original scores to duplicated features at double ridge.",
            "Counterexamples are the first sign changes in each stratum. Null means none in this grid.",
            "Literal copies share inputs and targets. The calculation does not assume the identity for distinct conditioned features.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
